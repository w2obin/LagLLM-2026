import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.semantic_mask import SemanticMask
from model.basic import PatchEmbedding

from typing import Optional
from utils.utils import lap_eig, topological_sort


class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.P = torch.zeros((1, max_len, num_hiddens))
        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1) / \
            torch.pow(10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)
        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X):
        X = X + self.P[:, :X.shape[1], :].to(X.device)
        return self.dropout(X)


class Grouping(nn.Module):
    def __init__(self, group_dim, group_num, emb_dim, dropout):
        super().__init__()
        self.group_num = group_num
        self.num_heads = 4
        self.group_dim = group_dim

        self.hyper_nodes = nn.Parameter(torch.randn(1, group_num, group_dim))
        self.pe = PositionalEncoding(num_hiddens=group_dim, dropout=dropout, max_len=1024)

        self.emc_mha = nn.MultiheadAttention(embed_dim=group_dim, num_heads=self.num_heads,
                                             batch_first=True, dropout=dropout)
        self.dec_mha = nn.MultiheadAttention(embed_dim=group_dim, num_heads=self.num_heads,
                                             batch_first=True, dropout=dropout, vdim=emb_dim)

        self.enc_fc = nn.Linear(in_features=group_dim, out_features=emb_dim)
        self.dec_fc = nn.Linear(in_features=group_dim, out_features=emb_dim)
        self.x_fc = nn.Linear(in_features=emb_dim, out_features=group_dim)

        self.en_ln = nn.LayerNorm(emb_dim)
        self.de_ln = nn.LayerNorm(emb_dim)

    def up(self, x):
        # x: (B, N, emb_dim) -> out: (B, N_g, emb_dim), attn: (B, N_g, N)
        B = x.shape[0]
        kv = self.x_fc(x)
        q = self.pe(self.hyper_nodes)
        out, attn_weights = self.emc_mha(query=q.repeat(B, 1, 1), key=self.pe(kv), value=kv)
        out = self.enc_fc(out)
        out = self.en_ln(out)
        return out, attn_weights

    def down(self, hidden_state, x):
        # hidden_state: (B, N_g, emb_dim)  x: (B, N, emb_dim) -> out: (B, N, emb_dim)
        B = hidden_state.shape[0]
        q = self.pe(self.x_fc(x))
        k = self.pe(self.hyper_nodes)
        v = hidden_state
        out, _ = self.dec_mha(query=q, key=k.repeat(B, 1, 1), value=v)
        out = self.dec_fc(out)
        out = self.de_ln(out)
        return out


class Predictor(nn.Module):
    def __init__(self, emb_dim, output_dim):
        super().__init__()
        hidden_size = (emb_dim + output_dim) * 2 // 3
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, llm_hidden):
        return self.fc(llm_hidden)


class TimeEmbedding(nn.Module):
    def __init__(self, t_dim):
        super().__init__()
        self.day_embedding = nn.Embedding(num_embeddings=288, embedding_dim=t_dim)
        self.week_embedding = nn.Embedding(num_embeddings=7, embedding_dim=t_dim)

    def forward(self, TE):
        B, T, _ = TE.shape
        device = self.day_embedding.weight.device
        week = (TE[..., 2].to(torch.long) % 7).view(B * T, -1).to(device)
        hour = (TE[..., 3].to(torch.long) % 24).view(B * T, -1).to(device)
        minute = (TE[..., 4].to(torch.long) % 60).view(B * T, -1).to(device)

        DE = self.day_embedding((hour * 60 + minute) // 5)
        WE = self.week_embedding(week)
        return torch.concat((DE, WE), dim=-1).view(B, T, -1)


class NodeEmbedding(nn.Module):
    def __init__(self, adj_mx, node_emb_dim, k=16):
        super().__init__()
        self.k = k
        self.setadj(adj_mx=adj_mx)
        self.fc = nn.Linear(in_features=k, out_features=node_emb_dim)

    def forward(self):
        return self.fc(self.lap_eigvec)

    def setadj(self, adj_mx):
        N, _ = adj_mx.shape
        self.adj_mx = adj_mx

        eigvec, eigval = lap_eig(self.adj_mx)
        k = self.k
        if k > N:
            eigvec = np.concatenate((eigvec, np.zeros((N, k - N))), axis=-1)
            eigval = np.concatenate((eigval, np.zeros(k - N)), axis=-1)

        ind = np.abs(eigval).argsort(axis=0)[::-1][:k]
        eigvec = eigvec[:, ind]

        if hasattr(self, 'lap_eigvec'):
            self.lap_eigvec = torch.tensor(eigvec).float()
        else:
            self.register_buffer('lap_eigvec', torch.tensor(eigvec).float())


class Time2Token(nn.Module):
    def __init__(self, sample_len, features, emb_dim, tim_dim):
        super().__init__()
        self.sample_len = sample_len

        in_features = sample_len * features * 2 + tim_dim
        hidden_size = (in_features + emb_dim) * 2 // 3
        self.fc_state = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        input_dim = tim_dim + (sample_len - 1) * features * 2
        hidden_size = (input_dim + emb_dim) * 2 // 3
        self.fc_grad = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self, x, te, mask):
        # x: (B, N, T*F)  te: (B, T, tim_dim)  mask: (B, T, N, F)
        B, N, _ = x.shape

        x = x.view(B, N, self.sample_len, -1)
        x = torch.concat((x, mask.view(B, N, self.sample_len, -1)), dim=-1)
        x = x.mean(dim=1)  # (B, T, F)

        state = x.view(B, 1, -1)
        state = torch.concat((state, te[:, -1:, :]), dim=-1)
        state = self.fc_state(state)

        grad = (x[:, 1:, :] - x[:, :-1, :]).view(B, 1, -1)
        grad = torch.concat((grad, te[:, -1:, :]), dim=-1)
        grad = self.fc_grad(grad)

        out = torch.concat((state, grad), dim=1)
        return self.ln(out)


class Node2Token(nn.Module):
    def __init__(self, sample_len, features, node_emb_dim, emb_dim, tim_dim, use_node_embedding):
        super().__init__()
        self.use_node_embedding = use_node_embedding

        in_features = sample_len * features * 2
        state_features = tim_dim + (node_emb_dim if use_node_embedding else 0)

        self.fc1 = nn.Linear(in_features, emb_dim)

        hidden_size = node_emb_dim
        self.state_fc = nn.Sequential(
            nn.Linear(state_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        self.mask_token = nn.Linear(in_features=sample_len * features, out_features=emb_dim)
        self.ln = nn.LayerNorm(emb_dim)

    def forward(self, x, te, ne, mask):
        # x: (B, N, T*F)  te: (B, T, tim_dim)  ne: (N, node_emb_dim)  mask: (B, T, N, F)
        B, N, _ = x.shape

        mask = mask.permute(0, 2, 1, 3).contiguous().view(B, N, -1)
        x = torch.concat((x, mask), dim=-1)

        state = te[:, -1:, :].repeat(1, N, 1)
        if self.use_node_embedding:
            ne = torch.unsqueeze(ne, dim=0).repeat(B, 1, 1)
            state = torch.concat((state, ne), dim=-1)
        state = self.state_fc(state)

        x = self.fc1(x)
        x = x + self.mask_token(mask)

        return self.ln(state + x)


class LagLLM(nn.Module):
    def __init__(self, select_num, semantic_tokenizer, semantic_llm, basemodel,
                 sample_len, output_len, input_dim, output_dim,
                 node_emb_dim, group_dim, group_num,
                 adj_mx=None, dis_mx=None, use_node_embedding=True,
                 dropout=0, trunc_k=16, t_dim=64,
                 alpha=0.1, mp_layers=2, patch_len=3):
        super().__init__()

        self.select_num = select_num
        self.topological_sort_node = True

        tim_dim = t_dim * 2  # day-of-week + intra-day

        self.setadj(adj_mx, dis_mx)

        self.output_dim = output_dim
        self.input_dim = input_dim

        self.emb_dim = basemodel.emb_dim
        self.basemodel = basemodel

        self.semantic_tokenizer = semantic_tokenizer
        self.semantic_llm = semantic_llm

        self.sample_len = sample_len
        self.output_len = output_len

        self.group_num = group_num
        self.group_model = Grouping(group_dim=group_dim, group_num=self.group_num,
                                    emb_dim=self.emb_dim, dropout=dropout)

        self.timeembedding = TimeEmbedding(t_dim=t_dim)
        self.node_embd_layer = NodeEmbedding(adj_mx=adj_mx, node_emb_dim=node_emb_dim, k=trunc_k)

        self.timeTokenizer = Time2Token(sample_len=sample_len, features=input_dim,
                                        emb_dim=self.emb_dim, tim_dim=tim_dim)
        self.spatialTokenizer = Node2Token(sample_len=sample_len, features=input_dim,
                                           node_emb_dim=node_emb_dim, emb_dim=self.emb_dim,
                                           tim_dim=tim_dim, use_node_embedding=use_node_embedding)

        self.out_mlp = Predictor(emb_dim=self.emb_dim, output_dim=output_dim * output_len)
        self.layer_norm = nn.LayerNorm(self.emb_dim)

        
        self.patch_len = int(patch_len)
        assert self.sample_len % self.patch_len == 0, \
            f"sample_len({self.sample_len}) must be divisible by patch_len({self.patch_len})"
        self.patch_number = int(self.sample_len // self.patch_len)
        assert self.emb_dim % self.patch_number == 0, \
            f"emb_dim({self.emb_dim}) must be divisible by patch_number({self.patch_number})"
        d_patch = int(self.emb_dim // self.patch_number)
        self.patch_embedding = PatchEmbedding(d_patch, self.patch_len, self.patch_len, 0, 0.1)
        
        self.patch_to_emb = nn.Linear(d_patch, self.emb_dim)

        
        self.embed_dim = 10
        self.group_embeddings = nn.Parameter(torch.randn(self.group_num, self.embed_dim))
        self.time_embeddings = nn.Parameter(torch.randn(self.patch_number, self.embed_dim))

        
        self.initial_time_map = nn.Linear(self.patch_len * tim_dim, node_emb_dim)
        self.initial_score_mlp = nn.Sequential(
            nn.Linear(node_emb_dim, node_emb_dim),
            nn.ReLU(),
            nn.Linear(node_emb_dim, node_emb_dim),
        )
        
        self.mp_layers = max(int(mp_layers), 1)
        self.message_linear_layers = nn.ModuleList([
            nn.Linear(node_emb_dim, node_emb_dim) for _ in range(self.mp_layers)
        ])
        
        self.message_linear_layer = self.message_linear_layers[0]
        self.alpha = float(alpha)

        # semantic mask
        self.semantic_mask_construction = SemanticMask(
            self.select_num, self.semantic_tokenizer, self.semantic_llm,
            self.group_num, self.patch_number,
        )

    def forward(self, x: torch.FloatTensor, timestamp: torch.Tensor,
                prompt_prefix: Optional[torch.LongTensor], mask: torch.LongTensor):
        other_loss = []

        timestamp = timestamp[:, :self.sample_len, :]
        B, N, _ = x.shape

        te = self.timeembedding(timestamp)        # (B, T, tim_dim)
        ne = self.node_embd_layer()               # (N, node_emb_dim)

        spatial_token = self.spatialTokenizer(x, te, ne, mask)   # (B, N, emb_dim)
        if self.topological_sort_node:
            spatial_token = spatial_token[:, self.node_order, :]

        
        x_patch, _ = self.patch_embedding(x)
        d_patch = x_patch.shape[-1]
        x_patch = x_patch.view(B, N, self.patch_number, d_patch)

        
        spatial_token_exp = spatial_token.unsqueeze(2).expand(B, N, self.patch_number, self.emb_dim)
        x_patch_proj = self.patch_to_emb(x_patch)                       # (B, N, N_p, emb_dim)
        per_patch_input = spatial_token_exp + x_patch_proj              # (B, N, N_p, emb_dim)

        st_token_list, attn_list = [], []
        for p_idx in range(self.patch_number):
            st_p, attn_p = self.group_model.up(per_patch_input[:, :, p_idx, :])  # (B,N_g,D), (B,N_g,N)
            st_token_list.append(st_p)
            attn_list.append(attn_p)
        st_token = torch.stack(st_token_list, dim=2)                    # (B, N_g, N_p, D)
        attn_weights = torch.stack(attn_list, dim=0).mean(dim=0)        # (B, N_g, N)

        
        assignment_matrix = attn_weights.mean(dim=0)                    # (N_g, N)
        self.adj_mx = self.adj_mx.to(dtype=assignment_matrix.dtype, device=assignment_matrix.device)
        M_S = assignment_matrix @ self.adj_mx @ assignment_matrix.T     # (N_g, N_g)

        
        if self.alpha > 0:
            StS = assignment_matrix.transpose(0, 1) @ assignment_matrix
            grouping_loss = torch.linalg.norm(self.adj_mx - StS, ord='fro')
            other_loss.append(self.alpha * grouping_loss)

        
        full_embeddings = self.group_embeddings.unsqueeze(1) + self.time_embeddings.unsqueeze(0)
        full_embeddings = full_embeddings.reshape(self.group_num * self.patch_number, -1)
        A_data = F.softmax(torch.mm(full_embeddings, full_embeddings.transpose(0, 1)), dim=1)

        
        x_group_series = torch.einsum('bnt,kn->bkt', x, assignment_matrix)
        semantic_mask = self.semantic_mask_construction(x_group_series, M_S, A_data)

        group_mask = M_S + semantic_mask
        group_mask = group_mask.repeat_interleave(self.patch_number, dim=0) \
                               .repeat_interleave(self.patch_number, dim=1)
        A_data = A_data * group_mask                                 

        
        group_spatial_e = (assignment_matrix @ ne).unsqueeze(0).unsqueeze(2)         # (1, N_g, 1, d)
        patch_temporal_e = self.initial_time_map(
            te.reshape(B, self.patch_number, self.patch_len, -1).reshape(B, self.patch_number, -1)
        ).unsqueeze(1)                                                                # (B, 1, N_p, d)
        initial_scores = self.initial_score_mlp(group_spatial_e + patch_temporal_e)   # (B, N_g, N_p, d)
        flat_scores = initial_scores.view(B, self.group_num * self.patch_number, -1)
        flat_scores = torch.softmax(flat_scores, dim=1)

        
        updated_scores = flat_scores
        for mp_layer in self.message_linear_layers:
            updated_scores = torch.matmul(A_data, updated_scores)
            updated_scores = torch.relu(mp_layer(updated_scores))
        
        
        updated_scores = updated_scores.view(B, self.group_num, self.patch_number, -1).mean(dim=(0, 2, 3))

        _, indices_groups = torch.sort(updated_scores, dim=0)
        inv_indices = torch.empty_like(indices_groups).scatter_(
            0, indices_groups, torch.arange(indices_groups.size(0), device=indices_groups.device)
        )

        
        st_token = st_token[:, indices_groups, :, :]
        st_embedding = st_token.reshape(B, self.group_num * self.patch_number, self.emb_dim)

        time_tokens = self.timeTokenizer(x, te, mask)
        time_tokens_idx = st_embedding.shape[1]
        st_embedding = torch.concat([time_tokens, st_embedding], dim=1)

        hidden_state = self.basemodel(st_embedding)

        
        s_state = hidden_state[:, -(self.group_num * self.patch_number):, :]
        s_state = s_state.view(B, self.group_num, self.patch_number, self.emb_dim)
        s_state = s_state[:, inv_indices, :, :].mean(dim=2)            # (B, N_g, D)
        s_state = self.group_model.down(s_state, spatial_token)
        s_state = s_state + spatial_token
        s_state = s_state[:, self.node_order_rev, :]

        t_state = hidden_state[:, -time_tokens_idx - 1:-time_tokens_idx, :]
        t_state = t_state + time_tokens[:, -1:, :]

        s_state = self.layer_norm(s_state + t_state)
        out = self.out_mlp(s_state)

        return out, other_loss

    def grad_state_dict(self):
        params_to_save = filter(lambda p: p[1].requires_grad, self.named_parameters())
        save_list = [p[0] for p in params_to_save]
        return {name: param.detach() for name, param in self.state_dict().items() if name in save_list}

    def save(self, path: str):
        torch.save(self.grad_state_dict(), path)

    def load(self, path: str):
        loaded_params = torch.load(path)
        self.load_state_dict(loaded_params, strict=False)

    def params_num(self):
        total_params = sum(p.numel() for p in self.parameters())
        total_params += sum(p.numel() for p in self.buffers())
        total_trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, total_trainable_params

    def setadj(self, adj_mx, dis_mx):
        adj_t = torch.tensor(adj_mx).float()
        dis_t = torch.tensor(dis_mx).float()
        if hasattr(self, 'adj_mx'):
            self.adj_mx = adj_t
        else:
            self.register_buffer('adj_mx', adj_t)
        if hasattr(self, 'dis_mx'):
            self.dis_mx = dis_t
        else:
            self.register_buffer('dis_mx', dis_t)
        self.node_order, self.node_order_rev = topological_sort(adj_mx)
