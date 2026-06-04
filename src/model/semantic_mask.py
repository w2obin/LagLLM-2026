import torch
import torch.nn as nn


class ClassificationHead(nn.Module):

    def __init__(self, hidden_size, num_classes=2):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.out_proj = nn.Linear(hidden_size, num_classes)

    def forward(self, hidden_states):
        x = hidden_states[:, -1, :]
        x = self.dropout(x)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class SemanticMask(nn.Module):

    def __init__(self, select_num, semantic_tokenizer, semantic_llm,
                 num_nodes=170, patch_number=4, llm_batch_size=256):
        super().__init__()
        self.num_nodes = num_nodes
        self.patch_number = patch_number
        self.llm_batch_size = llm_batch_size
        self.K = select_num

        self.tokenizer = semantic_tokenizer
        self.llm = semantic_llm

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        hidden_size = self.llm.config.hidden_size
        self.classifier = ClassificationHead(hidden_size, num_classes=2)

        # 冻结 LLM
        for param in self.llm.parameters():
            param.requires_grad = False
        self.llm.eval()

    @staticmethod
    def get_statistics_batch(ts_data):
        
        return {
            'data': ts_data.tolist(),
            'min': ts_data.min(dim=1)[0],
            'max': ts_data.max(dim=1)[0],
            'mean': ts_data.mean(dim=1),
            'std': ts_data.std(dim=1, unbiased=False),
            'trend': (ts_data[:, 1:] - ts_data[:, :-1]).mean(dim=1),
        }

    @staticmethod
    def create_prompt_batch(pairs, stats, M_S, A_D):
        
        prompts = []
        for i, j in pairs:
            prompt = f"""Role:
- You are an expert in time-series lead–lag dependency analysis.

Task:
- Determine whether two time series exhibit a stable and interpretable lead–lag dependency.

Output Format:
- Return "yes" if a stable and interpretable lead–lag dependency exists. Return "no" if the evidence is weak, unstable, contradictory, or ambiguous. Do not include any explanations or extra text.

Time Series Statistics:
- Series {i}: Observations: {stats['data'][i]}, minimum:{stats['min'][i]:.3f}, mean:{stats['mean'][i]:.3f}, maximum:{stats['max'][i]:.3f}, std:{stats['std'][i]:.3f}, trend:{stats['trend'][i]:.3f}
- Series {j}: Observations: {stats['data'][j]}, minimum:{stats['min'][j]:.3f}, mean:{stats['mean'][j]:.3f}, maximum:{stats['max'][j]:.3f}, std:{stats['std'][j]:.3f}, trend:{stats['trend'][j]:.3f}

Lead-Lag Criteria:
- Geographical connectivity: {M_S[i, j].item():.3f}
- Lead-lag weights: {A_D[i, j].item():.3f}
- Consider: cross-correlation, Granger causality, stability, interpretability

Question:
Based on the provided time-series statistics and lead–lag dependency evidence, determine whether a stable and interpretable lead–lag dependency exists. Answer with "yes" or "no" only."""
            prompts.append(prompt)
        return prompts

    def query_llm_batch(self, prompts, device):
        inputs = self.tokenizer(prompts, return_tensors='pt', padding=True,
                                truncation=True, max_length=512)
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

        with torch.no_grad():
            
            if device.type == 'cuda':
                ctx = torch.amp.autocast(device_type='cuda')
            else:
                import contextlib
                ctx = contextlib.nullcontext()
            with ctx:
                outputs = self.llm(**inputs, output_hidden_states=True)

        hidden_states = outputs.hidden_states[-1]
        logits = self.classifier(hidden_states)
        probs = torch.softmax(logits, dim=-1)
        return probs[:, 1]

    def forward(self, time_series_data, M_S, A_D):
        device = time_series_data.device
        _, num_nodes, _ = time_series_data.shape

        
        time_series_data = time_series_data.mean(0)                          # (N_g, T)

        
        A_D_reshaped = A_D.reshape(self.num_nodes, self.patch_number,
                                   self.num_nodes, self.patch_number)
        A_D_sum = A_D_reshaped.sum(dim=(1, 3))                                # (N_g, N_g)

        stats = self.get_statistics_batch(time_series_data)
        adjacency_matrix = torch.zeros(num_nodes, num_nodes, device=device)

        
        _, indices = torch.topk(M_S, k=self.K, dim=1)                         # (N_g, K)
        i_idx = torch.arange(num_nodes, device=device).unsqueeze(1).expand(-1, self.K)
        j_idx = indices

        
        self_mask = (i_idx == j_idx)
        adjacency_matrix[i_idx[self_mask], j_idx[self_mask]] = 1

        
        non_self_mask = ~self_mask
        pairs_i = i_idx[non_self_mask].tolist()
        pairs_j = j_idx[non_self_mask].tolist()
        pairs = list(zip(pairs_i, pairs_j))

        for start_idx in range(0, len(pairs), self.llm_batch_size):
            batch_pairs = pairs[start_idx:start_idx + self.llm_batch_size]
            prompts = self.create_prompt_batch(batch_pairs, stats, M_S, A_D_sum)
            scores = self.query_llm_batch(prompts, device)

            batch_i = torch.tensor([p[0] for p in batch_pairs], device=device)
            batch_j = torch.tensor([p[1] for p in batch_pairs], device=device)
            adjacency_matrix[batch_i, batch_j] = scores

        return adjacency_matrix
