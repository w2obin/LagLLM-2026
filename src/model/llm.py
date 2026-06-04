import os
import torch
import torch.nn as nn

from transformers import GPT2Model, GPT2Tokenizer, AutoTokenizer, AutoModel


LLM_PATH = os.environ.get(
    'LAGLLM_LLM_PATH',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'checkpoint')) + os.sep,
)


def _resolve_local_path(name):
    candidate = os.path.join(LLM_PATH, name)
    if os.path.isdir(candidate):
        return candidate
    if name.startswith('scope-'):
        alt = os.path.join(LLM_PATH, name[len('scope-'):])
        if os.path.isdir(alt):
            return alt
    return candidate


def _try_apply_lora(model, target_modules):
    try:
        from peft import LoraConfig, get_peft_model
    except Exception:
        return model
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=target_modules, lora_dropout=0.0)
    return get_peft_model(model, cfg)


class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

    def gettokenizer(self):
        raise NotImplementedError


class GPT2(BaseModel):

    def __init__(self, causal, lora, ln_grad, layers=None):
        super().__init__()
        self.causal = bool(causal)
        self.emb_dim = 768

        path = _resolve_local_path('scope-gpt2')
        self.llm = GPT2Model.from_pretrained(path)
        if layers is not None:
            self.llm.h = self.llm.h[:layers]

        for _, param in self.llm.named_parameters():
            param.requires_grad_(False)

        if lora:
            self.llm = _try_apply_lora(self.llm, target_modules=['c_attn'])

        if ln_grad:
            for name, param in self.llm.named_parameters():
                if 'ln' in name or 'wpe' in name:
                    param.requires_grad = True

        self.tokenizer = GPT2Tokenizer.from_pretrained(path)

    def forward(self, x: torch.FloatTensor, attention_mask=None):
        out = self.llm(inputs_embeds=x, attention_mask=attention_mask,
                       output_hidden_states=True)
        return out.hidden_states[-1]

    def gettokenizer(self):
        return self.tokenizer


class Transformer(BaseModel):
    def __init__(self, causal, lora, ln_grad, layers=None):
        super().__init__()
        self.emb_dim = 768
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.emb_dim, nhead=12)
        self.llm = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=3)

    def forward(self, x: torch.FloatTensor, attention_mask=None):
        return self.llm(x)


class LLAMA3(BaseModel):

    def __init__(self, causal, lora, ln_grad, layers=None):
        super().__init__()
        self.causal = bool(causal)
        self.emb_dim = 4096

        path = _resolve_local_path('scope-llama3')
        self.llm = AutoModel.from_pretrained(path, trust_remote_code=True)
        if layers is not None and hasattr(self.llm, 'layers'):
            self.llm.layers = self.llm.layers[:layers]

        for _, param in self.llm.named_parameters():
            param.requires_grad_(False)

        if lora:
            self.llm = _try_apply_lora(
                self.llm,
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            )

        if ln_grad:
            for name, param in self.llm.named_parameters():
                if 'norm' in name or 'wpe' in name:
                    param.requires_grad = True

        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    def forward(self, x: torch.FloatTensor, attention_mask=None):
        return self.llm(inputs_embeds=x, attention_mask=attention_mask,
                        output_hidden_states=True).hidden_states[-1]

    def gettokenizer(self):
        return self.tokenizer
