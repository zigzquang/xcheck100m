"""
Models:
  1. BaselineTransformer  — ~124M param causal LM
  2. SplitTransformer     — 50M causal → vocab softmax → 50M bidirectional
                            with dual loss in phase 2
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return (x.float() * x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()).type_as(x) * self.weight


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len, is_causal=True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_causal = is_causal
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        if is_causal:
            self.register_buffer("mask",
                torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1,1,max_seq_len,max_seq_len))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        k = k.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        v = v.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        att = (q @ k.transpose(-2,-1)) * (1.0 / math.sqrt(self.head_dim))
        if self.is_causal:
            att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float("-inf"))
        return self.out_proj((F.softmax(att, dim=-1) @ v).transpose(1,2).contiguous().view(B,T,C))


class MLP(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
    def forward(self, x):
        return self.fc2(F.silu(self.gate(x)) * self.fc1(x))


class Block(nn.Module):
    def __init__(self, d, nh, ff, sl, causal=True):
        super().__init__()
        self.ln1 = RMSNorm(d); self.attn = Attention(d, nh, sl, causal)
        self.ln2 = RMSNorm(d); self.mlp = MLP(d, ff)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class BaselineTransformer(nn.Module):
    def __init__(self, V, d=768, nh=12, nl=12, ff=3072, sl=512):
        super().__init__()
        self.tok_emb = nn.Embedding(V, d)
        self.pos_emb = nn.Embedding(sl, d)
        self.blocks = nn.ModuleList([Block(d,nh,ff,sl,True) for _ in range(nl)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.max_seq_len = sl
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for b in self.blocks: x = b(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1,logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class VocabProjection(nn.Module):
    """Unembed -> softmax(T) -> re-embed. Weight-tied."""
    def __init__(self, embed_weight, init_temp=1.0):
        super().__init__()
        self.embed_weight = embed_weight
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    @property
    def temperature(self):
        return self.log_temp.exp()

    def forward(self, x):
        logits = x @ self.embed_weight.T / self.temperature
        return F.softmax(logits, dim=-1) @ self.embed_weight


class SplitTransformer(nn.Module):
    """
    Stage1 (causal) -> VocabProjection -> Stage2 (bidirectional)
    
    Phase 1: stage1 + lm_head, standard causal LM loss
    Phase 2: full pipeline with DUAL LOSS:
        loss = loss_stage2 + alpha * loss_stage1
        keeps stage1 anchored with direct supervision
    """
    def __init__(self, V, d=768, nh=12, nl1=6, nl2=6, ff=3072, sl=512,
                 temp=1.0, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.tok_emb = nn.Embedding(V, d)
        self.pos_emb = nn.Embedding(sl, d)
        self.stage1 = nn.ModuleList([Block(d,nh,ff,sl,True) for _ in range(nl1)])
        self.ln_mid = RMSNorm(d)
        self.vocab_proj = VocabProjection(self.tok_emb.weight, temp)
        self.pos_emb_s2 = nn.Embedding(sl, d)
        self.stage2 = nn.ModuleList([Block(d,nh,ff,sl,False) for _ in range(nl2)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.max_seq_len = sl
        self.phase = 1
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(m.weight, 0, 0.02)

    def set_phase(self, phase):
        self.phase = phase
        if phase == 1:
            for p in list(self.stage2.parameters()) + list(self.pos_emb_s2.parameters()):
                p.requires_grad = False
            self.vocab_proj.log_temp.requires_grad = False
        else:
            for p in self.parameters():
                p.requires_grad = True

    def forward(self, idx, targets=None):
        B, T = idx.shape
        dev = idx.device

        # Stage 1 forward
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=dev))
        for b in self.stage1: x = b(x)
        x = self.ln_mid(x)

        # Stage 1 logits (used in both phases)
        logits_s1 = self.lm_head(x)

        if self.phase == 1:
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits_s1.view(-1, logits_s1.size(-1)), targets.view(-1))
            return logits_s1, loss

        # Phase 2: vocab projection -> stage 2
        x2 = self.vocab_proj(x)
        x2 = x2 + self.pos_emb_s2(torch.arange(T, device=dev))
        for b in self.stage2: x2 = b(x2)
        logits_s2 = self.lm_head(self.ln_f(x2))

        loss = None
        if targets is not None:
            flat_t = targets.view(-1)
            loss_s1 = F.cross_entropy(logits_s1.view(-1, logits_s1.size(-1)), flat_t)
            loss_s2 = F.cross_entropy(logits_s2.view(-1, logits_s2.size(-1)), flat_t)
            loss = loss_s2 + self.alpha * loss_s1

        # Return stage2 logits as primary, but also return both losses for logging
        return logits_s2, loss, loss_s1.item() if targets is not None else 0.0, \
               loss_s2.item() if targets is not None else 0.0

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
