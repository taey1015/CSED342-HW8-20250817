# Problem 3 (OPTIONAL): edit this file to try a refinement.
# Use model_refined_config.py to change model settings.
# Reuse your completed Problem 2 implementations or implement alternatives.
# You may modify the architecture and training methods in this file.
# Optional hooks: configure_optimizer(model, settings), learning_rate(step, settings).
"""Independent model implementation for Problem 3."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x):
        """Masked multi-head attention."""
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        out = weights @ v
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)
        self.norm = config.norm

    def forward(self, x):
        """Transformer block.

        post (baseline, lecture slides): x = LN(x + Sublayer(x)).
        pre (GPT-2): x = x + Sublayer(LN(x)); the residual path is never
        normalized, which keeps gradients well-scaled in deep models.
        """
        if self.norm == "pre":
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x
        x = self.ln_1(x + self.attn(x))
        x = self.ln_2(x + self.mlp(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # Pre-norm needs a final LayerNorm, since the last block's output is
        # not normalized (post-norm already ends with one).
        self.ln_f = nn.LayerNorm(config.n_embd, eps=1e-5) if config.norm == "pre" else None
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """Predict next-token logits of shape (B, T, V), where V=512."""
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.wte(idx)
        position_embeddings = self.wpe(positions)
        x = self.drop(token_embeddings + position_embeddings)
        for block in self.blocks:
            x = block(x)
        if self.ln_f is not None:
            x = self.ln_f(x)
        return self.lm_head(x)

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    return F.cross_entropy(scores, correct_tokens)


# ---------------------------------------------------------------------------
# Optimizer hook (Problem 3, experiment C): AdamW (default) or Muon + AdamW.
# ---------------------------------------------------------------------------
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Approximately orthogonalize G (replace its singular values by ~1).

    Quintic Newton-Schulz iteration with the coefficients from Jordan et al.
    (2024). Works on a batch of matrices (the last two dimensions). Computed in
    bfloat16 like the reference implementation; the result is cast back.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class MuonWithAdamW(torch.optim.Optimizer):
    """One optimizer whose param groups use either Muon or AdamW.

    train.py rescales every param group's lr each step by the same schedule,
    so Muon and AdamW must live in a single optimizer for the schedule (and
    the lr ratio between the groups) to apply to both.

    Muon group: momentum (Nesterov) -> Newton-Schulz orthogonalization ->
    scale by sqrt(max(1, rows/cols)) -> decoupled weight decay -> update.
    A group may set ``split`` > 1 to orthogonalize stacked matrices (the fused
    Q/K/V projection) separately.
    """

    def __init__(self, param_groups):
        defaults = dict(lr=1e-3, weight_decay=0.0, use_muon=False, momentum=0.95,
                        nesterov=True, ns_steps=5, split=1, betas=(0.9, 0.95), eps=1e-8)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if group["use_muon"]:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1 - group["momentum"])
                    update = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                    k = group["split"]
                    rows, cols = update.shape[0] // k, update.shape[1]
                    update = zeropower_via_newtonschulz5(update.reshape(k, rows, cols), group["ns_steps"])
                    update = update.reshape(p.shape) * max(1.0, rows / cols) ** 0.5
                    p.mul_(1 - lr * wd)
                    p.add_(update, alpha=-lr)
                else:  # AdamW, same update rule as torch.optim.AdamW
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.lerp_(g, 1 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    bias1 = 1 - beta1 ** state["step"]
                    bias2 = 1 - beta2 ** state["step"]
                    denom = (v / bias2).sqrt_().add_(group["eps"])
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(m, denom, value=-lr / bias1)
        return loss


def configure_optimizer(model, settings):
    """Hook used by train.py.

    settings["optimizer"] == "adamw" (default): the same AdamW as train.py.
    settings["optimizer"] == "muon": Muon for the 2-D weight matrices inside
    the Transformer blocks; AdamW (lr = settings["learning_rate"]) for the
    embeddings (tied with the unembedding), biases and LayerNorm parameters.
    The Muon lr is settings["muon_lr"], or the HW8_MUON_LR environment
    variable when set (used by the sweeps).
    """
    params = list(model.parameters())
    lr, wd = settings["learning_rate"], settings["weight_decay"]
    if settings.get("optimizer", "adamw") == "adamw":
        return torch.optim.AdamW(
            [{"params": [p for p in params if p.ndim >= 2], "weight_decay": wd},
             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95))
    import os
    muon_lr = float(os.environ.get("HW8_MUON_LR", settings.get("muon_lr", 0.02)))
    muon_wd = settings.get("muon_weight_decay", 0.0)
    qkv, matrices = [], []
    for name, p in model.blocks.named_parameters():
        if p.ndim == 2:
            (qkv if name.endswith("attn.c_attn.weight") else matrices).append(p)
    hidden = {id(p) for p in qkv + matrices}
    embeddings = [p for p in params if p.ndim >= 2 and id(p) not in hidden]
    others = [p for p in params if p.ndim < 2]
    split = 3 if settings.get("muon_split_qkv", True) else 1
    return MuonWithAdamW([
        {"params": matrices, "use_muon": True, "lr": muon_lr, "weight_decay": muon_wd},
        {"params": qkv, "use_muon": True, "lr": muon_lr, "weight_decay": muon_wd, "split": split},
        {"params": embeddings, "lr": lr, "weight_decay": wd},
        {"params": others, "lr": lr, "weight_decay": 0.0},
    ])


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            logits = model(context)
            next_token = select_next_token(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
    finally:
        model.train(was_training)
