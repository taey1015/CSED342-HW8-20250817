# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
#
# The defaults are the final Problem 3 model: the baseline size (6 layers,
# width 256, 8 heads) with pre-norm. Train it with configs/refined.json (Muon).
# For the sweeps in experiments/,
# each field can be overridden with an environment variable (for example
# HW8_N_HEAD=16) so that several settings can train at the same time without
# editing this file. A checkpoint stores its own settings, so evaluate.py and
# sample.py rebuild the trained model correctly without these variables.
import os
from dataclasses import dataclass, field


def _env(name, default, cast):
    value = os.environ.get(name)
    return default if value is None else cast(value)


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = field(default_factory=lambda: _env("HW8_N_LAYER", 6, int))
    n_head: int = field(default_factory=lambda: _env("HW8_N_HEAD", 8, int))
    n_embd: int = field(default_factory=lambda: _env("HW8_N_EMBD", 256, int))
    dropout: float = field(default_factory=lambda: _env("HW8_DROPOUT", 0.1, float))
    # "post": Add & Norm as in the baseline; "pre": GPT-2 style pre-norm.
    norm: str = field(default_factory=lambda: _env("HW8_NORM", "pre", str))

    def __post_init__(self):
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head.")
        if self.norm not in ("post", "pre"):
            raise ValueError('norm must be "post" or "pre".')
