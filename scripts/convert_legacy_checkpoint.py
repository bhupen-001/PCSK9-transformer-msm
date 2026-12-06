"""Convert an old whole-model pickle (pcsk9_gpt_model_best_*.pkl) to the new checkpoint format.

Usage:
    python scripts/convert_legacy_checkpoint.py old_model.pkl new_model.pt
"""
import pickle
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import transformer_msm.model as new_model  # noqa: E402

# The old pickle refers to the module `gpt2`; point that name at the new module.
sys.modules["gpt2"] = new_model

src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    old = pickle.load(f)

cfg = dict(
    vocab_size=old.token_embedding.num_embeddings,
    n_embd=old.token_embedding.embedding_dim,
    n_head=len(old.blocks[0].attn.heads),
    n_layer=len(old.blocks),
    block_size=old.block_size,
    # Old code never forwarded `dropout` to the blocks, so the model was trained without it.
    dropout=0.0,
)
model = new_model.GPT(**cfg)
model.load_state_dict(old.state_dict())
new_model.save_checkpoint(model, dst)
print("Saved", dst, cfg)
