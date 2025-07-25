import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model

# ---------- constants (MUST match TS) ----------
VOCAB_SIZE   = 11                             # Token enum length
SEQ_LEN      = 26                             # 1 CLS + 1 head + 3*8 slots
ACTION_SPACE = 4                              # up / down / left / right

# ---------- tiny GPT‑2 policy ------------------
class SnakePolicy(nn.Module):
    def __init__(self,
                 n_embd: int = 128,
                 n_layer: int = 4,
                 n_head: int = 4):
        super().__init__()
        cfg = GPT2Config(
            vocab_size=VOCAB_SIZE,
            n_positions=SEQ_LEN,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
        self.backbone = GPT2Model(cfg)
        self.action_head = nn.Linear(n_embd, ACTION_SPACE)

    def forward(self, input_ids: torch.LongTensor):
        """input_ids: [B, SEQ_LEN] ints"""
        hidden = self.backbone(input_ids=input_ids).last_hidden_state
        cls_h  = hidden[:, 0]                 # first token = CLS
        return self.action_head(cls_h)        # logits [B,4]

# ---------- load / save helpers ---------------
CKPT_PATH = "snake_policy.pt"

def load_policy() -> SnakePolicy:
    model = SnakePolicy()
    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        print(f"[model] loaded weights from {CKPT_PATH}")
    except FileNotFoundError:
        print("[model] no checkpoint found — starting with random weights")
    return model

def save_policy(model: SnakePolicy):
    torch.save({"state_dict": model.state_dict()}, CKPT_PATH)
    print(f"[model] saved weights to {CKPT_PATH}")
