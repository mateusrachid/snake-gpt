# server.py
# ---------------------------------------------------------------------------
# FastAPI backend for Snake RL with PPO training

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
from fastapi import FastAPI
from pydantic import BaseModel, conlist
from typing import List

# ---------------------------------------------------------------------------
# Constants (keep in sync with TypeScript)
VOCAB_SIZE   = 11   # enum Token length
SEQ_LEN      = 26   # 1 CLS + 1 head + 3*8 slots
ACTION_SPACE = 4    # up / down / left / right
CKPT_PATH    = "snake_policy.pt"

# PPO hyper‑params
CLIP_EPS   = 0.15
VF_COEF    = 0.5
ENT_COEF   = 0.01
EPOCHS     = 4
BATCH_SIZE = 64
LR         = 1e-4
GRAD_CLIP  = 1.0

device = torch.device("mps") 

# ---------------------------------------------------------------------------
# Model
class SnakePolicy(nn.Module):
    """
    Outputs:
        logits : [B, 4]  (action scores)
        values : [B, 1]  (state value)
    """
    def __init__(self,
                 n_embd: int = 128,
                 n_layer: int = 4,
                 n_head: int = 4):
        super().__init__()
        cfg = GPT2Config(
            vocab_size   = VOCAB_SIZE,
            n_positions  = SEQ_LEN,
            n_embd       = n_embd,
            n_layer      = n_layer,
            n_head       = n_head,
            resid_pdrop  = 0.0,
            embd_pdrop   = 0.0,
            attn_pdrop   = 0.0,
        )
        self.backbone   = GPT2Model(cfg)
        self.action_head = nn.Linear(n_embd, ACTION_SPACE)
        self.value_head  = nn.Linear(n_embd, 1)

    def forward(self, input_ids: torch.LongTensor):
        hidden = self.backbone(input_ids=input_ids).last_hidden_state
        rep = hidden[:, -1]             # *** last token sees full prefix ***
        logits = self.action_head(rep)
        values = self.value_head(rep)
        return logits, values          # logits [B,4] , values [B,1]


def load_policy() -> SnakePolicy:
    model = SnakePolicy()
    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        print(f"[model] loaded weights from {CKPT_PATH}")
    except FileNotFoundError:
        print("[model] no checkpoint found — random init")
    return model


def save_policy(model: SnakePolicy):
    torch.save({"state_dict": model.state_dict()}, CKPT_PATH)
    print(f"[model] saved weights to {CKPT_PATH}")


# ---------------------------------------------------------------------------
# FastAPI setup
app = FastAPI(title="Snake‑GPT backend (PPO)")

policy: SnakePolicy = load_policy().to(device).eval()
optimizer = torch.optim.AdamW(policy.parameters(), lr=LR)


# ------------------- pydantic schemas --------------------------------------
class ActReq(BaseModel):
    input: conlist(int, min_length=SEQ_LEN, max_length=SEQ_LEN)
    sample: bool = False       # True = stochastic, False = greedy


class ActResp(BaseModel):
    action: int
    logits: List[float]


class EpisodeStep(BaseModel):
    input: conlist(int, min_length=SEQ_LEN, max_length=SEQ_LEN)
    action: int
    reward: float
    logits: List[float]        # logits returned by /act


class Episode(BaseModel):
    gamma: float
    steps: List[EpisodeStep]
    normalize: bool = True


# ------------------- /act ---------------------------------------------------
@app.post("/act", response_model=ActResp)
@torch.no_grad()
def act(req: ActReq):
    input_ids = torch.tensor([req.input], dtype=torch.long, device=device)
    logits, _ = policy(input_ids)
    if req.sample:
        action = torch.distributions.Categorical(logits.softmax(-1)).sample().item()
    else:
        action = logits.argmax(-1).item()
    return ActResp(action=action,
                   logits=logits.squeeze(0).tolist())


# ------------------- /train_episode  (PPO) ---------------------------------
@app.post("/train_episode")
def train_episode(ep: Episode):
    n_steps = len(ep.steps)
    if n_steps == 0:
        return {"error": "empty episode"}

    # pack tensors
    input_ids = torch.tensor([s.input for s in ep.steps], dtype=torch.long, device=device)
    actions   = torch.tensor([s.action for s in ep.steps], dtype=torch.long, device=device)
    rewards   = torch.tensor([s.reward for s in ep.steps], dtype=torch.float32, device=device)
    logp_old  = torch.tensor([s.logits for s in ep.steps], dtype=torch.float32, device=device)\
                  .log_softmax(-1).gather(1, actions.unsqueeze(1)).squeeze(1)

    # returns (Monte‑Carlo)
    returns = torch.zeros_like(rewards)
    G = 0.0
    for i in reversed(range(n_steps)):
        G = rewards[i] + ep.gamma * G
        returns[i] = G
    if ep.normalize and n_steps > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    with torch.no_grad():
        _, values_old = policy(input_ids)
        values_old = values_old.squeeze(1)

    advantages = returns - values_old
    if ep.normalize and n_steps > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO optimization
    policy.train()
    idxs = torch.arange(n_steps)
    for _ in range(EPOCHS):
        idxs = idxs[torch.randperm(n_steps)]
        for start in range(0, n_steps, BATCH_SIZE):
            batch = idxs[start:start+BATCH_SIZE]
            b_inp   = input_ids[batch]
            b_act   = actions[batch]
            b_oldlp = logp_old[batch]
            b_adv   = advantages[batch]
            b_ret   = returns[batch]

            logits, values = policy(b_inp)
            values = values.squeeze(1)

            logp = logits.log_softmax(-1).gather(1, b_act.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - b_oldlp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1-CLIP_EPS, 1+CLIP_EPS) * b_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = VF_COEF * (b_ret - values).pow(2).mean()

            entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean()
            entropy_bonus = -ENT_COEF * entropy

            loss = policy_loss + value_loss + entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), GRAD_CLIP)
            optimizer.step()

    policy.eval()
    save_policy(policy)
    return {"loss": float(loss.item()), "steps": n_steps}


# ------------------- health -------------------------------------------------
@app.get("/")
def root():
    return {"status": "running"}

# ---------------------------------------------------------------------------
# Run with:  uvicorn server:app --host 0.0.0.0 --port 8000 --reload
