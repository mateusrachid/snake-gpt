from fastapi import FastAPI
from pydantic import BaseModel, conlist
import torch
import torch.nn.functional as F

from model import SnakePolicy, load_policy, save_policy, SEQ_LEN

# -----------------------------------------------
device = torch.device("cpu")       # use "cuda" if you have a GPU
policy: SnakePolicy = load_policy().to(device).eval()
optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4)

app = FastAPI(title="Snake RL backend")

# ---------- payload schemas --------------------
class ActReq(BaseModel):
    input: conlist(int, min_length=SEQ_LEN, max_length=SEQ_LEN)
    sample: bool = False           # True = sample; False = greedy

class ActResp(BaseModel):
    action: int                    # 0..3
    logits: list[float]

class EpisodeStep(BaseModel):
    input: conlist(int, min_length=SEQ_LEN, max_length=SEQ_LEN)
    action: int
    reward: float

class Episode(BaseModel):
    gamma: float
    steps: list[EpisodeStep]
    normalize: bool = True         # return normalization

# ---------- inference endpoint -----------------
@app.post("/act", response_model=ActResp)
@torch.no_grad()
def act(req: ActReq):
    input_ids = torch.tensor([req.input], dtype=torch.long, device=device)
    logits = policy(input_ids)                       # [1,4]
    if req.sample:
        action = torch.distributions.Categorical(logits.softmax(-1)).sample().item()
    else:
        action = logits.argmax(-1).item()
    return ActResp(action=action,
                   logits=logits.squeeze(0).tolist())

# ---------- training (REINFORCE) ---------------
@app.post("/train_episode")
def train_episode(ep: Episode):
    n = len(ep.steps)
    if n == 0:
        return {"error": "empty episode"}

    # 1. compute returns G_t
    returns = torch.zeros(n, dtype=torch.float32)
    G = 0.0
    for i in reversed(range(n)):
        G = ep.steps[i].reward + ep.gamma * G
        returns[i] = G
    if ep.normalize and n > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    # 2. accumulate policy loss
    policy.train()
    total_loss = 0.0
    for step, G_t in zip(ep.steps, returns):
        inp = torch.tensor([step.input], dtype=torch.long, device=device)
        logits = policy(inp)
        logp = F.log_softmax(logits, dim=-1)[0, step.action]
        total_loss += -logp * G_t

    total_loss /= n
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    policy.eval()
    save_policy(policy)

    return {"loss": float(total_loss.item()), "steps": n}

# ---------- health check -----------------------
@app.get("/")
def root():
    return {"status": "running"}

# ---------- run with: uvicorn server:app --------
