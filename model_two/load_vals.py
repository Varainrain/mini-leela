import numpy as np
import torch


data = np.load("model_two/values.npz")

boards, values, moves = data["boards"], data["values"], data["moves"]
num_examples = len(boards)

rng = np.random.default_rng(0)
order = rng.permutation(num_examples)

t_idx = int(num_examples * 0.90)
v_idx = int(num_examples * 0.95)

tr, va, te = order[:t_idx], order[t_idx:v_idx], order[v_idx:]

train_boards, train_vals, train_moves = boards[tr], values[tr], moves[tr]
val_boards, val_vals, val_moves = boards[va], values[va], moves[va]
test_boards, test_vals, test_moves = boards[te], values[te], moves[te]
# print(len(train_boards), len(val_boards), len(test_boards))

device = "mps" if torch.backends.mps.is_available() else "cpu"

def get_batch (boards, moves, vals, size):
    idx = rng.integers(0, len(boards), size)
    b = torch.from_numpy(boards[idx]).long() + 6
    m = torch.from_numpy(moves[idx]).long()
    v = torch.from_numpy(vals[idx]).float()

    return b.to(device), m.to(device), v.to(device)

from model import MiniLeela
import torch.nn.functional as F

torch.manual_seed(0)

model = MiniLeela().to(device)
model.load_state_dict(torch.load("model_two/model.pt", map_location=device))
opt = torch.optim.AdamW(model.parameters(), lr=5e-4) # nede to tune the lr

import time

steps_per_epoch = 512
epochs = 30

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=steps_per_epoch * epochs, eta_min=5e-5
)


vb, vm, vv = get_batch(val_boards, val_moves, val_vals, 2048)
start = time.time()

model.eval()
with torch.no_grad():
    s, v = model(vb)
    best = F.cross_entropy(s, vm).item() + F.mse_loss(v, vv).item()
print(best)

for epoch in range(epochs):
    for step in range(steps_per_epoch):
        
        b, m, v = get_batch(train_boards, train_moves, train_vals, 512)
        
        scores, vals = model(b)
        
        move_loss = F.cross_entropy(scores, m)
        value_loss = F.mse_loss(vals, v)
        loss = move_loss + value_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

    with torch.no_grad():
        s, v = model(vb)
        val_move = F.cross_entropy(s, vm).item()
        val_value = F.mse_loss(v, vv).item()

        acc = (s.argmax(1) == vm).float().mean().item()
    print(f"epoch {epoch} step {step}  train {move_loss.item():.2f}  val {val_move:.2f} / {val_value:.2f}  acc {acc:.1%}  {time.time() - start:.0f}s")
    if val_move + val_value < best:
        best = val_move + val_value
        torch.save(model.state_dict(), "model_two/model.pt")
        
model.load_state_dict(torch.load("model_two/model.pt"))
correct = 0
with torch.no_grad():
    for i in range(0, len(test_boards), 1024):
        b = torch.from_numpy(test_boards[i:i+1024]).long().to(device) + 6
        m = torch.from_numpy(test_moves[i:i+1024]).long().to(device)
        s, v = model(b)
        correct += (s.argmax(1) == m).sum().item()
print(f"test acc {correct / len(test_boards):.1%}")
