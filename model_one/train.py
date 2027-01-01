import numpy as np
import torch


data = np.load("model_one/examples.npz")
boards, moves, results = data["boards"], data["moves"], data["results"]

game_id = (boards == boards[0]).all(axis=1).cumsum() -1

num_games = game_id[-1] + 1


rng = np.random.default_rng(0)
r = rng.random(num_games)

test = (r < 0.05)[game_id]
val = ((r >= 0.05) & (r < 0.10))[game_id]
train = (r >= 0.10)[game_id]

# print(num_games, test.mean(), val.mean(), train.mean())

train_boards, train_moves, train_results = boards[train], moves[train], results[train]
val_boards, val_moves, val_results = boards[val], moves[val], results[val]
test_boards, test_moves, test_results = boards[test], moves[test], results[test]

# print(len(train_boards), len(val_boards), len(test_boards))

device = "mps" if torch.backends.mps.is_available() else "cpu"

def get_batch (boards, moves, results, size):
    idx = rng.integers(0, len(boards), size)
    b = torch.from_numpy(boards[idx]).long() + 6
    m = torch.from_numpy(moves[idx]).long()
    w = torch.from_numpy(results[idx]).float()

    return b.to(device), m.to(device), w.to(device)

from model import MiniLeela
import torch.nn.functional as F

torch.manual_seed(0)

model = MiniLeela().to(device)
model.load_state_dict(torch.load("model_one/model.pt", map_location=device))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4) # nede to tune the lr

import time

steps_per_epoch = 512
epochs = 10

# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#     opt, T_max=steps_per_epoch * epochs, eta_min=3e-6
# )


vb, vm, vw = get_batch(val_boards, val_moves, val_results, 2048)
start = time.time()

model.eval()
with torch.no_grad():
    s, v = model(vb)
    best = F.cross_entropy(s, vm).item() + F.mse_loss(v, vw).item()
print(best)

for epoch in range(epochs):
    for step in range(steps_per_epoch):
        
        b, m, w = get_batch(train_boards, train_moves, train_results, 512)
        
        scores, winner = model(b)
        
        move_loss = F.cross_entropy(scores, m)
        value_loss = F.mse_loss(winner, w)
        loss = move_loss + value_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        # scheduler.step()

    with torch.no_grad():
        s, v = model(vb)
        val_move = F.cross_entropy(s, vm).item()
        val_value = F.mse_loss(v, vw).item()

        acc = (s.argmax(1) == vm).float().mean().item()
    print(f"epoch {epoch} step {step}  train {move_loss.item():.2f}  val {val_move:.2f} / {val_value:.2f}  acc {acc:.1%}  {time.time() - start:.0f}s")
    if val_move + val_value < best:
        best = val_move + val_value
        torch.save(model.state_dict(), "model_one/model.pt")
        
model.load_state_dict(torch.load("model_one/model.pt"))
correct = 0
with torch.no_grad():
    for i in range(0, len(test_boards), 1024):
        b = torch.from_numpy(test_boards[i:i+1024]).long().to(device) + 6
        m = torch.from_numpy(test_moves[i:i+1024]).long().to(device)
        s, v = model(b)
        correct += (s.argmax(1) == m).sum().item()
print(f"test acc {correct / len(test_boards):.1%}")
