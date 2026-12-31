import torch
import torch.nn as nn

class MiniLeela (nn.Module):
    def __init__(self):
        super().__init__()
        self.piece_embed = nn.Embedding(13, 256)
        self.square_embed = nn.Embedding(64, 256)

        layer = nn.TransformerEncoderLayer (
            d_model=256, # total numbers for each square
            nhead= 8, # number of attention heads
            dim_feedforward=1024, # final nueral netowrk per square
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(layer, num_layers=6, enable_nested_tensor=False)

        self.norm = nn.LayerNorm(256)
        self.from_head = nn.Linear(256, 256)
        self.to_head = nn.Linear(256, 256)
        self.promo_head = nn.Linear(256, 256)
        self.value_head = nn.Linear(256, 1)
    
    def forward (self, boards):
        squares = torch.arange(64, device=boards.device)
        x = self.piece_embed(boards) + self.square_embed(squares)

        # structure: embeding -> attention -> nueral netowrk
        x = self.transformer(x)
        # print(x.shape)

        x = self.norm(x)

        f = self.from_head(x)
        t = self.to_head(x)
        normal = (f @ t.transpose(1, 2)) / 16

        summary = x.mean(dim=1)
        promo = self.promo_head(summary)

        move_scores = torch.cat([normal.flatten(1),  promo], dim=1)
        winner = torch.tanh(self.value_head(summary)).squeeze(1)
        return move_scores, winner

# model = MiniLeela()
# print(sum(p.numel() for p in model.parameters()), "parameters")
# scores, winner = model(torch.randint(0, 13, (32, 64)))
# print(scores.shape, winner.shape)
# b, m, w = get_batch(train_boards, train_moves, train_results, 512) # 512 boards per step
# print(device, b.shape, m.shape, w.shape)
