import chess
import torch
from model import MiniLeela
from model_one.load_game import get_board_list

model = MiniLeela()
model.load_state_dict(torch.load('model_one/model.pt', map_location='cpu'))
model.eval()

board = chess.Board()

# board.push(chess.Move.from_uci("a1d1"))
# board.push(chess.Move.from_uci("h7h6"))

# board.push(chess.Move.from_uci("g5f6"))
# board.push(chess.Move.from_uci("e7f6"))

# board.push(chess.Move.from_uci("c3d5"))
# board.push(chess.Move.from_uci("h8e8"))

# board.push(chess.Move.from_uci("c2c3"))
# board.push(chess.Move.from_uci("e8e4"))

# board.push(chess.Move.from_uci("a7a8"))
# board.push(chess.Move.from_uci("c8d7"))

# board.push(chess.Move.from_uci("a8a7"))
# board.push(chess.Move.from_uci("b7b5"))


# board.push(chess.Move.from_uci("d5f6"))
# board.push(chess.Move.from_uci("g7f6"))

# board.push(chess.Move.from_uci("a7a5"))
# board.push(chess.Move.from_uci("e4a4"))

# board.push(chess.Move.from_uci("a5a4"))
# board.push(chess.Move.from_uci("b5a4"))

# board.push(chess.Move.from_uci("d1d4"))
# board.push(chess.Move.from_uci("d8g8"))

# board.push(chess.Move.from_uci("g2g3"))
# board.push(chess.Move.from_uci("h6h5"))

# board.push(chess.Move.from_uci("d4a4"))
# board.push(chess.Move.from_uci("c6b5"))

# board.push(chess.Move.from_uci("b2b3"))
# board.push(chess.Move.from_uci("a4b3"))

# board.push(chess.Move.from_uci("f1d1"))
# board.push(chess.Move.from_uci("b3a2"))


# board.push(chess.Move.from_uci("d1d4"))
# board.push(chess.Move.from_uci("a2a1q"))

# board.push(chess.Move.from_uci("g1g2"))
# board.push(chess.Move.from_uci("a1f1"))

# board.push(chess.Move.from_uci("g2f3"))
# board.push(chess.Move.from_uci("b5e2"))

# board.push(chess.Move.from_uci("f3f4"))
# board.push(chess.Move.from_uci("f1f2"))



print(board)


view = board if board.turn == chess.WHITE else board.mirror()
x = torch.tensor([get_board_list(view)]) + 6
with torch.no_grad():
    scores, winner = model(x)
print(scores, winner.item())


def get_move_number (move):
    to_square, from_square = move.to_square, move.from_square

    if board.turn == chess.BLACK:
        from_square = chess.square_mirror(from_square)
        to_square = chess.square_mirror(to_square)
    if not move.promotion:
        move_number = from_square * 64 + to_square
    else:
        move_number = 4096 + ((move.promotion - 2) * 8 + from_square % 8) * 8 + to_square % 8
    return move_number

moves = list(board.legal_moves)
moves.sort(key = lambda move: scores[0, get_move_number(move)])

def search_moves(board, search_left, my_color): # returns best_move, score
    if board.is_checkmate():
        return None, -4096
    if board.is_repetition(3) or board.is_stalemate() or board.is_fifty_moves() or board.is_insufficient_material():
        return None, 0 
    
    my_moves = list(board.legal_moves)

    view = board if board.turn == chess.WHITE else board.mirror()
    x = torch.tensor([get_board_list(view)]) + 6
    with torch.no_grad():
        scores, winner = model(x)
    if search_left == 0:
        return None, winner.item()

    my_moves.sort(key = lambda move: scores[0, get_move_number(move)], reverse=True)

    best_move = my_moves[0]
    best_score = -4096

    visited_moves = 0
    for move in my_moves:
        if visited_moves < 4:
            visited_moves += 1
            board.push(move)
            worst = 0 if board.is_stalemate() else 4096
            view = board if board.turn == chess.WHITE else board.mirror()
            x = torch.tensor([get_board_list(view)]) + 6
            with torch.no_grad():
                enemy_scores, _ = model(x)
            replies = sorted(board.legal_moves, key=lambda m: enemy_scores[0, get_move_number(m)].item(), reverse=True)
            for enemy_move in replies[:3]:
                board.push(enemy_move)
                _, move_score = search_moves(board, search_left - 1, my_color)
                worst = min(worst, move_score)
                board.pop()
            board.pop()
            if search_left == 1:
                print(move, worst)
            if worst > best_score:
                best_move = move
                best_score = worst

    return best_move, best_score

print(search_moves(board, 1, chess.WHITE))