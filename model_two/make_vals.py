import io, json, math, urllib.request
import chess, numpy as np, zstandard
from load_game import get_board_list
import time
url = "https://database.lichess.org/lichess_db_eval.jsonl.zst"

boards, values, moves = [], [], []
num_boards = 0


with urllib.request.urlopen(url) as response:
    reader = zstandard.ZstdDecompressor().stream_reader(response)
    start = time.perf_counter()
    for line in io.TextIOWrapper(reader, encoding="utf-8"):
        data = json.loads(line)
        best = max(data["evals"], key=lambda e: e["depth"])

        if best["depth"] < 30:
            continue

        top = best["pvs"][0]

        if "line" not in top:
            continue

        board = chess.Board(data["fen"])

        
        if board.fen().split()[2] != data["fen"].split()[2]: # in case the data is off
            continue

        check = board.copy()
        try:
            for uci in top["line"].split(): 
                check.push_uci(uci)
        except ValueError:
            continue

        best_move = board.parse_uci(top["line"].split()[0])

        from_square, to_square = best_move.from_square, best_move.to_square

        if "mate" in top:
            value = 1 if top["mate"] > 0 else -1
        elif "cp" in top:
            value = math.tanh(top["cp"] / 400)
        else:
            continue

        
        if board.turn == chess.BLACK:
            board = board.mirror()
            value = -value
            from_square = chess.square_mirror(from_square)
            to_square = chess.square_mirror(to_square)

        if not best_move.promotion:
            move_number = from_square * 64 + to_square
        else:
            move_number = 4096 + ((best_move.promotion - 2) * 8 + from_square % 8) * 8 + to_square % 8

        boards.append(get_board_list(board))
        values.append(value)   
        moves.append(move_number)
        num_boards += 1

        if num_boards % 25_000 == 0:
            print(len(boards), time.perf_counter() - start)

        if num_boards == 2_500_000:
            break

np.savez_compressed(
    "values.npz",
    boards=np.array(boards, dtype=np.int8),
    values=np.array(values, dtype=np.float32),
   moves=np.array(moves, dtype=np.int16),
)