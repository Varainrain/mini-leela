import chess.pgn
import time
import numpy as np

# with open ("game.pgn", "r") as pgn_file:
#     game = chess.pgn.read_game(pgn_file)


results = {
    "1-0": 1,
    "0-1": -1,
    "1/2-1/2": 0
}



def get_board_list (board):
    board_list = []
    
    for square in chess.SQUARES:
        # 1 pawn 2 knight 3 bishop 4 rook 5 queen 6 king
        # negatives is for black positives for white
        piece = board.piece_at(square)
        if piece is None:
            board_list.append(0)
        else:
            board_list.append(piece.piece_type * (1 if piece.color == chess.WHITE else -1))
    return board_list

def make_examples (game):
    result = game.headers.get("Result", "*")

    winner = results.get(result)

    if winner is None:
        return []

    board = game.board()
    examples = []

    for move in game.mainline_moves():

        turn_winner = winner

        view = board if board.turn == chess.WHITE else board.mirror()
        
        current_board = get_board_list(view)

        from_square, to_square = move.from_square, move.to_square
        if board.turn == chess.BLACK:
            from_square = chess.square_mirror(from_square)
            to_square = chess.square_mirror(to_square)
            turn_winner = turn_winner * -1


        if not move.promotion:
            move_number = from_square * 64 + to_square
        else:
            move_number = 4096 + ((move.promotion - 2) * 8 + from_square % 8) * 8 + to_square % 8
        
        board.push(move)
        examples.append([current_board, move_number, turn_winner])
    return examples
if __name__ == "__main__":
    all_examples = []
    start = time.perf_counter()
    seen = set()
    pgn_files = [
        "model_one/grandmaster_games/games_anand.pgn",
        "model_one/grandmaster_games/games_carlsen.pgn",
        "model_one/grandmaster_games/games_fischer.pgn",
        "model_one/grandmaster_games/games_kasparov.pgn",
        "model_one/grandmaster_games/games_nakamura.pgn",
    ]

    for file in pgn_files:
        with open (file, encoding="utf-8", errors="replace") as pgn_file:
            for person_game in range (10**10):


                if person_game % 1000 == 999:
                    print (time.perf_counter() - start)

                game = chess.pgn.read_game(pgn_file)
            
                if game is None:
                    break # in case i run out
                
                key = str(game.mainline_moves())
                if key in seen:
                    continue
                seen.add(key)
                
                all_examples.extend(make_examples(game))
        print (time.perf_counter() - start)
    print(len(all_examples))


    np.savez_compressed(
        "model_one/examples.npz",
        boards = np.array([e[0] for e in all_examples], dtype = np.int8),
        moves = np.array([e[1] for e in all_examples], dtype = np.int16),
        results = np.array([e[2] for e in all_examples], dtype = np.int8)
    )

