import torch, chess
from model import MiniLeela
from model_one.load_game import get_board_list

m = MiniLeela()
m.load_state_dict(torch.load("model_two/model.pt", map_location="cpu"))
m.eval()

board = chess.Board()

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

def play_game ():
    legal_moves = list(board.legal_moves)
    while not board.is_game_over():
        if board.turn == chess.WHITE:
            x = torch.tensor([get_board_list(board)]) + 6
            with torch.no_grad():
                scores, winner = m(x)
            legal_moves.sort(key = lambda move: scores[0, get_move_number(move)], reverse=True)
            board.push(legal_moves[0])
            print(legal_moves[0])
        else:
            print(board.fen())
            inp = str(input())
            if inp == "resign":
                return
            try:
                board.push_uci(inp)
            except:
                print ('bad move')
        legal_moves = list(board.legal_moves)
play_game()