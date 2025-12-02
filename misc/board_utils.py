"""
File: misc/board_utils.py
Gareth Smith, 2025

Helper functions for bitboard generation.
"""


from boardgame.board import Board
from random import sample
from misc.helpers import SingleTileBitboard


def GenerateABoard(Nw: int, Nb:int, N_w_in_hand=0, N_b_in_hand=0) -> Board:
    """
    Generates a random board position with specified numbers of white and black pieces.

    Args:
        Nw (int): Number of white pieces on the board.
        Nb (int): Number of black pieces on the board.
        N_w_in_hand (int): Number of white pieces remaining in hand.
        N_b_in_hand (int): Number of black pieces remaining in hand.

    Returns:
        Board: Randomly generated board.
    """
    b = Board()
    b.white = 0
    b.black = 0
    iis = sample(range(24),Nw)
    for i in iis:
        b.white |= SingleTileBitboard(i)
    for j in sample([j for j in range(24) if j not in iis],Nb):
        b.black |= SingleTileBitboard(j)
    b.white = ((N_w_in_hand) << 24) | ( b.white & 0xFFFFFF)
    b.black = ((N_b_in_hand) << 24) | ( b.black & 0xFFFFFF)
    return b
    