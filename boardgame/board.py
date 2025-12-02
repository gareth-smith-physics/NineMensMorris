"""
File: boardgame/board.py
Gareth Smith, 2025

This file defines the Board class, which represents a Nine Men's Morris board using compact bitboard encoding.

Each player's bitboard is stored as a 32-bit integer (np.int32):
    - The lower 24 bits represent tile occupancy.
      Each bit corresponds to one of the 24 tiles on the board.
    - The upper 8 bits store the number of pieces remaining "in hand" (not yet placed).

A Board thus contains two such bitboards:
    - self.white  : np.int32 bitboard for white player
    - self.black  : np.int32 bitboard for black player

Several methods are provided for common board manipulations:
printing, inverting, counting pieces, checking legal moves, and encoding to a 32-bit hash using a magic number.

A helper function GenerateABoard() is also included for generating random board states.
"""

import numpy as np
from misc.helpers import SingleTileBitboard, PrintVisual, Count1s
from misc.neighbour_finder import GetNeighbours

# ------------------
# Board class
# ------------------
class Board:
    """
    Represents a Nine Men's Morris board using two bitboards: one for white and one for black.
    """

    def __init__(self, b = None) -> None:
        """
        Initializes a new board. If another board "b" is provided, it is copied.

        Args:
            b (Board, optional): Board to copy. Defaults to None.
        """
        self.white:np.int32 = np.int32(b.white) if b else (9<<24)    # bitboard for white pieces
        self.black:np.int32 = np.int32(b.black) if b else (9<<24)    # bitboard for black pieces


    def __eq__(self, other):
        """
        Equality operator. Two boards are equal if both bitboards match.
        """
        if isinstance(other, Board):
            return self.white == other.white and self.black == other.black
        return NotImplemented
   
   
    def Print(self) -> None:
        """
        Prints a visual representation of the board to the console.
        """
        PrintVisual([
            "X" if (self.white & SingleTileBitboard(i))
            else "O" if (self.black & SingleTileBitboard(i))
            else " "
            for i in range(24)
        ])


    def GetInverted(self):
        """
        Returns a new Board with white and black pieces swapped.
        """
        b2 = Board(self)
        b2.white, b2.black = self.black, self.white
        return b2


    def GetEmpty(self) -> np.int32:
        """
        Returns a bitboard of all empty tiles.
        """
        return ~ (self.white | self.black) & 0xFFFFFF
        

    # --- Piece count management ---

    def GetWhiteInHand(self) -> int:
        """Returns the number of white pieces still in hand."""
        return (self.white >> 24)

    def GetBlackInHand(self) -> int:
        """Returns the number of black pieces still in hand."""
        return (self.black >> 24)
    
    def DecrementWhiteInHand(self) -> None:
        """Decrements the number of white pieces in hand by one."""
        self.white = (((self.white >> 24) -1) << 24) | ( self.white & 0xFFFFFF)

    def DecrementBlackInHand(self) -> None:
        """Decrements the number of black pieces in hand by one."""
        self.black = (((self.black >> 24) -1) << 24) | ( self.black & 0xFFFFFF)

    def GetWhiteOnBoard(self) -> int:
        """Returns the number of white pieces currently placed on the board."""
        return Count1s(self.white  & 0xFFFFFF)
    
    def GetBlackOnBoard(self) -> int:
        """Returns the number of black pieces currently placed on the board."""
        return Count1s(self.black  & 0xFFFFFF)


    # --- Move legality checks ---

    def WhiteHasLegalMove(self) -> bool:
        """
        Checks if white has at least one legal move.
        White has a move if only 3 white pieces remain (can 'fly'),
        or if there is an empty tile adjacent to a white piece.
        """
        if Count1s(self.white)==3:
            return True
        return (GetNeighbours(self.white & 0xFFFFFF) & self.GetEmpty()) != 0
    
    def BlackHasLegalMove(self) -> bool:
        """
        Checks if black has at least one legal move.
        Black has a move if only 3 black pieces remain (can 'fly'),
        or if there is an empty tile adjacent to a black piece.
        """
        if Count1s(self.black)==3:
            return True
        return (GetNeighbours(self.black & 0xFFFFFF) & self.GetEmpty()) != 0    


    # --- Board encoding (for endgame compression) ---

    def Encode(self) -> np.int32:
        """
        Encodes a 3v3 board into a single 32-bit integer using a magic number (64256).
        Each player's 3-piece bitboard is mapped to 16 bits.

        Returns:
            np.int32: A compact integer encoding of the 3v3 position.
        """
        magic:np.int64 = np.int64(64256)
        length = 16
        w:np.int32 = np.int32( (self.white * magic) % (2**32) >> np.int32(32-length) )
        b:np.int32 = np.int32( (self.black * magic) % (2**32) >> np.int32(32-length) )
        return (w << 16) | b
    

# End of Board class
# ------------------