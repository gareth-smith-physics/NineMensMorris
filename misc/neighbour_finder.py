"""
File: misc/neighbour_finder.py
Gareth Smith, 2025

This module precomputes and stores adjacency (neighbour) and "loose piece" information
for all valid Nine Men's Morris bitboards up to nine pieces.

Each bitboard is represented as a 24-bit integer, with each bit corresponding to a tile
on the board. This allows for fast bitwise operations and compact storage.

The class `NeighbourFinder` initializes two lookup arrays:

- `neighbours[b]`: a bitboard of all tiles adjacent to any tile set in `b`.
- `loose[b]`: a boolean value indicating if the bitboard `b` contains at least one piece
  not part of a mill (i.e., a removable piece).

Both arrays are computed once and saved to `resources/neighbours_array.npz`.
They are reloaded automatically if available.

This precomputation dramatically speeds up game tree evaluation and move generation
by avoiding repeated local adjacency or mill checks.

Dependencies:
- `misc.helpers.SingleTileBitboard(i)` returns a bitboard with only tile `i` set.
- `misc.helpers.HasPieceNotInMillSlow(b)` returns True if any piece in `b` is not in a mill.
"""

import numpy as np
from misc.helpers import SingleTileBitboard, HasPieceNotInMillSlow, CalculateNeighboursSlow
from itertools import combinations

# ------------------
# NeighbourFinder class
# ------------------
class NeighbourFinder:
    """
    Precomputes neighbour and "loose piece" information for all bitboards up to 9 pieces.
    """

    def __init__(self) -> None:
        # Each array indexed by a 24-bit integer representing the bitboard.
        self.neighbours:np.ndarray[np.int32] = np.zeros(2**24,dtype=np.int32)
        self.loose:np.ndarray[bool] = np.zeros(2**24,dtype=bool)

        # Try to load from file, otherwise compute and save.
        if not self.ReadArray():
            self.CalculateNeighboursArray()
            self.CalculateLooseArray()
            self.SaveArray()
    

    # --- Array construction ---

    def CalculateNeighboursArray(self) -> None:
        """
        Fills out the `neighbours` array for all bitboards up to 9 pieces.
        Each entry corresponds to a bitboard representing all adjacent tiles.
        """
        for N in range(1,10):
            print(f'Calculating neighbour arrays for {N} pieces')
            for tiles in combinations(range(24),N):
                b = np.bitwise_or.reduce([SingleTileBitboard(t) for t in tiles])
                self.neighbours[b] = CalculateNeighboursSlow(b)

    def CalculateLooseArray(self) -> None:
        """
        Fills out the `loose` array for all bitboards up to 9 pieces.
        True if the bitboard has a piece not in a mill.
        """
        for N in range(1,10):
            print(f'Calculating loose arrays for {N} pieces')
            for tiles in combinations(range(24),N):
                b:np.int32 = 0
                for t in tiles:
                    b |= SingleTileBitboard(t)
                self.loose[b] = HasPieceNotInMillSlow(b)


    # --- File I/O ---

    def SaveArray(self, filename:str="resources/neighbours_array.npz") -> None:
        """
        Saves the precomputed neighbour and loose arrays to a compressed file.
        """
        print(f'Saving neighbours and loose arrays to {filename}')
        np.savez_compressed(filename, neighbours=self.neighbours, loose=self.loose)


    # Reads the endgames from file
    def ReadArray(self, filename:str="resources/neighbours_array.npz") -> bool:
        """
        Reads precomputed arrays from file if available.
        Returns True on success, False if the file was not found.
        """
        try:
            with np.load(filename) as f:
                self.neighbours = f["neighbours"]
                self.loose = f["loose"]
                return True
        except FileNotFoundError:
            return False
        
# End of Board class
# ------------------


# ------------------
# Helper functions
# ------------------


def GetNeighbours(b:np.int32) -> np.int32:
    """
    Returns a precomputed bitboard of neighbours for bitboard `b`.
    """
    return the_neighbour_finder.neighbours[b]


def HasPieceNotInMill(b:np.int32) -> bool:
    """
    Returns True if `b` contains a piece not part of a mill (cached result).
    """
    return the_neighbour_finder.loose[(b & 0xFFFFFF)]


# ------------------
# Global singleton
# ------------------

the_neighbour_finder = NeighbourFinder()