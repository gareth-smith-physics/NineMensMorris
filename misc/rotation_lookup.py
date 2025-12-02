"""
File: misc/rotation_lookup.py
Gareth Smith, 2025

Precomputes and stores 90°-rotation / flip / inversion symmetries for all 24-bit board configurations.
Used for fast canonicalization and equivalence reduction during training and retrograde analysis.

This module builds (or loads) three sparse lookup tables:
  • rotated_boards[b, r]          → bitboard rotated by transformation r
  • inverse_rotated_boards[b, r]  → inverse rotation applied to bitboard b
  • equivalence_rotation[b]       → rotation index yielding canonical representative for b

Each lookup entry maps 24-bit board encodings (no 'in-hand' bits).
When run once, these tables are serialized to disk (NPZ) and loaded lazily on next use.
"""

import numpy as np
import scipy as sp
from misc.helpers import SingleTileBitboard
from itertools import combinations
from itertools import combinations
from misc.rotation_logic import ApplyRotation, ApplyInverseRotation
from boardgame.board import Board
from random import sample, randint


# ------------------
# RotationLookup class
# ------------------

class RotationLookup:
    """
    Class managing precomputed rotation lookup tables.

    Attributes
    ----------
    usedok : bool
        Whether to store sparse matrices in DOK format, instead of the default CSR format.
    rotated_boards : sp.sparse array
        Rotated versions of all 24-bit board states for 16 transformations.
    inverse_rotated_boards : sp.sparse array
        Inverse-rotated versions of all 24-bit board states.
    equivalence_rotation : sp.sparse array
        Canonical rotation index (0-15) for each board configuration.
    """

    def __init__(self, use_dok=False) -> None:
        self.usedok = use_dok
        self.rotated_boards = sp.sparse.csr_array((2**24,16), dtype=np.int32)
        self.inverse_rotated_boards = sp.sparse.csr_array((2**24,16), dtype=np.int32)
        self.equivalence_rotation = sp.sparse.csr_array((2**24,1), dtype=np.int8)
        self.ReadFile()


    # --- File I/O

    def SaveFile(self, filename:str="resources/rotations") -> None:
        """Save rotation lookup tables to disk."""
        print(f'Converting to coo array')
        coo_rotated_boards = self.rotated_boards.tocoo()
        coo_inverse_rotated_boards = self.inverse_rotated_boards.tocoo()
        coo_equivalence_rotation = self.equivalence_rotation.tocoo()
        print(f'Saving rotated boards to {filename+"_rotated.npz"}')
        sp.sparse.save_npz(filename+"_rotated.npz", coo_rotated_boards)
        print(f'Saving inverse rotated boards to {filename+"_inverse_rotated.npz"}')
        sp.sparse.save_npz(filename+"_inverse_rotated.npz", coo_inverse_rotated_boards)
        print(f'Saving equivalence rotations to {filename+"_equivalence.npz"}')
        sp.sparse.save_npz(filename+"_equivalence.npz", coo_equivalence_rotation)

    def ReadFile(self, filename:str="resources/rotations") -> bool:
        """Load rotation lookup tables from disk."""
        print("Reading rotation lookup tables into memory")
        try:
            print("Reading rotated boards")
            coo_rotated_boards = sp.sparse.load_npz(filename+"_rotated.npz")
            print("Reading inverse rotated boards")
            coo_inverse_rotated_boards = sp.sparse.load_npz(filename+"_inverse_rotated.npz")
            print("Reading equivalence rotations")
            coo_equivalence_rotation = sp.sparse.load_npz(filename+"_equivalence.npz")
            if self.usedok:
                print("Converting rotated boards to dok")
                self.rotated_boards = coo_rotated_boards.todok()
                print("Converting inverse rotated boards to dok")
                self.inverse_rotated_boards = coo_inverse_rotated_boards.todok()
                print("Converting equivalence rotations to dok")
                self.equivalence_rotation = coo_equivalence_rotation.todok()
            else:
                print("Converting rotated boards to csr")
                self.rotated_boards = coo_rotated_boards.tocsr()
                print("Converting inverse rotated boards to csr")
                self.inverse_rotated_boards = coo_inverse_rotated_boards.tocsr()
                print("Converting equivalence rotations to csr")
                self.equivalence_rotation = coo_equivalence_rotation.tocsr()
            print("Done reading rotation lookup tables")
            return True
        except FileNotFoundError:
            return False
        

    # --- Fast lookup methods

    def GetEquivalenceRotation(self,b:np.int32) -> int:
        """Return rotation index (0-15) yielding canonical representative for bitboard b."""
        return self.equivalence_rotation[b,0]
    
    def GetEquivalenceBoard(self,board:Board) -> tuple[Board,int]:
        """Return canonical-equivalent board and rotation index for given Board."""
        newBoard = Board()
        white_simple = board.white & 0xFFFFFF
        black_simple = board.black & 0xFFFFFF
        r = self.equivalence_rotation[white_simple,0]
        newBoard.white = self.rotated_boards[white_simple,r] | (board.GetWhiteInHand() << 24)
        newBoard.black = self.rotated_boards[black_simple,r] | (board.GetBlackInHand() << 24)
        return (newBoard,r)
            
    def ApplyRotationFast(self,board:Board,rotation:int) -> Board:
        """Return new Board with rotation index applied."""
        newBoard = Board()
        newBoard.white = self.rotated_boards[board.white,rotation]
        newBoard.black = self.rotated_boards[board.black,rotation]
        return newBoard
            
    def ApplyInverseRotationFast(self,board:Board,rotation:int) -> Board:
        """Return new Board with inverse rotation applied."""
        newBoard = Board()
        newBoard.white = self.inverse_rotated_boards[board.white,rotation]
        newBoard.black = self.inverse_rotated_boards[board.black,rotation]
        return newBoard
            

    # --- Array generation ---

    def FillAllBoards(self) -> None:
        """Compute rotation tables for all bitboards."""
        for Nw in range(0,3):
            print(f'Filling boards with {Nw} white pieces...')
            jjj = 0
            for cs in combinations(range(24),Nw):
                jjj += 1
                if jjj%10000==0:
                    print(f'... {jjj} combinations processed')

                # Build bitboard for this combination
                w:np.int32 = np.int32(0)
                for c in cs:
                    w |= SingleTileBitboard(c)

                # Compute 16 rotations and find canonical rotation (min numeric)
                rotated = [ApplyRotation(w,r) for r in range(16)]
                eq = min(range(len(rotated)), key=rotated.__getitem__)

                # Store in sparse arrays
                self.equivalence_rotation[w,0] = eq
                for r in range(16):
                    self.rotated_boards[w,r] = rotated[r]
                    self.inverse_rotated_boards[w,r] = ApplyInverseRotation(w,r)


# ------------------
# Global singleton
# ------------------

the_rotation_lookup = RotationLookup()


# Benchmarking notes:
# Direct computation: 0.250 - 0.300 ms per equivalence call
# Lookup:             0.010 - 0.035 ms per equivalence call
# Identical results in roughly 96% of cases.
# Lookup ignores boards which are symmetric in white.