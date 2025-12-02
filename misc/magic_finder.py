"""
File: misc/magic_finder.py
Gareth Smith, 2025

A bitboard is an int32 representation of a nine men's morris board.
Each bit corresponds to a tile on the board, and is assigned either 0 or 1.

By default, a bitboard encodes 24 bits of information, since there are 24 tiles on a nine men's morris board.
However, there are considerably fewer then 2^24 bitboards which correspond to the positions of three pieces.

We can compress the information of a bitboard corresponding to three pieces 16 bits.
This is done by multiplying the bitboard integer by a magic number (with integer multiplication overflow), and keeping only the trailing 16 digits.
This requires that (bitboard) x (magic number) is unique for each bitboard corresponding to three piece positions.
We find a suitable magic number through brute force using these methods.

The magic number is 64256, which is used in boardgame/board.py board.Encode() method.

I realize now that this compression could have been done with three 5-bit piece indices, but this is good as well.
"""


import numpy as np
from misc.helpers import SingleTileBitboard
from itertools import combinations


def Encode(b:np.int32, m:np.int64, length:int) -> np.int32:
    """
    Multiplies a bitboard "b" by a potential magic number "m" and keeps the trailing digits corresponding to "length".
    """
    return np.int64((b * m) % (2**32)) >> (32-length)


def GenerateBoards() -> list[np.int32]:
    """
    Generates all possible bitboards with three pieces.
    """
    return [(SingleTileBitboard(i1) | SingleTileBitboard(i2) | SingleTileBitboard(i3)) for i1,i2,i3 in combinations(range(24),3)]


def IsMagic(boards:list[np.int32], m:np.int32, length:int) -> bool:
    """
    Checks if a number "m" is magic, i.e. that it encodes all three-piece bitboards ("boards") into unique integers of length "length".
    """
    encoded_vals:list[np.int64] = []
    for b in boards:
        encoded = Encode(b, m, length)
        if encoded in encoded_vals:
            return False
        else:
            encoded_vals.append(encoded)
    return True


def FindMagicNumber(length: int) -> np.int64:
    """
    Finds a magic number that encodes all three-piece bitboards into unique integers of bit-length "length".
    """
    boards = GenerateBoards()
    for m in range(2**32):
        if IsMagic(boards,m,length):
            return m
    return 0


def FindBestMagicNumber() -> None:
    """
    Finds the magic number that encodes all three-piece bitboards into unique integers with the shortest length.
    """
    for i in range(12):
        L = 24-i
        print(f'Magic number for encoding to length {L} is... {FindMagicNumber(L)}')


#FindBestMagicNumber()
# Magic number for encoding to length 16 is... 64256