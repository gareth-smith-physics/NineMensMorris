"""
File: misc/helpers.py
Gareth Smith, 2025

This file includes many small helper functions, primarily regarding manipulation of bitboards.
A bitboard is an int32 representation of a nine men's morris board.
Each bit corresponds to a tile on the board, and is assigned either 0 or 1.

Upon loading this module, four lists of bitboards will be precomputed: 
adjacency_bitboards, mill_bitboards, opportunity_both_required_bitboards, opportunity_one_required_bitboards
"""

import numpy as np

def SingleTileBitboard(i: int) -> np.int32:
    """
    Returns a bitboard with only tile "i" set to 1.
    """
    return np.int32(1) << i


def GetPieces(b:np.int32) -> list[int]:
    """
    Parses a bitboard "b" and returns a list of the tile indices set to 1.
    """
    return list(filter(lambda i: (SingleTileBitboard(i) & b)!=0, range(24)))


def PrintBitboard(b: np.int32) -> None:
    """
    Prints a bitboard "b" for visual inspection.
    """
    PrintVisual(["1" if (b & SingleTileBitboard(i)) else "0" for i in range(24)])


def Count1s(b: np.int32) -> int:
    """
    Counts the number of tiles set to 1 in a bitboard "b".
    """
    return np.bitwise_count(b)


def PrintVisual(a: list[str]) -> None:
    """
    Prints a visual nine men's morris board with a provided list of characters "a" on the tiles.
    """
    print()
    print(f'{a[0]} - - - - - {a[1]} - - - - - {a[2]}')
    print(f'|           |           |')
    print(f'|   {a[8]} - - - {a[9]} - - - {a[10]}   |')
    print(f'|   |       |       |   |')
    print(f'|   |   {a[16]} - {a[17]} - {a[18]}   |   |')
    print(f'|   |   |       |   |   |')
    print(f'{a[7]} - {a[15]} - {a[23]}       {a[19]} - {a[11]} - {a[3]}')
    print(f'|   |   |       |   |   |')
    print(f'|   |   {a[22]} - {a[21]} - {a[20]}   |   |')
    print(f'|   |       |       |   |')
    print(f'|   {a[14]} - - - {a[13]} - - - {a[12]}   |')
    print(f'|           |           |')
    print(f'{a[6]} - - - - - {a[5]} - - - - - {a[4]}')
    print()


def IsAdjacentSlow(i:int, j:int) -> bool:
    """
    Computes if two given tiles "i" and "j" are adjacent, i.e. connected by a line on a nine men's morris board.
    """
    i1 = i//8
    i2 = i%8
    j1 = j//8
    j2 = j%8
    if i1==j1:
        if (i2-j2)%8==1 or (i2-j2)%8==7:
            return True
    else:
        if i2==j2 and i2%2==1 and (i1==1 or j1==1):
            return True
    return False


def IsAdjacent(i:int, j:int) -> bool:
    """
    Checks if two given tiles "i" and "j" are adjacent, using a precomputed array.
    """
    return (adjacency_bitboards[i] & SingleTileBitboard(j))!=0


def IsInMill(b:np.int32, i: int) -> bool:
    """
    Computes if a tile "i" is in a mill (three in a row) given a bitboard "b" of same-colour pieces.
    """
    return (Count1s(b & mill_bitboards[i][0]) == 3) or (Count1s(b & mill_bitboards[i][1]) == 3)


def HasPieceNotInMillSlow(b:np.int32) -> bool:
    """
    Computes if a bitboard "b" of same-colour pieces has any pieces that are not in a mill.
    """
    for i in GetPieces(b):
        if not IsInMill(b,i):
            return True
    return False


def CalculateNeighboursSlow(b:np.int32) -> np.int32:
    """
    Returns a bitboard of all neighbours adjacent to any occupied tile in `b`.
    """
    all_adjacent:np.int32 = 0
    tiles = list(filter(lambda i: (SingleTileBitboard(i) & b)!=0, range(24)))
    for i in tiles:
        all_adjacent |= adjacency_bitboards[i]
    return all_adjacent


def GenerateAdjacentBitboard(i: int) -> np.int32:
    """
    Generates a bitboard with all tiles adjacent to tile "i" set to 1.
    """
    b: np.int32 = 0
    for j in range(24):
        if IsAdjacentSlow(i,j):
            b |= SingleTileBitboard(j)
    return b


def GetAdjacentBitboard(i: int) -> np.int32:
    """
    Gets a bitboard with all tiles adjacent to tile "i" set to 1, from a precomputed list.
    """
    return adjacency_bitboards[i]


def GenerateMillBitboard(i: int, d: int) -> np.int32:
    """
    Computes a bitboard selecting the tiles needed to form a mill including tile "i" and in direction "d" (0 or 1).
    """
    b: np.int32 = SingleTileBitboard(i)
    if (i%2)==0:   # A corner
        if d==0:
            b |= SingleTileBitboard((i+1)%8 + 8*(i//8))
            b |= SingleTileBitboard((i+2)%8 + 8*(i//8))
        else:
            b |= SingleTileBitboard((i-1)%8 + 8*(i//8))
            b |= SingleTileBitboard((i-2)%8 + 8*(i//8))
    else:   # A side edge
        if d==0:   # Along the edge
            b |= SingleTileBitboard((i+1)%8 + 8*(i//8))
            b |= SingleTileBitboard((i-1)%8 + 8*(i//8))
        else:   # Towards the centre
            b |= SingleTileBitboard((i+8)%24)
            b |= SingleTileBitboard((i-8)%24)
    return b


def GenerateMillOpportunityBothRequiredBitboards(i: int) -> list[np.int32]:
    """
    Computes bitboards useful for determining if a mill can be formed by moving a piece to tile "i".
    Returns two bitboards, one for each mill direction, corresponding to tiles which must all be occupied.
    """
    return [mill_bitboard ^ SingleTileBitboard(i) for mill_bitboard in mill_bitboards[i]]


def GenerateMillOpportunityOneRequiredBitboards(i: int) -> list[np.int32]:
    """
    Computes bitboards useful for determining if a mill can be formed by moving a piece to tile "i".
    Returns two bitboards, one for each mill direction, corresponding to the tiles among which one must be occupied.
    """
    return [adjacency_bitboards[i] & ~mill_bitboard for mill_bitboard in mill_bitboards[i]]


def GetMillOpportunityBothRequiredBitboards(i: int) -> list[np.int32]:
    """
    Gets bitboards useful for determining if a mill can be formed by moving a piece to tile "i", from a precomputed list.
    Returns two bitboards, one for each mill direction, corresponding to tiles which must all be occupied.
    Should be used in conjunction with GetMillOpportunityOneRequiredBitboards(i).
    """
    return opportunity_both_required_bitboards[i]


def GetMillOpportunityOneRequiredBitboards(i: int) -> list[np.int32]:
    """
    Gets bitboards useful for determining if a mill can be formed by moving a piece to tile "i", from a precomputed list.
    Returns two bitboards, one for each mill direction, corresponding to the tiles among which one must be occupied.
    Should be used in conjunction with GetMillOpportunityBothRequiredBitboards(i).
    """
    return opportunity_one_required_bitboards[i]


#
#  These lists of bitboards are precomputed upon loading the module.
#

adjacency_bitboards: list[np.int32] = [GenerateAdjacentBitboard(i) for i in range(24)]
"""
A precomputed list of 24 bitboards.
adjacency_bitboards[i] highlights all tiles adjacent to tile i.
"""

mill_bitboards: list[list[np.int32]] = [[GenerateMillBitboard(i,0), GenerateMillBitboard(i,1)] for i in range(24)]
"""
A precomputed list of 24 pairs of 2 bitboards.
mill_bitboards[i][d] highlights the three tiles required to form a mill through tile i and in direction d.
"""

opportunity_both_required_bitboards = [GenerateMillOpportunityBothRequiredBitboards(i) for i in range(24)]
"""
Precomputed bitboards useful for determining if a mill can be formed by moving a piece to tile "i".
"""

opportunity_one_required_bitboards = [GenerateMillOpportunityOneRequiredBitboards(i) for i in range(24)]
"""
Precomputed bitboards useful for determining if a mill can be formed by moving a piece to tile "i".
"""