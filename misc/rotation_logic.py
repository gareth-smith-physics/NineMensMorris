"""
File: misc/rotation_logic.py
Gareth Smith, 2025

This module defines the rotational and reflective symmetries of the Nine Men's Morris board.
Each symmetry is represented as a mapping of 24 board indices, corresponding to tiles
on the board. These mappings can be used to rotate or reflect any bitboard or index.

The transformations are based on three primitive operations:
- Rotation (R): 90° clockwise rotation of the board.
- Flip (F): reflection across the vertical axis.
- Inversion (I): inversion of the inner and outer rings.

All 16 unique combinations of these operations are precomputed in the list `transformations`,
along with their respective inverse transformations in `inverse_transformations`.

These mappings are used throughout the engine to identify rotationally equivalent
board states, normalize positions, and reduce redundancy in search trees.

Instead of calling these functions repeatedly, rotations are precomputed and retrieved.
This is handled by the RotationLookup class in rotation_lookup.py.
"""

import numpy as np
from itertools import product
from misc.helpers import SingleTileBitboard

# ------------------
# Basic transformations
# ------------------

def RTransform() -> list[int]:
    """
    Returns a list mapping each tile index to its 90° clockwise rotated index.
    """
    return [i*8+((j+2)%8) for i,j in product(range(3),range(8))]

def FTransform() -> list[int]:
    """
    Returns a list mapping each tile index to its mirror image across the vertical axis.
    """
    f = [2,1,0,7,6,5,4,3]
    return [i*8+f[j] for i,j in product(range(3),range(8))]

def ITransform() -> list[int]:
    """
    Returns a list mapping each tile index to its inverted position
    (inner ring <--> outer ring).
    """
    return [(2-i)*8+j for i,j in product(range(3),range(8))]


# ------------------
# Combination logic
# ------------------

def CombineTransforms(l:list) -> list[int]:
    """
    Combines a list of transformations into a single transformation mapping.
    """
    indices = [k for k in range(24)]
    for i in range(24):
        for f in l:
            indices[i] = f[indices[i]]
    return indices


# ------------------
# Generate all transformations
# ------------------

def GenerateTransformations() -> list[list[int]]:
    """
    Returns a list of all 16 composite transformations formed by combining
    rotations (R), flips (F), and inversions (I).
    """
    rots = [
        [],                                         # 0: Identity
        [RTransform()],                             # 1: 90° rotation
        [RTransform(), RTransform()],               # 2: 180° rotation
        [RTransform(), RTransform(), RTransform()], # 3: 270° rotation
        [FTransform()],                                         # 4: Vertical flip
        [RTransform(), FTransform()],                            # 5: Flip + 90° rot
        [RTransform(), RTransform(), FTransform()],               # 6: Flip + 180° rot
        [RTransform(), RTransform(), RTransform(), FTransform()], # 7: Flip + 270° rot
        [ITransform()],                                         # 8: Inversion
        [RTransform(), ITransform()],                            # 9: Inversion + 90° rot
        [RTransform(), RTransform(), ITransform()],               # 10: Inversion + 180° rot
        [RTransform(), RTransform(), RTransform(), ITransform()], # 11: Inversion + 270° rot
        [FTransform(), ITransform()],                                          # 12: Flip + Inversion
        [RTransform(), FTransform(), ITransform()],                             # 13: Flip + Inv + 90° rot
        [RTransform(), RTransform(), FTransform(), ITransform()],                # 14: Flip + Inv + 180° rot
        [RTransform(), RTransform(), RTransform(), FTransform(), ITransform()]   # 15: Flip + Inv + 270° rot
    ]
    return [CombineTransforms(r) for r in rots]


def GenerateInverseTransformations() -> list[list[int]]:
    """
    Returns a list of inverse transformations corresponding to the 16 symmetry operations.
    """
    rots = [
        [],                                         # 0
        [RTransform(), RTransform(), RTransform()], # 1
        [RTransform(), RTransform()],               # 2
        [RTransform()],                             # 3
        [FTransform()],                                         # 4
        [FTransform(), RTransform(), RTransform(), RTransform()],  # 5
        [FTransform(), RTransform(), RTransform()],               # 6
        [FTransform(), RTransform()],                            # 7
        [ITransform()],                                         # 8
        [ITransform(), RTransform(), RTransform(), RTransform()],  # 9
        [ITransform(), RTransform(), RTransform()],               # 10
        [ITransform(), RTransform()],                            # 11
        [ITransform(), FTransform()],                                          # 12
        [ITransform(), FTransform(), RTransform(), RTransform(), RTransform()], # 13
        [ITransform(), FTransform(), RTransform(), RTransform()],              # 14
        [ITransform(), FTransform(), RTransform()]                             # 15
    ]
    return [CombineTransforms(r) for r in rots]


# ------------------
# Application functions
# ------------------

def ApplyRotation(b:np.int32, r:int):
    """
    Applies rotation/flip/inversion transformation number `r` to a bitboard `b`.
    """
    output = np.int32(0)
    rotation = transformations[r]
    for i in range(24):
        if (b & SingleTileBitboard(i))!=0:
            output |= SingleTileBitboard(rotation[i])
    return output

def ApplyInverseRotation(b:np.int32, r:int):
    """
    Applies the inverse of rotation/flip/inversion transformation number `r` to a bitboard `b`.
    """
    output = np.int32(0)
    rotation = inverse_transformations[r]
    for i in range(24):
        if (b & SingleTileBitboard(i))!=0:
            output |= SingleTileBitboard(rotation[i])
    return output

def ApplyIndexRotation(i:int, r:int):
    """
    Returns the rotated index of tile `i` under transformation `r`.
    """
    rotation = transformations[r]
    return rotation[i]

def ApplyInverseIndexRotation(i:int, r:int):
    """
    Returns the index of tile `i` under the inverse of transformation `r`.
    """
    rotation = inverse_transformations[r]
    return rotation[i]


# ------------------
# Global precomputed tables
# ------------------

# List of 16 symmetry transformations.
transformations = GenerateTransformations()

# List of 16 inverse transformations.
inverse_transformations = GenerateInverseTransformations()