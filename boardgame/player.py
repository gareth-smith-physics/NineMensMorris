"""
boardgame/player.py
Gareth Smith, 2025

Base class defining the interface for all player controllers.
"""


from misc.helpers import *
from boardgame.boardstate import Boardstate

class Player:
    """
    Base class defining the interface for all player controllers
    (human, heuristic, neural network + MCTS, etc.).

    Subclasses must override:
        - GetPlacement(state): returns the target index for stone placement.
        - GetMove(state): returns (start, target) for a move.
        - GetRemoval(state): returns the index of the stone to remove.
    """
    def __init__(self, isX=False) -> None:
        self.isX = isX

    def GetPlacement(self, board: Boardstate) -> int:
        """Return the placement index (0-23). Must be overridden."""
        raise NotImplementedError
    
    def GetMove(self, board: Boardstate) -> list[int,int]:
        """Return (start_index, end_index). Must be overridden."""
        raise NotImplementedError
    
    def GetRemoval(self, board: Boardstate) -> int:
        """Return the index of the opponent's stone to remove. Must be overridden."""
        raise NotImplementedError
