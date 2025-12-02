"""
File: boardgame/boardstate_with_history.py
Gareth Smith, 2025

Defines the BoardstateWithHistory class which represents a state in a game of Nine Men's Morris.
Inherits the state logic from the Boardstate class.
This class adds a history of states for a game, in the form of a list of Board entities.
This enables draw detection via:
- Threefold repetition
- A max game length
"""


from misc.helpers import *
from boardgame.board import Board
from boardgame.boardstate import Boardstate, Gamestate

class BoardstateWithHistory(Boardstate):
    """
    Represents a full Nine Men's Morris game state, including board configuration,
    pieces in hand, and the current player's turn/phase.
    Includes a full history of all previous board states.
    """
    def __init__(self, b = None, s = Gamestate.X_to_place, max_length=80):
        super().__init__(b, s)
        self.max_length = b.max_length if isinstance(b,BoardstateWithHistory) else max_length
        # Shallow copy board history from the parent. Otherwise start with a history with only the current state.
        self.board_history:list[Board] = b.board_history.copy() if isinstance(b,BoardstateWithHistory) else [Board(self.board)]

    def PrintHistory(self) -> None:
        """Prints current board and the full board history."""
        super().Print()
        print("------------------------")
        print("History:")
        for i in range(len(self.board_history)):
            self.board_history[i].Print()
        print("------------------------")


    # -------------------------------------------------------
    # Move / Place / Remove with history tracking
    # -------------------------------------------------------


    def Move(self, i:int, j:int) -> bool:
        """
        Executes a move. If legal, appends new board to history
        and checks for draw conditions.
        """
        did_move = super().Move(i,j)
        if did_move:
            self.board_history.append(Board(self.board))
            self.CheckForDraw()
            return True
        else:
            return False
        
    def Remove(self, i:int) -> bool:
        """
        Executes a removal. Updates the last entry in the board history
        (removal is tied to the previously added position) and checks for draw conditions.
        """
        did_remove = super().Remove(i)
        if did_remove:
            self.board_history[-1] = Board(self.board)
            self.CheckForDraw()
            return True
        else:
            return False
        
    def Place(self, i:int) -> bool:
        """
        Executes a placement. Appends new board to history
        and checks for draw conditions.
        """
        did_move = super().Place(i)
        if did_move:
            self.board_history.append(Board(self.board))
            self.CheckForDraw()
            return True
        else:
            return False


    # -------------------------------------------------------
    # Draw detection logic
    # -------------------------------------------------------

    def CheckForDraw(self) -> bool:
        if len(self.board_history) > self.max_length:
            self.state = Gamestate.game_tie
            return True
        if self.state==Gamestate.X_to_move or self.state==Gamestate.O_to_move:
            if self.board_history.count(self.board) >=3:
                self.state = Gamestate.game_tie
                return True
        else:
            return False


    # -------------------------------------------------------
    # Undo and inversion
    # -------------------------------------------------------

    def Undo(self) -> None:
        """
        Undoes one full action (place/move/remove).
        Removes the most recent board from history and restores the previous one.
        """
        self.board_history.pop()
        self.board = Board(self.board_history[-1])
        
    def Invert(self):
        """
        Inverts the board and all board-history entries.
        """
        super().Invert()
        for i in range(len(self.board_history)):
            self.board_history[i] = self.board_history[i].GetInverted()
        return self