"""
File: boardgame/boardstate.py
Gareth Smith, 2025

Defines the `Boardstate` class, which represents the full state of a Nine Men's Morris game:
including both players' bitboards, the number of pieces in hand, and the current game phase.

This module provides:
 - The `Gamestate` enumeration for representing the turn and phase.
 - Logic for placing, moving, and removing pieces.
 - Integration with rotation lookup and endgame databases.
 - Generation of action masks and neural network representations.

The class uses the bitboard-based `Board` class as its core state container.
"""

import numpy as np
from misc.helpers import *
from boardgame.board import Board
from enum import Enum
from misc.neighbour_finder import HasPieceNotInMill
from misc.rotation_lookup import the_rotation_lookup
from misc.rotation_logic import ApplyInverseIndexRotation
from tablebase.endgame_lookup import the_endgames

# -----------------------------------------------------------
# Enumeration of game states
# -----------------------------------------------------------

class Gamestate(Enum):
    X_to_place  = 0
    X_to_move   = 1
    X_to_remove = 2
    O_to_place  = 3
    O_to_move   = 4
    O_to_remove = 5
    X_wins      = 6
    O_wins      = 7
    game_tie    = 8


# --- Maps each state to its inverted equivalent (swapping X <--> O)

state_inversion = {
    Gamestate.X_to_place: Gamestate.O_to_place,
    Gamestate.O_to_place: Gamestate.X_to_place,
    Gamestate.X_to_move: Gamestate.O_to_move,
    Gamestate.O_to_move: Gamestate.X_to_move,
    Gamestate.X_to_remove: Gamestate.O_to_remove,
    Gamestate.O_to_remove: Gamestate.X_to_remove,
    Gamestate.X_wins: Gamestate.O_wins,
    Gamestate.O_wins: Gamestate.X_wins,
    Gamestate.game_tie: Gamestate.game_tie
}


# -----------------------------------------------------------
# Boardstate class
# -----------------------------------------------------------

class Boardstate:
    """
    Represents a full Nine Men's Morris game state, including board configuration,
    pieces in hand, and the current player's turn/phase.
    """
    def __init__(self, b:Board = None, s:Gamestate = None) -> None:
        """
        Initializes the board and state. Accepts either:
         - another `Board`
         - another `Boardstate`
         - or defaults to an empty board.
        """
        self.board:Board = Board(b) if isinstance(b,Board) else Board(b.board) if isinstance(b,Boardstate) else Board()
        self.state:Gamestate = b.state if isinstance(b,Boardstate) else s if isinstance(s,Gamestate) else Gamestate.X_to_place

    # -------------------------------------------------------
    # Utility methods
    # -------------------------------------------------------

    def Print(self) -> None:
        """Prints the board and game state in a human-readable format."""
        self.board.Print()
        print(f'State: {self.state.name}')
        if self.board.GetWhiteInHand()+self.board.GetBlackInHand() > 0:
            print(f'Remaining: {"X"*self.board.GetWhiteInHand()}')
            print(f'           {"O"*self.board.GetBlackInHand()}')
        print("---------------------------")

    def Invert(self):
        """Swaps white <--> black."""
        self.board = self.board.GetInverted()
        self.state = state_inversion[self.state]
        return self

    # -------------------------------------------------------
    # Move, placement, and removal logic
    # -------------------------------------------------------

    def Move(self, i:int, j:int) -> bool:
        """
        Attempts to move a piece from i -> j. Returns True if legal, False otherwise.
        Automatically updates the state (move, remove, win, etc.).
        """
        if (SingleTileBitboard(j) & self.board.GetEmpty()) == 0:
                return False    # destination occupied
        
        # X to move
        if self.state==Gamestate.X_to_move:

            # Check for legality
            if (SingleTileBitboard(i) & self.board.white) == 0:
                return False    # Initial tile is not an X
            if (Count1s(self.board.white)>3 and not IsAdjacent(i,j)):
                return False    # Not a legal move (not adjacent or flying)
            
            # Move the tile
            self.board.white ^= (SingleTileBitboard(i) | SingleTileBitboard(j))

            # Update the gamestate
            self.state = Gamestate.X_to_remove if IsInMill(self.board.white,j) \
                        else Gamestate.O_to_move if self.board.BlackHasLegalMove() \
                        else Gamestate.X_wins
            return True
        
        # O to move
        elif self.state==Gamestate.O_to_move:

            # Check for legality
            if (SingleTileBitboard(i) & self.board.black) == 0:
                return False    # Initial tile is not an O
            if (Count1s(self.board.black)>3 and not IsAdjacent(i,j)):
                return False    # Not a legal move (not adjacent or flying)
            
            # Move the tile
            self.board.black ^= (SingleTileBitboard(i) | SingleTileBitboard(j))

            # Update the gamestate
            self.state = Gamestate.O_to_remove if IsInMill(self.board.black,j) \
                        else Gamestate.X_to_move if self.board.WhiteHasLegalMove() \
                        else Gamestate.O_wins
            return True
        
        # Gamestate is not X_to_move or O_to_move
        else:
            return False
        

    def Remove(self, i:int) -> bool:
        """Attempts to remove an opponent’s piece. Returns True if successful."""

        # X to remove
        if self.state==Gamestate.X_to_remove:

            # Check for legality
            if (self.board.black & SingleTileBitboard(i)) == 0:
                return False    # No O tile there
            if IsInMill(self.board.black, i) and HasPieceNotInMill(self.board.black):
                return False    # O tile is in a mill (and there is another piece not in a mill to remove instead)
            
            # Remove the tile
            self.board.black ^= SingleTileBitboard(i)

            # Update gamestate
            self.state =  Gamestate.O_to_place if self.board.GetBlackInHand()!=0 \
                        else Gamestate.X_wins if Count1s(self.board.black)<3 \
                        else Gamestate.O_to_move if self.board.BlackHasLegalMove() \
                        else Gamestate.X_wins
            return True
        
        # O to remove
        elif self.state==Gamestate.O_to_remove:

            # Check for legality
            if (self.board.white & SingleTileBitboard(i)) == 0:
                return False    # No X tile there
            if IsInMill(self.board.white, i) and HasPieceNotInMill(self.board.white):
                return False    # X tile is in a mill (and there is another piece not in a mill to remove instead)
            
            # Remove the tile
            self.board.white ^= SingleTileBitboard(i)

            # Update gamestate
            self.state = Gamestate.X_to_place if self.board.GetBlackInHand()!=0 \
                        else Gamestate.O_wins if Count1s(self.board.white)<3 \
                        else Gamestate.X_to_move if self.board.WhiteHasLegalMove() \
                        else Gamestate.O_wins
            return True
        
        # Not X_to_remove or O_to_remove
        return False
    

    def Place(self,i:int) -> bool:
        """Attempts to place a piece at tile i."""

        # Check legality
        if (SingleTileBitboard(i) & self.board.GetEmpty()) == 0:
            return False    # Tile is already occupied
        
        # X to place
        if self.state==Gamestate.X_to_place:

            # Place the piece
            self.board.white ^= SingleTileBitboard(i)

            # Update gamestate
            self.board.DecrementWhiteInHand()
            self.state = Gamestate.X_to_remove if IsInMill(self.board.white,i) \
                        else Gamestate.O_to_place if self.board.GetBlackInHand()>0 \
                        else Gamestate.O_to_move if self.board.BlackHasLegalMove() \
                        else Gamestate.X_wins
            return True
        
        # O to place
        elif self.state==Gamestate.O_to_place:

            # Place the piece
            self.board.black ^= SingleTileBitboard(i)

            # Update gamestate
            self.board.DecrementBlackInHand()
            self.state = Gamestate.O_to_remove if IsInMill(self.board.black,i) \
                        else Gamestate.X_to_place if self.board.GetWhiteInHand()>0 \
                        else Gamestate.X_to_move if self.board.WhiteHasLegalMove() \
                        else Gamestate.O_wins
            return True
        
        # Not X_to_place or O_to_place
        else:
            return False
        
    
    def Undo(self) -> None:
        """
        Without keeping track of previous states, we cannot have an undo.
        Forward defining this for the BoardstateWithHistory class.
        """
        pass
        

    # -------------------------------------------------------
    # High-level composite actions
    # -------------------------------------------------------

    def Action(self, i:int, j:int, k:int) -> int:
        """
        Performs a full action (placement/movement/removal) based on the current phase.

        Arguments:
            i -> Move from here
            j -> Move to here or place piece here
            k -> Remove opponent's piece here

        Returns:
            0 -> invalid action
            1 -> placement
            2 -> movement
            3 -> placement + removal
            4 -> movement + removal
        """
        r = 0
        if self.state==Gamestate.X_to_place or self.state==Gamestate.O_to_place:
            if self.Place(j):
                r = 1
            else:
                return 0
        elif self.state==Gamestate.X_to_move or self.state==Gamestate.O_to_move:
            if self.Move(i,j):
                r = 2
            else:
                return 0
        if self.state==Gamestate.X_to_remove or self.state==Gamestate.O_to_remove:
            if self.Remove(k):
                return 2 + r
            else:
                self.Undo()
                return 0
        else:
            return r
    
    def ActionUnderRotation(self, i:int, j:int, k:int) -> int:
        """
        Applies the given action after rotating the board to its canonical equivalent.

        Arguments:
            i -> Move from here (in the canonical coordinates)
            j -> Move to here or place piece here (in the canonical coordinates)
            k -> Remove opponent's piece here (in the canonical coordinates)

        Returns:
            0 -> invalid action
            1 -> placement
            2 -> movement
            3 -> placement + removal
            4 -> movement + removal
        """
        _, r = the_rotation_lookup.GetEquivalenceBoard(self.board)
        ir = ApplyInverseIndexRotation(i,r) if (i>=0 and i<24) else -1
        jr = ApplyInverseIndexRotation(j,r) if (j>=0 and j<24) else -1
        kr = ApplyInverseIndexRotation(k,r) if (k>=0 and k<24) else -1
        return self.Action(ir,jr,kr)


    # -------------------------------------------------------
    # Mask generation and move counting
    # -------------------------------------------------------

    def GetLegalRemoveMask(self, eq_board:Board = None) -> np.ndarray:
        """Returns a boolean mask of legal removal options."""

        remove_mask:np.ndarray = np.full((24), False)

        if eq_board is None:
            eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)

        their_board = eq_board.black if self.state==Gamestate.X_to_move or self.state==Gamestate.X_to_place \
            else eq_board.white if self.state==Gamestate.O_to_move or self.state==Gamestate.O_to_place \
            else None
        if their_board is None:
            raise Exception(f'Getting remove mask for board in state {self.state}')
        
        for k in range(24):
            if (SingleTileBitboard(k) & their_board) and ((not IsInMill(their_board,k)) or (not HasPieceNotInMill(their_board))):
                remove_mask[k] = True

        return remove_mask
    

    def GetPlacementMasks(self, eq_board:Board = None) -> tuple[np.ndarray,np.ndarray]:
        """
        Returns two boolean masks:

            mask_causes_removal[k] = True  --> placing on tile k forms a mill
            mask_no_removal[k]     = True  --> placing on tile k does NOT form a mill

        Optionally uses a precomputed equivalent (rotated) board.
        """

        mask_causes_removal:np.ndarray = np.full((24), False)
        mask_no_removal:np.ndarray = np.full((24), False)

        if eq_board is None:
            eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)

        empty = eq_board.GetEmpty()
        our_board = eq_board.white if self.state==Gamestate.X_to_place \
                else eq_board.black if self.state==Gamestate.O_to_place \
                else None
        if our_board is None:
            return mask_causes_removal, mask_no_removal
        
        for k in range(24):
            if (SingleTileBitboard(k) & empty)!=0:
                if (IsInMill(our_board | SingleTileBitboard(k),k)):
                    mask_causes_removal[k] = True
                else:
                    mask_no_removal[k] = True

        return mask_causes_removal, mask_no_removal


    def GetMoveMasks(self, eq_board:Board = None) -> tuple[np.ndarray,np.ndarray]:
        """
        Returns two boolean masks:

            mask_causes_removal[i, j] = True  -->  moving from i -> j forms a mill
            mask_no_removal[i, j]     = True  -->  moving from i -> j does NOT form a mill

        Optionally uses a precomputed equivalent (rotated) board.
        """
        mask_causes_removal:np.ndarray = np.full((24, 24), False)
        mask_no_removal:np.ndarray = np.full((24, 24), False)
        
        if eq_board is None:
            eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)

        empty = eq_board.GetEmpty()

        our_board = eq_board.white if self.state==Gamestate.X_to_move \
            else eq_board.black if self.state==Gamestate.O_to_move \
            else None
        if our_board is None:
            return mask_causes_removal, mask_no_removal
        
        for i in range(24):
            if (SingleTileBitboard(i) & our_board)==0:
                continue
            for j in range(24):
                if (SingleTileBitboard(j) & empty)!=0 and (Count1s(our_board)==3 or IsAdjacent(i,j)):
                    if (IsInMill(our_board ^ SingleTileBitboard(i) ^ SingleTileBitboard(j),j)):
                        mask_causes_removal[i,j] = True
                    else:
                        mask_no_removal[i,j] = True

        return mask_causes_removal, mask_no_removal
    

    # -------------------------------------------------------
    # Utility checks and mask aggregation
    # -------------------------------------------------------

    def AnyWhiteMoveMakesMill(self) -> bool:
        """
        Returns True if any possible white move (ignoring flying)
        would complete a mill on the current board.
        Used in tree search to prevent a player with three stones
        from playing a move which loses immendiately.
        """
        for i in GetPieces(self.board.GetEmpty()):
            for both_required, one_of_these in zip(GetMillOpportunityBothRequiredBitboards(i),GetMillOpportunityOneRequiredBitboards(i)):
                if Count1s(both_required & self.board.white)==2 and Count1s(one_of_these & self.board.white)>0:
                    return True
        return False
    

    def GetAllMasks(self) -> list:
        """
        Returns a concatenated vector of all legality masks:

            [ to_move_flag,
              move_causes_removal.flatten(),
              move_no_removal.flatten(),
              placement_causes_removal,
              placement_no_removal,
              legal_removes ]

        """
        to_move = self.ToMove()
        eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)
        legal_moves_which_mill, legal_moves_which_dont_mill = self.GetMoveMasks(eq_board=eq_board)
        legal_moves_which_mill = legal_moves_which_mill.flatten()
        legal_moves_which_dont_mill = legal_moves_which_dont_mill.flatten()
        legal_placements_which_mill, legal_placements_which_dont_mill = self.GetPlacementMasks(eq_board=eq_board)
        legal_removes = self.GetLegalRemoveMask(eq_board=eq_board)
        return np.concatenate(([to_move], legal_moves_which_mill, legal_moves_which_dont_mill, legal_placements_which_mill, legal_placements_which_dont_mill, legal_removes))
    

    def GetNumberOfLegalMoves(self) -> int:
        """
        Returns the total number of legal move combinations (including
        removal options when a mill is formed).
        """
        eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)
        moves_mill, moves_no_mill = self.GetMoveMasks(eq_board=eq_board)
        n_moves_no_mill = np.count_nonzero(moves_no_mill)
        n_moves_mill = np.count_nonzero(moves_mill)
        n_removes = np.count_nonzero(self.GetLegalRemoveMask(eq_board=eq_board))
        return n_moves_no_mill + n_moves_mill*n_removes        


    # -------------------------------------------------------
    # Turn and player state helpers
    # -------------------------------------------------------
    
    def ToMove(self) -> bool:
        """Returns True if the current state is X_to_move or O_to_move."""
        return self.state==Gamestate.X_to_move or self.state==Gamestate.O_to_move
                
    def ToPlace(self) -> bool:
        """Returns True if the current state is X_to_place or O_to_place."""
        return self.state==Gamestate.X_to_place or self.state==Gamestate.O_to_place
    
    def IsXToAct(self) -> bool:
        """Returns True if it's currently X's turn to act (place/move/remove)."""
        return self.state==Gamestate.X_to_place or self.state==Gamestate.X_to_move or self.state==Gamestate.X_to_remove


    # -------------------------------------------------------
    # Neural network representation and reward
    # -------------------------------------------------------

    def Representation(self) -> np.ndarray:
        """
        Encodes the board as a fixed-size numeric vector for RL or NN input.

        Layout:
            [0-23]   -> white bitboard
            [24-47]  -> black bitboard
            [48-57]  -> one-hot white stones in hand (10 entries)
            [58-67]  -> one-hot black stones in hand (10 entries)
            Total length = 68
        """
        eq_board, _ = the_rotation_lookup.GetEquivalenceBoard(self.board)
        rep = np.zeros(68)

        for n in range(24):
            rep[n]    = int((eq_board.white & (1 << n))!=0)
            rep[n+24] = int((eq_board.black & (1 << n))!=0)

        wih = eq_board.GetWhiteInHand()
        bih = eq_board.GetBlackInHand()
        for n in range(10):
            if n==wih:
                rep[48+n] = 1
            if n==bih:
                rep[58+n] = 1

        return rep


    def RewardValue(self) -> float:
        """
        Returns a reward value depending on the final game result:
            +1.0 for X win
            -1.0 for O win
            +0.2 for tie with only 3 black stones
            -0.2 for tie with only 3 black stones
            bias between -0.4 and +0.4 for tie otherwise
            None if the state is not terminal

        Ties are biased to encourage the model to learn more "winning"
        states, even in tied games.

        Reward is given for ties based on the number of legal moves available for each side:
            +0.02 per legal move for X
            -0.02 per legal move for O
            up to a limit of +/- 0.4

        """
        if self.state==Gamestate.X_wins:
            return 1
        elif self.state==Gamestate.O_wins:
            return -1
        elif self.state==Gamestate.game_tie:
            # return 0
            if self.board.GetWhiteOnBoard()==3:
                return -0.2
            elif self.board.GetBlackOnBoard()==3:
                return 0.2
            else:
                test_board = Boardstate(self)
                test_board.state = Gamestate.X_to_move
                n_legal_white = test_board.GetNumberOfLegalMoves()
                test_board.Invert()
                n_legal_black = test_board.GetNumberOfLegalMoves()
                score = (n_legal_white - n_legal_black)/50.
                return min(0.4, max(score,-0.4))
        return None


    # -------------------------------------------------------
    # Endgame database lookup
    # -------------------------------------------------------

    def CheckEndgameDatabase(self, verbose=False) -> None:
        """
        Checks if the board corresponds to a 3v3 endgame position
        and updates the game state according to the precomputed
        endgame database result.
        When called, this will set any 3v3 game to a terminal state.
        """
        if self.board.GetWhiteInHand()>0 or self.board.GetBlackInHand()>0:
            return
        if Count1s(self.board.white)==3 and Count1s(self.board.black)==3:
            if verbose:
                print("Looking up state")
                self.Print()
            result = the_endgames.GetEntry(self.board.Encode())[0]
            if result==0:
                self.state = Gamestate.game_tie
            elif self.state==Gamestate.X_to_move:
                self.state = Gamestate.X_wins if result==1 else Gamestate.O_wins
            elif self.state==Gamestate.O_to_move:
                self.state = Gamestate.O_wins if result==1 else Gamestate.X_wins
            if verbose:
                print("tie" if self.state==Gamestate.game_tie else "X wins" if self.state==Gamestate.X_wins else "O wins" if self.state==Gamestate.O_wins else "other....")

