"""
boardgame/player_NN_MCTS.py
Gareth Smith, 2025

Neural-network-guided Monte Carlo Tree Search player for Nine Men's Morris.

This player:
- Wraps a neural network policy/value model
- Uses MCTS to select actions
- Automatically handles board inversion (so the NN always sees X-to-act)
- Uses tablebase endgame lookup when both players have exactly 3 stones

Methods implemented for game integration:
    - GetPlacement()
    - GetMove()
    - GetRemoval()
"""


from misc.helpers import *
from misc.rotation_logic import ApplyInverseIndexRotation
from misc.rotation_lookup import the_rotation_lookup
from boardgame.boardstate import Boardstate
from boardgame.boardstate_with_history import BoardstateWithHistory
from random import choice
from tablebase.endgame_lookup import EndgameLookup
from engine.mcts import MonteCarloTreeSearch
import torch

class Player_NN_MCTS():
    """
    Player controlled by a neural network + Monte Carlo Tree Search.

    - If it's not X to act, the board is inverted so the NN always treats
      itself as X. Returned actions are rotated back afterward.

    - Stores 'next_removal' so the chosen removal square can be provided
      after placing or moving.

    - Uses endgame lookup table if both players have exactly 3 pieces.
    """
    def __init__(self, model, args, device=torch.device('mps'), isX=False, verbose=0) -> None:
        self.isX = isX
        self.LU = EndgameLookup()
        self.model = model
        self.verbose = verbose
        self.next_removal = 0
        self.mcts = MonteCarloTreeSearch(self.model,device,args,verbose=verbose,add_dirichlet=False)


    # -----------------------------------------------------------
    #  MCTS query
    # -----------------------------------------------------------

    def GetAction(self, state:Boardstate):
        """
        Runs MCTS on the given state and returns (i, j, k) where:
            i = start square (or -1 if placement)
            j = destination / placement square
            k = removal square
        All returned indices are rotated back to the root orientation.
        """

        # Copy state and convert to turn invariant orientation
        test_state = BoardstateWithHistory(state)
        if not state.IsXToAct():
            test_state.Invert()

        # Run MCTS on a batch of size 1
        _, chosen_actions = self.mcts.RunTreeSearch([test_state],temperature=0.0,isX_for_debug=self.isX)
        action = chosen_actions[0]

        # Recover rotation used for equivalence class canonicalization 
        _, r = the_rotation_lookup.GetEquivalenceBoard(test_state.board)

        # Decode action
        i, j, k = action//576, (action//24)%24, action%24

        # Rotate back to original frame
        ir = ApplyInverseIndexRotation(i,r) if (i>=0 and i<24) else -1
        jr = ApplyInverseIndexRotation(j,r) if (j>=0 and j<24) else -1
        kr = ApplyInverseIndexRotation(k,r) if (k>=0 and k<24) else -1

        if self.verbose>=2:
            print(f'Selecting action {ir} -> {jr}, remove {kr}')
        return ir, jr, kr


    # -----------------------------------------------------------
    #  Interaction with Game object
    # -----------------------------------------------------------

    def GetPlacement(self, boardstate: Boardstate) -> int:
        """
        For placement phase. Returns just the placement square j.
        Stores the chosen removal square for later.
        """
        _, j, k = self.GetAction(boardstate)
        self.next_removal = k
        return j

    def GetMove(self, boardstate: Boardstate) -> tuple[int,int]:
        """
        For movement phase. Returns (i, j).
        Uses endgame lookup when both players have exactly 3 pieces.
        Stores the chosen removal square for later.
        """
        endgame = (Count1s(boardstate.board.white)==3 and Count1s(boardstate.board.black)==3)

        # Endgame - use lookup table
        if endgame:
            key = boardstate.board.Encode() if self.isX else boardstate.board.GetInverted().Encode()
            if self.LU.HasEntry(key) and self.LU.GetEntryUnexploredCount(key)<=0:
                (outcome, piece, target) = self.LU.GetEntry(key)
                if self.verbose>=2:
                    print(f'Lookup table used...')
                    print(f'Outcome: {outcome}')
                    print(f'Piece: {piece}')
                    print(f'Target: {target}')
                return (piece, target)
            
        # Not endgame - use MCTS
        else:
            i, j, k = self.GetAction(boardstate)
            self.next_removal = k
            return i, j

    
    def GetRemoval(self, boardstate: Boardstate) -> int:
        """
        For removal phase.
        If in an endgame, choose randomly as any capture is an immediate win.
        Otherwise, use the previously computed next_removal from the MCTS.
        """
        endgame = (Count1s(boardstate.board.white)==3 and Count1s(boardstate.board.black)==3)
        if endgame:
            options = GetPieces(boardstate.board.black if self.isX else boardstate.board.white)
            return choice(options)
        else:
            return self.next_removal
