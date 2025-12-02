"""
File: tablebase/endgame_solver.py
Gareth Smith, 2025

Utilities for enumerating and processing all Nine Men's Morris 3v3 endgame positions,
and for performing forward / retrograde analysis to populate an endgame lookup table.

This module contains:
 - generators for all 3v3 boards and specialised subsets (boards with mills)
 - helpers to generate predecessor positions (boards one move away)
 - functions that drive retrograde analysis using an EndgameLookup instance
 - forward-search helpers (minmax) used when endgame table entries are missing

Notes:
 - Boards and moves are represented with 24-bit bitboards packed into Board objects.
 - Many routines work in the "X (white) to move" orientation; where necessary
   the code explicitly inverts boards before generating predecessors.
"""


import numpy as np
from misc.helpers import *
from itertools import combinations
from boardgame.board import Board
from random import choice
from tablebase.endgame_lookup import EndgameLookup
from time import time
from collections import deque



# ---------------------------------------------------------------------
#  3v3 board state generators
# ---------------------------------------------------------------------


def GenerateAllBoards() -> list[Board]:
    """
    Generate all possible 3v3 boards (where both white and black have 3 pieces).

    Returns
    -------
    list[Board]
        All Board objects with exactly 3 white pieces and 3 black pieces.
    """
    all_boards:list[Board] = []
    for i1,i2,i3 in combinations(range(24),3):
        white = (SingleTileBitboard(i1) | SingleTileBitboard(i2) | SingleTileBitboard(i3))
        for j1,j2,j3 in combinations([j for j in range(24) if (j!=i1 and j!=i2 and j!=i3)],3):
            black = (SingleTileBitboard(j1) | SingleTileBitboard(j2) | SingleTileBitboard(j3))
            b = Board()
            b.white = white
            b.black = black
            all_boards.append(b)
    return all_boards

    
def GenerateBoardsWithMill() -> list[Board]:
    """
    Generate all 3v3 boards in which white has a mill.
    """
    boards:list[Board] = []
    # Generates all white bitboards with a mill
    white_bbs = [GenerateMillBitboard(i,0) for i in range(24) if i%2==1] + [GenerateMillBitboard(9,1),GenerateMillBitboard(11,1),GenerateMillBitboard(13,1),GenerateMillBitboard(15,1)]
    for white_bb in white_bbs:
        # Generates all combinations of black bitboards (mill not required)
        possibilities = combinations(range(24),3)
        for black_ids in possibilities:
            black_bb = SingleTileBitboard(black_ids[0]) | SingleTileBitboard(black_ids[1]) | SingleTileBitboard(black_ids[2])
            # Excludes any black bitboards which overlaps with the white bitboard
            if (white_bb & black_bb)==0:
                b = Board()
                b.white = white_bb
                b.black = black_bb
                boards.append(b)
    return boards


# ---------------------------------------------------------------------
# Helper fulnctions
# ---------------------------------------------------------------------


def GenerateBoardsBeforeXMove(b:Board) -> list[tuple[Board,int,int]]:
    """
    Enumerate boards that result from a single X (white) move on board `b`.
    Equivalently generates boards before a each white move,
    appropriately switching the interpretation of target and piece.

    Returns
    ------
    list[ (new_board, target, piece) ]
      - new_board: Board after the move has been executed
      - target: destination index (tile moved to)
      - piece: source index (tile moved from)
    """
    boardlist:list[tuple[Board,int,int]] = []
    for piece in GetPieces(b.white):
        for target in GetPieces(b.GetEmpty()):
            new = Board(b)
            new.white ^= (SingleTileBitboard(piece) | SingleTileBitboard(target))
            boardlist.append((new,target,piece))
    return boardlist


def GenerateInitialEndgameTable(LU:EndgameLookup) -> None:
    """
    Populate the EndgameLookup `LU` with boards that are one X move away from a win.

    The function iterates over boards where white already has a mill, and then
    checks all predecessor positions for moves that immediately win for X.
    If a predecessor is not present in LU it is added with the winning move encoded.
    """
    millboards = GenerateBoardsWithMill()
    for i in range(len(millboards)):
        if i%1000==0:
            print(f'Processing mill bitboard {i}/{len(millboards)}')
        mb = millboards[i]
        for (board, piece, target) in GenerateBoardsBeforeXMove(mb):
            if not LU.HasEntry(board.Encode()):
                LU.AddEntry(board.Encode(),LU.EncodeOutcome(1,piece,target),0)


def PrintAllUnsolved(LU:EndgameLookup) -> None:
    """
    Print every board that is currently unsolved or has unexplored options.
    """
    for b in GenerateAllBoards():
        key = b.Encode()
        if (not LU.HasEntry(key)) or LU.GetEntryUnexploredCount(key)>0:
            b.Print()


# ---------------------------------------------------------------------
# Retrograde analysis
# ---------------------------------------------------------------------


def ProcessBoard(LU:EndgameLookup, b:Board) -> list[Board]:
    """
    Process a solved board `b` using retrograde analysis and propagate solutions to predecessors.

    Returns
    -------
    list[Board]
        List of predecessor boards that became newly solved as a consequence
        of processing `b`.

    Behaviour preserved exactly from original code. Inline comments explain
    intent of each step.
    """
    solved_boards:list[Board] = []
    eval = LU.GetEntry(b.Encode())[0]
    board = b.GetInverted()
    predecessors,pieces,targets = zip(*GenerateBoardsBeforeXMove(board))
    pred_eval = -1*eval
    if pred_eval==1:
        for i in range(len(predecessors)):
            pred:Board = predecessors[i]
            piece: int = pieces[i]
            target: int = targets[i]
            key:np.int32 = pred.Encode()
            if LU.HasEntry(key):
                if LU.GetEntryUnexploredCount(key) <=0:
                    continue
                if LU.GetEntry(key)[0]!=1:
                    LU.ModifyEntry(key,val=LU.EncodeOutcome(1,piece,target),ux=0)
                    solved_boards.append(pred)
            else:
                LU.AddEntry(key,LU.EncodeOutcome(1,piece,target),0)
                solved_boards.append(pred)
    else:
        for i in range(len(predecessors)):
            pred:Board = predecessors[i]
            piece: int = pieces[i]
            target: int = targets[i]
            key:np.int32 = pred.Encode()
            if LU.HasEntry(key):
                count:np.int8 = LU.GetEntryUnexploredCount(key) - 1
                outcome, oldpiece, oldtarget = LU.GetEntry(key)
                if count<0:
                    continue                    
                else:
                    if outcome==-1:  # the old outcome is -1. so the new outcome is either better or the same.
                        LU.ModifyEntry(key,val=LU.EncodeOutcome(pred_eval,piece,target),ux=count)
                    else:
                        LU.ModifyEntry(key,ux=count)
                    if count==0:
                        solved_boards.append(pred)

            else:
                LU.AddEntry(key,LU.EncodeOutcome(pred_eval,piece,target),3*18-1)
    # Update this board to processed
    LU.ModifyEntry(b.Encode(),ux=-1)
    return solved_boards 



def PerformRetrogradeAnalysis(LU:EndgameLookup, max_depth:int) -> None:
    """
    Perform retrograde analysis starting from fully-explored entries in LU.

    The function uses a deque as a stack of processed boards; newly solved
    predecessors are appended for iterative propagation up to `max_depth`.
    """

    solved_board_stack:deque[Board] = deque([])

    if not LU.ReadArray():
        print("Generating initial endgame table.")
        GenerateInitialEndgameTable(LU)

    print("Generating solved board stack from lookup table.")
    for b in GenerateAllBoards():
        if LU.HasEntry(b.Encode()):
            if LU.GetEntryUnexploredCount(b.Encode())==0:  # Fully explored but not processed
                solved_board_stack.append(b)

    print(f'Solved board stack length: {len(solved_board_stack)}')  # Should be 1056096 (i.e. not 1149120) out of 2691920 endgames
    depth_stack = deque([1]*len(solved_board_stack))

    print("Beginning retrograde analysis")
    iters = 0
    t0 = time()
    t1 = time()
    while len(solved_board_stack)>0:
        if iters%10000==0:
            print(f'Iterations: {iters}   Solved board stack length: {len(solved_board_stack)} ')
        iters+=1
        if iters%100000==0:
            print("Saving...")
            LU.SaveArray()
            LU.PrintStats()
            print("Done saving")
            print(f'Last 100000 iterations: {time()-t1} seconds')
            t1 = time()
        solved_board = solved_board_stack.popleft()
        solved_board_depth = depth_stack.popleft()
        if solved_board_depth>max_depth:
            continue
        newly_solved:list[Board] = ProcessBoard(LU,solved_board)
        new_depth = solved_board_depth+1
        if new_depth<=max_depth:
            for new_board in newly_solved:
                solved_board_stack.append(new_board)
                depth_stack.append(new_depth)
    print(f'Done retrograde analysis with depth {max_depth}')
    print("Saving...")
    LU.SaveArray()
    LU.PrintStats()
    print("Done saving")
    print(f'Total time: {time()-t1} seconds')
    t0 = time()



def RetrogradeAnalysisForAVeryLongTime(LU:EndgameLookup) -> None:
    """
    Run retrograde analysis iteratively with progressively deeper propagation.
    This wraps `PerformRetrogradeAnalysis` at a sequence of depth increments.
    """
    entries = []
    solved = []
    processed = []
    depths = [1,2,3,5,8,11,15,20,25,30]
    depth_increases = [1,1,1,2,3,3,4,5,5,5]
    for i in range(10):
        depth = depths[i]
        depth_increase = depth_increases[i]
        entries.append(len(LU.keys)/2691920.*100)
        solved.append(len(list(filter(lambda x: x <= 0, LU.unexplored_options)))/2691920.*100)
        processed.append(len(list(filter(lambda x: x <= -1, LU.unexplored_options)))/2691920.*100)

        print("~~~~~~~~~~~~~~")
        print(f'Starting new retrograde analysis!')
        print(f'Current depth: {depth}')
        print(f'Current depth increase: {depth_increase}')
        print("")
        print("Results so far:")
        print(f'Depths = {[0]+depths}')
        print(f'Entries (%) = {entries}')
        print(f'Solved (%) = {solved}')
        print(f'Processed (%) = {processed}')
        print("~~~~~~~~~~~~~~")

        PerformRetrogradeAnalysis(LU,depth_increase)



# ---------------------------------------------------------------------
# Forward processing
# ---------------------------------------------------------------------


def ForwardProcessBoard(LU:EndgameLookup, b:Board, maxdepth:int) -> tuple[int,int,int]:
    """
    Forward-search for a best outcome from board `b` with recursive minmax using the lookup table.

    Returns
    -------
    (outcome, piece, target)
      - outcome: -1/0/1 predicted outcome for the side to move (preserved semantics)
      - piece, target: the move leading to this outcome (source index, destination)
    """
    best_outcome = -2
    best_piece = -1
    best_target = -1
    for (board, target, piece) in GenerateBoardsBeforeXMove(b):
        nextboard = board.GetInverted()
        key = nextboard.Encode()

        # This move is in the lookup table
        if LU.HasEntry(key) and LU.GetEntryUnexploredCount(key)<=0:
            if -1*LU.GetEntry(key)[0] > best_outcome:
                best_outcome = -1*LU.GetEntry(key)[0]
                best_piece, best_target = piece, target

        # Not in the lookup table, use minmax
        else:
            best_outcome = MinMaxBoard(LU, nextboard, 1, maxdepth)
            best_piece, best_target = piece, target

        # Found a win, early exit
        if best_outcome==1:
            break

    return (best_outcome, best_piece, best_target)



def MinMaxBoard(LU:EndgameLookup, b:Board, depth:int, maxdepth:int) -> int:
    """
    Recursive minmax to evaluate board b up to `maxdepth`.
    Equivalent to ForwardProcessBoard, but without returning the winning move.

    Returns:
      - best outcome in [-1, 0, 1] (preserved behaviour)
    """
    if depth>=maxdepth:
        return 0
    best_outcome = -2
    for (board, _, _) in GenerateBoardsBeforeXMove(b):
        nextboard = board.GetInverted()
        key = nextboard.Encode()

        # This move is in the lookup table
        if LU.HasEntry(key) and LU.GetEntryUnexploredCount(key)<=0:
            if -1*LU.GetEntry(key)[0] > best_outcome:
                best_outcome = -1*LU.GetEntry(key)[0]

        # Not in the lookup table, use minmax
        else:
            best_outcome = MinMaxBoard(LU, nextboard, depth+1, maxdepth)

        # Found a win, early exit
        if best_outcome==1: # Found a win, we're done
            break
    return best_outcome



def ForwardProcessAllRemaining(LU:EndgameLookup) -> None:
    """
    Iterate over all 3v3 boards missing from LU (or with unexplored options)
    and fill them using ForwardProcessBoard with a bounded search depth.
    """
    c_total = 0
    c_win = 0
    for b in GenerateAllBoards():
        key = b.Encode()
        if (not LU.HasEntry(key)) or LU.GetEntryUnexploredCount(key)>0:
            c_total += 1
            (outcome, piece, target) = ForwardProcessBoard(LU,b,8)
            if LU.HasEntry(key):
                LU.ModifyEntry(key,val=LU.EncodeOutcome(outcome,piece,target),ux=0)
            else:
                LU.AddEntry(key,val=LU.EncodeOutcome(outcome,piece,target),ux=0)
            if c_total%100==0:
                b.Print()
                print(f'Move found: {piece} -> {target}. Leads to outcome {outcome}')
            if outcome == 1:
                c_win += 1
    print(f'Winning moves found on {c_win} / {c_total} boards')


# ---------------------------------------------------------------------
# Script entry point, to generate the lookup table for the first time.
# ---------------------------------------------------------------------

if __name__=="__main__":
    LU = EndgameLookup()
    LU.PrintStats()

    RetrogradeAnalysisForAVeryLongTime(LU)
    LU.PrintStats()
    LU.SaveArray()

    ForwardProcessAllRemaining(LU)
    LU.PrintStats()
    LU.SaveArray()
    

