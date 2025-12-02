"""
File: training/training_example_generator.py
Gareth Smith, 2025

This module provides the TrainingExampleGenerator class, which is responsible for
generating self-play training examples for the Nine Men's Morris reinforcement
learning agent.

The generator uses a Monte Carlo Tree Search (MCTS) guided by the current neural
network model to simulate multiple games from a set of initial board positions.
It produces tuples of (Boardstate, policy vector, game outcome) that are used by
the Trainer for supervised learning of the neural network.

Key components:
- ExecuteEpisodes: Runs multiple self-play games in parallel, applying MCTS at
  each move and collecting state-action pairs with the corresponding outcomes.
- Supports temperature-based exploration and optional verbose logging.
"""

import numpy as np
from misc.board_utils import GenerateABoard
from boardgame.board import *
from boardgame.boardstate import *
from boardgame.boardstate_with_history import BoardstateWithHistory
from engine.mcts import *


class TrainingExampleGenerator:
    """
    Generates self-play training examples using MCTS guided by a neural network.

    Attributes:
        verbose (int): Verbosity level of output.
        args (dict): Configuration parameters for training and MCTS.
        mcts (MonteCarloTreeSearch): MCTS instance used to simulate game steps.
    """

    def __init__(self, model, device, args, verbose=0):
        self.verbose = verbose
        self.args = args
        self.mcts = MonteCarloTreeSearch(model,device,self.args,add_dirichlet=True)

    def ExecuteEpisodes(self, initial_positions, printgame=-1):
        """
        Run multiple self-play games and collect training examples.

        Args:
            initial_positions (list[tuple[int,int]]): Starting board positions as (white_pieces, black_pieces).
            printgame (int, optional): Controls printing of game moves; -1 = no print, higher values = more verbose.

        Returns:
            list[tuple[Boardstate, np.ndarray, float]]: Finalized training examples consisting of:
                - Boardstate: Snapshot of the board at a given move.
                - np.ndarray: MCTS-derived policy probabilities for legal actions.
                - float: Game outcome from the perspective of the player at that move (+1, 0, -1).
        
        Notes:
            - Multiple games are run in parallel according to args['numEps'].
            - Uses temperature-based exploration for early moves and deterministic moves later.
            - Rewards are propagated back through the move history with alternating signs to account for player perspective.
            - States with no legal moves are regenerated to ensure valid gameplay.
        """

        N_games = self.args['numEps']
        N_pos = len(initial_positions)
        states = []
        for i in range(N_games):
            ip1, ip2 = initial_positions[i%N_pos]
            if ip1>9 or ip2>9:
                boardstate = BoardstateWithHistory(GenerateABoard(1, 1, N_w_in_hand=8, N_b_in_hand=8), Gamestate.X_to_place)
            else:
                boardstate = BoardstateWithHistory(GenerateABoard(ip1, ip2), Gamestate.X_to_move)
            while ip1<=9 and ip2<=9 and not boardstate.board.WhiteHasLegalMove():  # Make sure white has a legal move
                boardstate = BoardstateWithHistory(GenerateABoard(ip1, ip2), Gamestate.X_to_move)
            states.append(boardstate)
        train_examples = [[] for _ in range(N_games)]
        train_examples_finalized = []

        move_number = 0
        temp_threshold = self.args['temp_threshold']

        while any(s is not None for s in states):

            if self.verbose >= 1 and move_number%1==0:
                print(f'Move {move_number} - ({np.count_nonzero([(state is not None) for state in states])}/{N_games}) games ongoing')

            action_probabilties, _, new_states, rewards = self.mcts.RunGameStep(states,move_number,temperature=(1.0 if move_number < temp_threshold else 0),printgame=printgame)

            move_number += 1

            for i_game in range(N_games):

                state:BoardstateWithHistory = states[i_game]
                if state is None:
                    continue
                
                action_probs = action_probabilties[i_game]
                train_examples[i_game].append((Boardstate(state), action_probs))

                state = new_states[i_game]
                reward = rewards[i_game]

                if reward is not None:
                    true_reward = reward*((-1)**(move_number%2))
                    if self.verbose >= 1:
                        print(f'  -> Game {i_game} over - {len(state.board_history)} ({move_number}) moves - {"X wins!" if true_reward==1 else "O wins!" if true_reward==-1 else "game tie." if true_reward==0 else "bad reward"}  Yielded {len(train_examples[i_game])} training states.')
                    for i_ex in range(len(train_examples[i_game])):
                        hist_state, hist_action_probs = train_examples[i_game][i_ex]
                        ex_reward = ((-1)**i_ex) * true_reward
                        train_examples_finalized.append((hist_state, hist_action_probs, ex_reward))
                    states[i_game] = None
                else:
                    states[i_game] = state
        
        return train_examples_finalized
