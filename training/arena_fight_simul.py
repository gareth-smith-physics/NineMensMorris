"""
File: training/arena_fight_simul.py
Gareth Smith, 2025

Arena Fight Simulation for Nine Men's Morris

------------

This module implements the *Arena* system used to evaluate and compare two
trained (or untrained) Nine Men's Morris neural network models by having them
play a large set of games from a diverse collection of starting positions.

The evaluation includes:
    • Fixed start positions with (white_stones, black_stones) combinations
      up to a configurable number of pieces.
    • A configurable number of games starting from the empty board.
    • Symmetric evaluation: each model plays both as X/white and O/black.
    • MCTS-driven move selection using each model's policy/value output.
    • Aggregation of results into win/draw/loss tables.
    • Automatic generation of annotated heatmaps and summary bar charts.
    • Optional automatic promotion of a challenger model to “champion”.

The Arena provides a statistically meaningful comparison between two models
by sampling positions across piece counts and using identical MCTS parameters.
It is intended for automated benchmarking during model development and tuning.

This file defines:
    • score_fraction  - helper used by the heatmap visualizer
    • Arena           - orchestrates all fight simulations
    • plot_arena_heatmap_with_summary - visualization and logging

Usage
-----
From command line:
    python arena_fight_simul.py <modelA> <modelB>

Examples:
    python arena_fight_simul.py latest champion
    python arena_fight_simul.py trainup_v5_1 from_scratch
"""


import torch
import numpy as np
import matplotlib.pyplot as plt
from misc.board_utils import GenerateABoard
from boardgame.board import *
from boardgame.boardstate import *
from engine.model import NMM_Model
from engine.mcts import MonteCarloTreeSearch
from boardgame.boardstate_with_history import BoardstateWithHistory
from shutil import copyfile
import os
import sys
import json

args = {
    'num_simulations': 100,         # Total number of MCTS simulations to run when deciding on a move to play
    'MCTS_batch_size': 128,          # Maximum number of simulations before expanding all scheduled nodes
    'time_per_move': 10,
    'discount': 0.995,
    'temp_threshold': 10,
    'MCTS_buffer_timeout': 3
}

def score_fraction(val):
    """
    Compute the normalized score fraction: (wins + 0.5 * draws) / total games.

    Parameters
    ----------
    val : sequence of length 3
        val = [wins, draws, losses]

    Returns
    -------
    float
        Fractional score in [0, 1], or NaN if the total number of games is zero.
    """
    w, d, l = val[:3]
    t = w + d + l
    return (w + 0.5 * d) / t if t > 0 else np.nan


# ---------------------------
# --- Arena class definition
# ---------------------------

class Arena:
    """
    Arena controller for evaluating two Nine Men's Morris neural network models.

    The Arena repeatedly plays games between two models using MCTS to select
    moves. The evaluation is done across:
        • Randomly generated midgame positions with varying piece counts.
        • A configurable number of games starting from the initial board.
        • Both color assignments for fairness (each model plays white and black).

    Parameters
    ----------
    max_pieces : int
        Maximum number of stones allowed for either side in generated positions.
    games_per_position : int
        Number of games to play for each (white_count, black_count) pair.
    games_from_start : int
        Number of complete games played from the empty start.
    verbose : int
        Verbosity level. Higher values print per-move and per-game details.

    Attributes
    ----------
    device : torch.device
        Device used for model inference.
    """
    def __init__(self, max_pieces=9, games_per_position=4, games_from_start=100, verbose=1):
        self.device = torch.device('mps')
        self.max_pieces = max_pieces
        self.games_per_position = games_per_position
        self.games_from_start = games_from_start
        self.verbose = verbose

    def Fight(self, modelname_1, modelname_2):
        """
        Run a full arena match between two models.

        Loads both models and their corresponding hyperparameters, creates MCTS
        instances, generates initial positions, and then plays all games twice:
        once with model1 as white and once with model1 as black.

        Results include:
            • Win/draw/loss tallies from fixed midgame positions.
            • Separate tallies for games starting from the initial placement phase.
            • Summary statistics printed to console.
            • A heatmap + bar chart figure saved to arena_log/.

        Parameters
        ----------
        modelname_1 : str
            Identifier of the first model (white in the first half).
        modelname_2 : str
            Identifier of the second model.

        Returns
        -------
        (winner_name, args_dict)
            The name of the model that scored higher overall, and its args.
        """
        print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print(f'Arena fight! {modelname_1} vs. {modelname_2}')
        print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')

        # Load args
        args_1 = LoadArgs("./models/"+modelname_1+".json")
        args_2 = LoadArgs("./models/"+modelname_2+".json")

        # Set args for a fair fight
        verbosity = self.verbose

        # Set up results tracking and start positions
        model1_outcome = [{1:0, 0:0, -1:0}, {1:0, 0:0, -1:0}]
        results = [{},{}]
        results_from_start = [[0,0,0],[0,0,0]]
        positions = []
        for w in (3,4,5,6,7,8,9):
            for b in (3,4,5,6,7,8,9):
                positions.append((w,b))
        positions = positions[1:] # Remove 3 vs 3

        # Load models
        model1 = NMM_Model(self.device,n_res_blocks=args_1['n_res'])
        if modelname_1!="untrained":
            model1.LoadCheckpoint("./models/",modelname_1)
        mcts1 = MonteCarloTreeSearch(model=model1, device=self.device, args=args_1, add_dirichlet=False)
        model2 = NMM_Model(self.device,n_res_blocks=args_2['n_res'])
        if modelname_2!="untrained":
            model2.LoadCheckpoint("./models/",modelname_2)
        mcts2 = MonteCarloTreeSearch(model=model2, device=self.device, args=args_2, add_dirichlet=False)
        mctss = [mcts1,mcts2]

        # Generate start states
        starting_states = []
        starting_positions = []
        winners = []
        for (nw, nb) in positions:
            if nw>self.max_pieces or nb>self.max_pieces:
                continue
            for _ in range(self.games_per_position//2):
                if verbosity >= 2:
                    print(f'Starting game with {nw} vs {nb}')
                board = GenerateABoard(nw,nb)
                starting_states.append(BoardstateWithHistory(board,Gamestate.X_to_move))
                starting_positions.append((nw, nb))
                winners.append(None)
        starting_states += [BoardstateWithHistory(GenerateABoard(1,1,N_w_in_hand=8,N_b_in_hand=8),Gamestate.X_to_place) for _ in range(self.games_from_start)]
        winners += [None for _ in range(self.games_from_start)]

        N_games = len(starting_states)

        for starting_player in [0,1]:

            print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
            if starting_player==0:
                print(f'{modelname_1} as white vs. {modelname_2} as black')
            else:
                print(f'{modelname_1} as black vs. {modelname_2} as white')
            print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')

            states = [BoardstateWithHistory(s) for s in starting_states]
            move = 0

            # Play through games
            while any([(state is not None) for state in states]):

                if verbosity >= 1 and move%1==0:
                    if states[-1] is not None:
                        if move%2==0:
                            states[-1].Print()
                        else:
                            fake_state = BoardstateWithHistory(states[-1])
                            fake_state.Invert()
                            fake_state.Print()
                    print(f'Move {move} - ({np.count_nonzero([(state is not None) for state in states])}/{N_games}) games ongoing')
                
                # Run a game step
                player_turn = (move+starting_player)%2
                mcts = mctss[player_turn]
                _, _, new_states, rewards = mcts.RunGameStep(states,move,temperature=0.0)
                states = new_states

                move += 1

                for i_game in range(N_games):
                    # If the game is over, save the outcome
                    if rewards[i_game] is not None:
                        if verbosity >= 2:
                            print(f'Game {i_game} over in {move} moves')
                        states[i_game] = None
                        reward = rewards[i_game]
                        reward_simple = 1 if reward==1 else -1 if reward==-1 else 0
                        outcome = -1 * reward_simple * ((-1)**player_turn)
                        winners[i_game] = outcome
                        if i_game<len(starting_positions):
                            position = starting_positions[i_game]
                            if position not in results[starting_player].keys():
                                results[starting_player][position] = [0,0,0]
                            lookup = {1:0, -1:2, 0:1}
                            results[starting_player][position][lookup[outcome]] += 1
                        else:
                            results_from_start[starting_player][lookup[outcome]] += 1
                        model1_outcome[starting_player][outcome] += 1

        # Print results
        count_p1_wins = model1_outcome[0][1] + model1_outcome[1][1]
        count_p2_wins = model1_outcome[0][-1] + model1_outcome[1][-1]
        count_ties = model1_outcome[0][0] + model1_outcome[1][0]
        winner = modelname_1 if count_p1_wins>count_p2_wins else modelname_2

        print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print(f'Arena fight results!')
        print("")
        print("As white:")
        print("   From start:")
        print(results_from_start[0])
        print("   From position:")
        print(results[0])
        print("")
        print("As black:")
        print("   From start:")
        print(results_from_start[1])
        print("   From position:")
        print(results[1])
        print("")
        print(f'{modelname_1} wins: {count_p1_wins}  ({model1_outcome[0][1]} as X, {model1_outcome[1][1]} as O)')
        print(f'{modelname_2} wins: {count_p2_wins}  ({model1_outcome[1][-1]} as X, {model1_outcome[0][-1]} as O)')
        print(f'tie game: {count_ties}')
        print(f'{winner} is the victor!')
        print(f'Saving results to ./output/arena_log/arena_{modelname_1}_vs_{modelname_2}.png')
        print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')

        # Graph results
        plot_arena_heatmap_with_summary(results[0],results[1],results_from_start,positions=positions,
                                        m1name=modelname_1, m2name=modelname_2,
                                        save_path=f'./output/arena_log/arena_{modelname_1}_vs_{modelname_2}.png', winner=winner)


        # Update champion
        if (modelname_2=='champion' and count_p1_wins > count_p2_wins):
            print(f'{modelname_1} is the new champion!')
            filepath1 = os.path.join("./models/", modelname_1)
            filepath2 = os.path.join("./models/", modelname_2)
            copyfile(filepath1+".pth",filepath2+".pth")
            copyfile(filepath1+".json",filepath2+".json")

        # Return model winner
        if count_p1_wins>count_p2_wins:
            return modelname_1, args_1
        else:
            return modelname_2, args_2



def plot_arena_heatmap_with_summary(results_white, results_black, results_from_start, positions, m1name = "First model", m2name = "Second model", save_path="./output/arena_log/arena_results.png", annotate=True, winner=""):
    """
    Generate and save a heatmap summarizing model-vs-model performance.

    Produces two HxW heatmaps showing the fractional score for the first model
    when playing as:
        • white
        • black

    Also includes:
        • Stacked bar charts for games starting from the initial state.
        • Overall aggregates for all positions.
        • A title indicating the winner.

    Parameters
    ----------
    results_white : dict[(int,int)] -> [wins, draws, losses]
        Outcomes when model1 played as white from midgame positions.
    results_black : dict[(int,int)] -> [wins, draws, losses]
        Outcomes when model1 played as black from midgame positions.
    results_from_start : list[[w,d,l], [w,d,l]]
        Per-color tallies from starting-from-empty games.
    positions : list[(int,int)]
        All stone-count pairs considered.
    m1name, m2name : str
        Names of the two competing models.
    save_path : str
        Path to save the resulting PNG file.
    annotate : bool
        Whether to annotate fractional scores in the heatmap cells.
    winner : str
        Name of the winner (used in figure title).
    """
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    H = x_max - x_min + 1  # rows (first model stones)
    W = y_max - y_min + 1  # cols (second model stones)
    grids = [np.full((H, W), np.nan, dtype=float), np.full((H, W), np.nan, dtype=float)]

    total_results = {}
    total_outcomes = [[0,0,0],[0,0,0]]
    for position in results_white.keys():
        total_results[position] = results_white[position] + results_black[position]
        total_outcomes[0][0] += results_white[position][0]
        total_outcomes[0][1] += results_white[position][1]
        total_outcomes[0][2] += results_white[position][2]
        total_outcomes[1][0] += results_black[position][0]
        total_outcomes[1][1] += results_black[position][1]
        total_outcomes[1][2] += results_black[position][2]

    total_outcomes[0][0] += results_from_start[0][0]
    total_outcomes[0][1] += results_from_start[0][1]
    total_outcomes[0][2] += results_from_start[0][2]
    total_outcomes[1][0] += results_from_start[1][0]
    total_outcomes[1][1] += results_from_start[1][1]
    total_outcomes[1][2] += results_from_start[1][2]


    for (x, y) in positions:
        if (x, y) not in results_white:
            continue
        # Fill heatmap cells
        grids[0][x - x_min, y - y_min] = score_fraction(results_white[(x, y)])
        grids[1][x - x_min, y - y_min] = score_fraction(results_black[(x, y)])

    # Build figure with heatmap + summary bar
    fig = plt.figure(figsize=(1.8*(0.7 * W + 2), 0.7 * H + 5))
    gs = fig.add_gridspec(nrows=3, ncols=2, height_ratios=[H, max(1, H//12), max(1, H//12)])



    # Heatmap
    ax11 = fig.add_subplot(gs[0, 0])
    ax12 = fig.add_subplot(gs[0, 1],sharey=ax11)
    ax1s = [ax11, ax12]

    for iax in (0,1):
        ax = ax1s[iax]
        grid = grids[iax]

        # Mask NaNs so empty cells show through
        data = np.ma.masked_invalid(grid)
        im = ax.imshow(data, origin="lower", aspect="equal", vmin=0.0, vmax=1.0)

        ax.set_xticks(np.arange(W))
        ax.set_yticks(np.arange(H))
        ax.set_xticklabels([str(y) for y in range(y_min, y_max + 1)])
        ax.set_yticklabels([str(x) for x in range(x_min, x_max + 1)])
        ax.set_xlabel(f'# of black stones')
        ax.set_ylabel(f'# of white stones')
        ax.set_title(f'{m1name} as {["white","black"][iax]}')

        #cbar = fig.colorbar(im, ax=ax)
        #cbar.set_label(f'Score rate for {m1name}')

        if annotate:
            for i in range(H):
                for j in range(W):
                    v = grid[i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center")

    # Results from start bar bar
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1])
    axb.set_title(f'From start of game, {m1name} as white')
    axb.set_axis_off()
    axc.set_title(f'From start of game, {m1name} as black')
    axc.set_axis_off()
    axs = [axb, axc]

    for iax in (0,1):

        theax = axs[iax]

        # Horizontal stacked bar: wins | draws | losses
        total_games = 0
        theax.barh([0], [results_from_start[iax][0]], left=total_games, label=f'{m1name} wins')
        total_games += results_from_start[iax][0]
        theax.barh([0], [results_from_start[iax][1]], left=total_games, label="Draws")
        total_games += results_from_start[iax][1]
        theax.barh([0], [results_from_start[iax][2]], left=total_games, label=f'{m2name} wins')
        total_games += results_from_start[iax][2]

        theax.set_xlim(0, total_games)
        theax.set_yticks([])
        #theax.set_ylabel(f'{m1name}\n as {["white","black"][iax]}')

        # Annotate counts and percentages on each segment (if wide enough)
        segments = [
            (results_from_start[iax][0], "W"),
            (results_from_start[iax][1], "D"),
            (results_from_start[iax][2], "L"),
        ]
        left = 0
        for width, tag in segments:
            if width > 0:
                center = left + width / 2.0
                pct = 100.0 * width / total_games
                theax.text(center, 0, f"{tag} {width} ({pct:.0f}%)",
                            ha="center", va="center", fontsize=9)
                left += width

    # Summary bar
    axd = fig.add_subplot(gs[2, 0])
    axe = fig.add_subplot(gs[2, 1])
    axd.set_title(f'Total, {m1name} as white')
    axd.set_axis_off()
    axe.set_title(f'Total, {m1name} as black')
    axe.set_axis_off()
    axs = [axd, axe]

    for iax in (0,1):

        theax = axs[iax]

        # Horizontal stacked bar: wins | draws | losses
        total_games = 0
        theax.barh([0], [total_outcomes[iax][0]], left=total_games, label=f'{m1name} wins')
        total_games += total_outcomes[iax][0]
        theax.barh([0], [total_outcomes[iax][1]], left=total_games, label="Draws")
        total_games += total_outcomes[iax][1]
        theax.barh([0], [total_outcomes[iax][2]], left=total_games, label=f'{m2name} wins')
        total_games += total_outcomes[iax][2]

        theax.set_xlim(0, total_games)
        theax.set_yticks([])
        #theax.set_ylabel(f'{m1name}\n as {["white","black"][iax]}')

        # Annotate counts and percentages on each segment (if wide enough)
        segments = [
            (total_outcomes[iax][0], "W"),
            (total_outcomes[iax][1], "D"),
            (total_outcomes[iax][2], "L"),
        ]
        left = 0
        for width, tag in segments:
            if width > 0:
                center = left + width / 2.0
                pct = 100.0 * width / total_games
                theax.text(center, 0, f"{tag} {width} ({pct:.0f}%)",
                            ha="center", va="center", fontsize=9)
                left += width

    fig.suptitle(f'{m1name} performance against {m2name} - {winner} wins.')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def LoadArgs(filename) -> dict:
    with open(filename, 'r') as file:
        return json.load(file)



# ---------------------------
# --- Command line hook
# ---------------------------

if __name__=="__main__":
    arena = Arena(max_pieces=9, games_per_position=4, games_from_start=100)
    if len(sys.argv)>=3:
        arena.Fight(sys.argv[1],sys.argv[2])
    elif len(sys.argv)>=2:
        arena.Fight(sys.argv[1],"champion")
    else:
        arena.Fight("latest","champion")