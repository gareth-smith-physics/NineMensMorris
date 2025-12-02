# Nine Men's Morris Reinforcement Learning Project

This project implements a reinforcement learning agent for **Nine Men's Morris** using **Monte Carlo Tree Search (MCTS)** and a **Neural Network** policy/value model, based on the **AlphaZero** framework. The goal is to train an agent capable of playing optimally from any game position, using self-play to iteratively improve its strategy. Included is a lightweight Nine Men's Morris application for playing against the model.

---

## Table of Contents

- [Project Overview](#project-overview)  
- [Architecture](#architecture)  
- [Getting Started](#getting-started)  
- [Project Structure](#project-structure)  
- [Training Pipeline](#training-pipeline)  
- [Evaluation](#evaluation)  
- [Hyperparameters](#hyperparameters)  

---

## Project Overview

This project trains a neural-network-powered agent to play Nine Men's Morris using self-play reinforcement learning.  

Key components:
- **Board representation and game logic**: Fully implemented board, pieces, and legal moves.
- **Monte Carlo Tree Search (MCTS)**: Simulates games to provide strong policy targets.
- **Neural Network Model**: Predicts both policy (move probabilities) and value (game outcome).
- **Self-play and Training Pipeline**: Generates training examples via MCTS and trains the model iteratively.
- **Arena Evaluation**: Compares different models by having them play against each other from a variety of board positions.
- **Endgame Solver**: Uses a precomputed table of all positions where both playeres have only 3 stones remaining.


---

## Getting Started

### Requirements

- Python 3.10+  
- PyTorch (MPS backend supported for Apple Silicon)  
- NumPy  
- Matplotlib  

Install dependencies:
```bash
pip install torch numpy matplotlib
````

### Playing vs The Model

To play against the model, use the builtin Nine Men's Morris app:

```bash
python main.py
```


### Running Training

To start training from scratch:

```bash
python run_training_pipeline.py
```

This script will initialize a series of `TrainingModule`s and run them sequentially, progressively improving the model through self-play.

---

## Architecture

1. **Game Logic** (`boardgame`)
   - `board.py`: Stores a board position (stone placements).
   - `boardstate.py`: Tracks the current board and game state.
   - `boardstate_with_history.py`: Stores full game move history.
   - `game.py`: Game loop used to play against the model.
   - `player.py`: Base AI-player class.
   - `player_NN_MCTS.py`: AI-player class using the NN-MCTS implementation.

2. **Model Implementation** (`engine`)
   - `model.py`: Implements the NN model with residual blocks to predict policy and value.
   - `mcts.py`: Implements batched Monte Carlo Tree Search with separate policy heads for placement, movement, and removal.

3. **Training** (``training``)
   - `training_example_generator.py`: Generates self-play examples using MCTS.
   - `trainer.py`: Handles model training, batching, and loss computation.
   - `training_module.py`: Organizes the training process, handles checkpointing and arena evaluation.
   - `arena_fight_simul.py`: Model-vs-model evaluation across different positions and starting conditions.
   - `run_training_pipeline.py`: Script to train the model from scratch.

4. **Endgame Solver** (`tablebase`)
   - `endgame_lookup.py`: Data strucutre to store an endgame lookup table.
   - `endgame_solver.py`: Computes the table of outcomes and best moves in endgame positions using a combination of minmax and retrograde analysis.

5. **Player Vs AI Application** (`app`)
   - `display.py`: An interactive nine men's morris display using pygame.
   - `menu.py`: An interactive menu using pygame, for game type and difficulty selection.
   - `animations/pieces.py`: Animated pieces at the start of the game.
   - `animations/transition.py`: Animation of the transition from menu to game.

6. **Miscellaneous** (`misc`)
   - `board_utils.py`: Random game generation utilities.
   - `helpers.py`: Various helper functions.
   - `magic_finder.py`: Magic number finder for gamestate encoding.
   - `neighbour_finder.py`: Compute or load a table of neighbouring piece positions.
   - `rotation_logic.py`: Logic for computing equivalent rotated boards.
   - `rotation_lookup.py`: Precomputed lookup table of board rotations.
   - `timer.py`: Timing utility for performance benchmarking.

   

---

## Project Structure

```
.
├── boardgame/
│   ├── board.py
│   ├── boardstate.py
│   ├── boardstate_with_history.py
│   ├── game.py
│   ├── player.py
│   └── player_NN_MCTS.py
├── engine/
│   ├── model.py
│   └── mcts.py
├── training/
│   ├── trainer.py
│   ├── training_example_generator.py
│   ├── training_module.py
│   ├── arena_fight_simul.py
│   └── run_training_pipeline.py
├── tablebase/
│   ├── endgame_lookup.py
│   └── endgame_solver.py
├── app/
│   ├── display.py
│   ├── menu.py
│   └── animations/
│   │   ├── trainer.py
│   │   └── run_training_pipeline.py
├── misc/
│   ├── helpers.py
│   ├── magic_finder.py
│   ├── neighbour_finder.py
│   ├── rotation_logic.py
│   ├── rotation_lookup.py
│   ├── timer.py
│   └── board_utils.py
├── main.py
├── README.md
└── output/
    ├── arena_log/
    └── training_log/
```

---

## Training Pipeline

1. **Initialize a model** with specified NN architecture.
2. **Generate self-play games** with MCTS to collect training examples.
3. **Update the model** using policy and value losses.
4. **Store examples** in an `ExampleBuffer` to balance position coverage and game outcomes.
5. **Evaluate** the model using arena fights against previous champions.
6. **Save checkpoints and logs** at each iteration.

Modules can inherit the example buffer from previous modules for progressive training.

---

## Evaluation

The `Arena` allows:

* Model vs Model comparison.
* Games from start positions and arbitrary board states.
* Tracking wins, losses, and ties.
* Heatmap visualization of performance across different positions.

Example:

```python
arena = Arena(max_pieces=9, games_per_position=4, games_from_start=100)
arena.Fight("champion", "untrained")
```

Example output:

![Arena output visualization](output/arena_log/arena_champion.pth_vs_untrained_save.png)

---

## Hyperparameters

Key hyperparameters are configurable in `run_training_pipeline.py`:

| Parameter                  | Description                             |
| -------------------------- | --------------------------------------- |
| `num_simulations`          | MCTS simulations per move               |
| `numEps`                   | Number of self-play games per iteration |
| `batch_size`               | Training batch size                     |
| `epochs`                   | Epochs per iteration                    |
| `train_buffer_size`        | Max training examples per type          |
| `train_examples_per_epoch` | Examples sampled per epoch              |
| `temp_threshold`           | Moves before greedy policy is applied   |
| `n_res`                    | Number of residual blocks in NN         |

---
