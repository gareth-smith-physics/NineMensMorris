"""
run_training_pipeline.py

This script sets up and executes a sequential training pipeline for the Nine Men's Morris
reinforcement learning agent.

It defines a configuration of hyperparameters, initializes multiple TrainingModule
instances, and runs them in sequence. This setup allows progressive training
from scratch or from existing checkpoints.

The training pipeline:
1. Defines a set of hyperparameters controlling MCTS, neural network training, and buffer management.
2. Initializes a series of TrainingModule instances with the specified checkpoints.
3. Runs each module sequentially, sharing the accumulated training examples.
"""


from training.training_module import TrainingModule

args = {
    'batch_size': 64,                   # The number of examples to train on at a time.
    'discount': 0.995,                  # The value multiplier for the previous move.
    'numIters': 40,                     # Default total number of training iterations.
    'num_simulations': 50,              # Total number of MCTS simulations to run when deciding on a move to play.
    'numEps': 128,                      # Number of simultaneous full games to run during each iteration.
    'epochs': 5,                        # Number of epochs of training per iteration.
    'temp_threshold': 10,               # Number of moves into game after which greedy move choice is used.
    'MCTS_batch_size': 128,             # Number of simulations before expanding all scheduled nodes.
    'time_per_move': 0,                 # Time in seconds per move, or 0 for unlimited. Competes with num_simulations.
    'train_buffer_size': 4096,          # Number of training examples of each type to save.
    'train_examples_per_epoch': 3072,   # Number of examples to sample in an epoch (across all types).
    'MCTS_buffer_timeout': 3,           # Time in ms before expanding nodes. Competes with MCTS_batch_size.
    'sleep_between_iters': 30,          # Time in seconds to sleep between each iteration.
    'max_example_usage': 5,             # Maximum number of times an example is used before being removed from the buffer.
    'n_res': 20                         # Number of res blocks in the NN
}

modules:list[TrainingModule] = []

run_name = 'from_scratch_with_tie_rewards_and_20_res'

modules.append(TrainingModule(args, start_checkpoint=None, output_checkout=f'{run_name}_0', num_iters=15))
for i in range(5):
    modules.append(TrainingModule(args, start_checkpoint=f'{run_name}_{i}', output_checkout=f'{run_name}_{1+i}', num_iters=15))


# Run the modules, with each module inheriting the example buffer from the last.
example_buffer = None
for module in modules:
    module.LoadModel()
    module.RunModule(example_buffer=example_buffer)
    example_buffer = module.example_buffer