"""
File: training/training_module.py
Gareth Smith, 2025

Provides the `TrainingModule` class, a high-level orchestration wrapper for
self-play reinforcement learning in Nine Men's Morris. The module handles
loading a model checkpoint, configuring training parameters, running self-play
episodes through the `Trainer` class, and then evaluating the updated model in
an arena fight against the current champion.

This file also provides `GetStratificaiton`, a helper function that computes
sampling weights for selecting starting positions during training. This allows
training to emphasize mid- and late-game board states while still maintaining
coverage of full-length games from the start position.

Typical usage:
    module = TrainingModule(args, start_checkpoint="latest", ...)
    module.LoadModel()
    module.RunModule()

Dependencies:
    - PyTorch for device management
    - Game and boardstate classes for simulation
    - NMM_Model for neural network policy/value inference
    - Trainer for self-play and parameter updates
    - Arena for post-training evaluation
"""


import torch

from boardgame.board import *
from boardgame.boardstate import *
from training.trainer import Trainer
from engine.model import NMM_Model
from training.arena_fight_simul import Arena


class TrainingModule:
    """
    Orchestrates the reinforcement-learning training cycle for Nine Men's Morris.

    This class coordinates:
      • Loading an initial neural-network checkpoint
      • Running multiple self-play iterations via `Trainer`
      • Storing or passing through an example buffer
      • Performing an arena fight evaluation against the reigning champion

    Parameters
    ----------
    args : dict
        Configuration dictionary passed to `Trainer` and MCTS. Must include
        neural-network parameters such as 'n_res', 'numIters', 'numEps', etc.
    device : torch.device, optional
        Compute device (default: Metal backend on macOS).
    start_checkpoint : str
        Model name to load as the starting point for training.
    output_checkout : str
        Filename prefix used when saving the updated model.
    num_eps : int, optional
        If provided, overrides args['numEps'].
    num_iters : int, optional
        If provided, overrides args['numIters'].
    positions : list of tuple[int,int]
        Starting (white pieces, black pieces) counts to include during training.
        Used to diversify training away from only fresh game starts.

    Attributes
    ----------
    model : NMM_Model or None
        The neural network that will be trained.
    example_buffer : list or None
        Example replay buffer shared with `Trainer`.
    """

    def __init__(self, args:dict, device=torch.device('mps'), start_checkpoint="latest", output_checkout="latest",
                 num_eps:int=None, num_iters:int=None, positions=[(10,10)]):
        self.args = args
        self.device = device
        self.start_checkpoint = start_checkpoint
        self.output_checkpoint = output_checkout
        self.model = None
        self.arena = Arena(9, games_per_position=2, games_from_start=200)
        self.num_eps = num_eps
        self.num_iters = num_iters
        self.positions = positions
        self.example_buffer = None


    def LoadModel(self):
        """
        Instantiate the neural network and optionally load a starting checkpoint.
        """
        self.model = NMM_Model(self.device,n_res_blocks=self.args['n_res'])
        print(f'Initializing model with {self.args['n_res']} res blocks')
        if self.start_checkpoint is not None:
            self.model.LoadCheckpoint("./models/",self.start_checkpoint)
            print(f'Loading model from {self.start_checkpoint}.pth')

    def RunModule(self, example_buffer=None):
        """
        Execute the full training cycle: self-play, learning, and evaluation.

        example_buffer : list, optional
            - Existing replay buffer to continue training from. If None, a new
            buffer is created.
        """

        # Check model
        if self.model is None:
            raise Exception("TrainingModule: Model not loaded.")
        print(f'Running training module. Loading {self.start_checkpoint}.pth and saving to {self.output_checkpoint}.pth.')

        # Set up args
        args = self.args.copy()
        if self.num_iters is not None:
            args['numIters'] = self.num_iters
        if self.num_eps is not None:
            args['numEps'] = self.num_eps
        print(f'Running {args['numIters']} iterations of {args['numEps']} games each.')

        # Compute stratification for starting positions
        max_pieces = max([pos[0] for pos in self.positions] + [pos[1] for pos in self.positions])
        strat = GetStratificaiton(max_pieces)

        # Run self-play training
        trainer = Trainer(self.model, self.device, args=args, filename=self.output_checkpoint, example_buffer=example_buffer, verbose=1)
        trainer.Learn(self.positions, strat)
        self.example_buffer = trainer.example_buffer

        # Evaluate via arena fight against champion
        self.arena.Fight(self.output_checkpoint,'champion')
    


def GetStratificaiton(max_pieces=10) -> dict:
    """
    Compute sampling weights for selecting starting positions during training.

    This function allows the training system to draw board states from a mix of
    early-, mid-, and late-game scenarios. This often accelerates convergence
    since the model is not required to bootstrap purely from full games.

    Parameters
    ----------
    max_pieces : int
        Maximum number of white or black pieces used in the position list.

    Returns
    -------
    dict
        Mapping of (white_pieces, black_pieces) -> fractional weight.
    """
    strat = {(10,10): 0.3} if max_pieces==10 else {}
    weight = 0.7 / 48 if max_pieces==10 else 1.0 / ((max_pieces-2)*(max_pieces-2)-1) 
    for w in range(3,min(max_pieces+1,10)):
        for b in range(3,min(max_pieces+1,10)):
            if w!=3 or b!=3:
                strat[(w,b)] = weight
    return strat