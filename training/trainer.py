"""
File: training/trainer.py
Gareth Smith, 2025

This module implements the core training pipeline for the Nine Men's Morris
reinforcement learning agent. It contains two main classes:

1. ExampleBuffer:
   - Manages storage and sampling of training examples generated from
     self-play games.
   - Supports stratified sampling across different board positions and game outcomes.
   - Handles moving new examples into the main buffer and removing overused examples.

2. Trainer:
   - Conducts the iterative learning process for the NMM_Model neural network.
   - Generates self-play episodes, samples training data, computes losses, and
     updates model weights using Adam optimizer.
   - Maintains separate losses for value, placement policy, and movement policy.
   - Saves checkpoints, training arguments, and loss plots to disk.

The training loop is configurable via arguments passed to the Trainer, including
number of iterations, epochs per iteration, batch size, number of examples per epoch,
and buffer sizes. Example generation and stratification allow balanced training
across positions and outcomes.
"""

import os
import numpy as np
from random import shuffle

import torch
import torch.nn.functional as F
import torch.optim as optim

from boardgame.board import *
from boardgame.boardstate import *
from boardgame.boardstate_with_history import BoardstateWithHistory
from time import time, sleep
from engine.model import NMM_Model
from random import choice, random
import matplotlib.pyplot as plt
from random import sample
from collections import defaultdict, deque
from training.training_example_generator import TrainingExampleGenerator
import json


# ----------------------------
# ExampleBuffer class
# ----------------------------

class ExampleBuffer:
    """
    A buffer to store and manage training examples for reinforcement learning.

    Attributes:
        cap (int): Maximum number of examples per bucket.
        buffer (dict[tuple, deque]): Main buffer storing examples by (position, outcome).
        new_examples (dict[tuple, deque]): Recently generated examples not yet added to main buffer.

    Methods:
        AddExamples(examples, stratification): Adds new examples according to stratification.
        SampleExamples(N_examples, stratification, buffer_fraction, WDL_fractions): Samples training examples.
        MoveExamplesToBuffer(): Moves new examples to main buffer.
        RemoveOverusedExamples(max_count): Removes examples used too many times.
        Print(): Prints summary of buffer contents.
    """

    def __init__(self, cap_per_bucket=4000):
        self.cap = cap_per_bucket
        self.buffer: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=cap_per_bucket))
        self.new_examples: dict[tuple, deque] = defaultdict(deque)



    def AddExamples(self, examples: list, stratification:dict):
        """
        Add new training examples to the buffer according to position stratification.

        Args:
            examples (list): List of tuples (Boardstate, action, reward) from self-play.
            stratification (dict): Mapping from board positions to sampling weights.
        """
        for (state, action, reward) in examples:
            reward_simple = 1 if reward==1 else -1 if reward==-1 else 0
            for position in stratification.keys():
                if position[0]==10 or position[1]==10:
                    if state.state==Gamestate.X_to_place or state.state==Gamestate.O_to_place:
                        self.new_examples[(position,reward_simple)].append((state, action, reward))
                        break
                else:
                    if state.board.GetWhiteOnBoard()==position[0] and state.board.GetBlackOnBoard()==position[1]:
                        self.new_examples[(position,reward_simple)].append((state, action, reward))
                        break



    def SampleExamples(self, N_examples, stratification:dict, buffer_fraction=0.5, WDL_fractions={1:1/4., 0:1/2., -1:1/4.}):
        """
        Sample a batch of training examples from both the buffer and recent examples.

        Args:
            N_examples (int): Total number of examples to sample.
            stratification (dict): Board position stratification.
            buffer_fraction (float): Fraction of examples drawn from the main buffer.
            WDL_fractions (dict): Fractions of Win/Draw/Loss examples to sample.

        Returns:
            list: Sampled examples for training.
        """
        examples_list = []
        if all([len(buf)==0 for buf in self.buffer.values()]):
            buffer_fraction = 0.0
        for position, frac in stratification.items():
            for reward in [1,0,-1]:
                # Take some from the buffer
                buffer = self.buffer[(position,reward)]
                target_N_from_buffer = N_examples * frac * buffer_fraction * WDL_fractions[reward]
                N_take_from_buffer = 0
                if target_N_from_buffer>0:
                    N_take_from_buffer = int(min(len(buffer), target_N_from_buffer))
                    examples_count = sample(buffer, N_take_from_buffer)
                    # Increment the count for all chosen examples
                    for ec in examples_count:
                        ec[1] += 1
                    examples = [ec[0] for ec in examples_count]
                    examples_list.extend(examples)

                # Take some from the most recent games
                new_examples = self.new_examples[(position,reward)]
                target_N_from_new_events = N_examples * frac * (1.0-buffer_fraction) * WDL_fractions[reward]
                N_take_from_new_events = int(min(len(self.new_examples[(position,reward)]), target_N_from_new_events))
                if N_take_from_new_events>0 or N_take_from_buffer>0:
                    print(f'{position}; {reward}; Sampling {target_N_from_new_events:.2f} -> ({N_take_from_new_events} / {len(new_examples)}) new game states and {target_N_from_buffer:.2f} -> ({N_take_from_buffer} / {len(buffer)}) from buffer')
                examples_list.extend(sample(new_examples, N_take_from_new_events))
        return examples_list



    def MoveExamplesToBuffer(self):
        """
        Move all newly generated examples into the main buffer and clear new examples.
        """
        for key, examples in self.new_examples.items():
            for example in examples:
                self.buffer[key].append([example,0])
            self.new_examples[key].clear()



    def RemoveOverusedExamples(self, max_count=10):
        """
        Remove examples from the buffer that have been used too many times.

        Args:
            max_count (int): Maximum allowed usage count before removal.
        """
        for key, examples in self.buffer.items():
            self.buffer[key] = deque((ex for ex in examples if ex[1]<max_count), maxlen=self.cap)



    def Print(self):
        """
        Print a summary of the buffer contents including counts of new and buffered examples.
        """
        print("Example buffer:")
        for (position, reward) in self.buffer.keys():
            N_new = len(self.new_examples[(position, reward)])
            N_buffer = len(self.buffer[(position, reward)])
            print(f'Position {position}, outcome {reward} - {N_buffer} in buffer, {N_new} new')




# ----------------------------
# Trainer class
# ----------------------------

class Trainer:
    """
    Trainer for the NMM_Model neural network using self-play examples.
    """

    def __init__(self, model, device, args, filename, example_buffer:ExampleBuffer=None, verbose=0):
        self.verbose = verbose
        self.model:NMM_Model = model
        self.device = device
        self.args = args
        self.savefile = filename
        self.example_generator = TrainingExampleGenerator(self.model,self.device,self.args,self.verbose)
        self.example_buffer = example_buffer if example_buffer is not None else ExampleBuffer(cap_per_bucket=self.args['train_buffer_size'])


    # --- Learning and training methods

    def Learn(self, initial_positions:list[tuple[int,int]], stratification:dict):
        """
        Execute the main training loop across iterations and epochs. Calls training method Train().

        Args:
            initial_positions (list[tuple[int,int]]): Starting positions for self-play games.
            stratification (dict): Sampling weights for positions and outcomes.

        Returns:
            tuple: Lists of mean losses per iteration: (value_losses, placement_losses, movement_losses)
        """
        t0_iter = time()
        ppi_losses = []
        mpi_losses = []
        v_losses = []

        for i in range(1, self.args['numIters'] + 1):

            print(f'\n\nIteration {i}/{self.args['numIters']} - {(time()-t0_iter)/i:.1f} s per iteration')
            print(f'Running {self.args['numEps']} simultaneous self-play games...')

            # Generate training examples
            new_examples = self.example_generator.ExecuteEpisodes(initial_positions,printgame=0)
            print(f'Generated {len(new_examples)} new examples')

            # Sort examples
            self.example_buffer.AddExamples(new_examples, stratification)
            self.example_buffer.Print()
            
            for epoch in range(self.args['epochs']):
                print(f'Epoch {epoch+1} / {self.args['epochs']}')

                # Sample training examples
                train_examples = self.example_buffer.SampleExamples(N_examples=self.args['train_examples_per_epoch'],
                                                                    stratification=stratification)
                shuffle(train_examples)
                print(f'Training on {len(train_examples)} states.')

                # Run the training
                vl, pl, ml = self.Train(train_examples)
                ppi_losses.append(pl)
                mpi_losses.append(ml)
                v_losses.append(vl)

            # Remove overused examples from the buffer, shift the new examples to the buffer
            self.example_buffer.RemoveOverusedExamples(self.args['max_example_usage'])
            self.example_buffer.MoveExamplesToBuffer()

            # Save the results
            self.PlotLosses(folder="./output/training_log/",filename=self.savefile+".png",vl=v_losses,pl=ppi_losses,ml=mpi_losses)
            self.SaveCheckpoint(folder="./models/", filename=self.savefile)
            self.SaveArgs(folder="./models/", filename=self.savefile)
            self.SaveCheckpoint(folder="./models/", filename="latest")
            self.SaveArgs(folder="./models/", filename="latest")
            print(f'Saved to {self.savefile} and latest.pth')

            # Give the laptop some rest
            print(f'Sleeping for {self.args['sleep_between_iters']} seconds')
            sleep(self.args['sleep_between_iters'])

        return v_losses, ppi_losses, mpi_losses



    def Train(self, examples):
        """
        Perform one training step on a batch of examples.

        Args:
            examples (list): Sampled examples of (Boardstate, policy, value).

        Returns:
            tuple: Mean losses for value, placement policy, and movement policy.
        """
        optimizer = optim.Adam(self.model.parameters(), lr=5e-4)
        print(f'Training on {len(examples)} example boards.')

        self.model.train()

        batch_idx = 0

        ppi_losses = []
        mpi_losses = []
        v_losses = []

        batch_size = min(self.args['batch_size'],len(examples))

        while batch_idx < int(len(examples) / batch_size):
            sample_ids = np.random.randint(len(examples), size=self.args['batch_size'])
            boards, pis, vs = list(zip(*[examples[i] for i in sample_ids]))
            reps = torch.tensor(np.array([board.Representation() for board in boards]), dtype=torch.float32, device=self.device)
            target_policies = torch.tensor(np.array(pis), dtype=torch.float32, device=self.device)
            target_values = torch.tensor(np.array(vs), dtype=torch.float32, device=self.device)

            # categorize training samples
            is_placement = torch.tensor(np.array([board.ToPlace() for board in boards]), dtype=torch.bool, device=self.device)
            is_movement = torch.tensor(np.array([board.ToMove() for board in boards]), dtype=torch.bool, device=self.device)

            masks_list = [state.GetAllMasks() for state in boards]
            masks  = torch.tensor(np.array(masks_list), dtype=bool, device=self.device)

            # Train placements and movements separately.
            value, policy = self.model.forward_with_masks(reps,masks,to_cpu=False)

            # select rows per type
            place_policy = policy[is_placement]
            move_policy  = policy[is_movement]
            place_policy_target  = target_policies[is_placement]
            move_policy_target   = target_policies[is_movement]

            # policy losses (skip if no rows)
            loss_pi_place = self.LossPolicy(place_policy_target, place_policy) if place_policy_target.numel() else 0.0
            loss_pi_move  = self.LossPolicy(move_policy_target,  move_policy)  if move_policy_target.numel()  else 0.0

            # value loss ONCE for the whole batch
            loss_v = self.LossValue(target_values, value)

            # Total loss for whole batch
            total_loss = loss_v + (loss_pi_place if isinstance(loss_pi_place, torch.Tensor) else 0) \
                                + (loss_pi_move  if isinstance(loss_pi_move,  torch.Tensor) else 0)

            ppi_losses.append(float(loss_pi_place))
            mpi_losses.append(float(loss_pi_move))
            v_losses.append(float(loss_v))

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            batch_idx += 1

        print(f'   Value Loss: {np.mean(v_losses)}')
        print(f'   Place Policy Loss: {np.mean(ppi_losses)}')
        print(f'   Move Policy Loss: {np.mean(mpi_losses)}')
        
        return np.mean(v_losses), np.mean(ppi_losses), np.mean(mpi_losses)



    # --- Loss computation methods

    def LossPolicy(self, targets, outputs):
        """
        Compute cross-entropy loss for policy head.

        Args:
            targets (torch.Tensor): Target policy distributions.
            outputs (torch.Tensor): Predicted policy distributions.

        Returns:
            torch.Tensor: Mean policy loss.
        """
        eps = 1e-8
        loss = -(targets * torch.log(outputs + eps)).sum(dim=1)
        return loss.mean()


    def LossValue(self, targets, outputs):
        """
        Compute mean squared error loss for value head.

        Args:
            targets (torch.Tensor): Target game values.
            outputs (torch.Tensor): Predicted values.

        Returns:
            torch.Tensor: MSE loss.
        """
        return F.mse_loss(outputs.view(-1), targets)



    # --- Model saving utilities

    def SaveCheckpoint(self, folder, filename):
        """
        Save the model state to a checkpoint file.

        Args:
            folder (str): Directory to save the checkpoint.
            filename (str): Base filename ('.pth' will be appended if missing).
        """
        if not os.path.exists(folder):
            os.mkdir(folder)
        filepath = os.path.join(folder, filename)
        if filepath[-4:]!=".pth":
            filepath += ".pth"
        torch.save({
            'state_dict': self.model.state_dict(),
        }, filepath)


    def SaveArgs(self, folder, filename):
        """
        Save training arguments to a JSON file.

        Args:
            folder (str): Directory to save the JSON file.
            filename (str): Base filename ('.json' appended automatically).
        """
        if not os.path.exists(folder):
            os.mkdir(folder)
        filepath = os.path.join(folder, filename)
        filepath += ".json"
        with open(filepath, "w") as f:
            json.dump(self.args, f, indent=4)  # indent for pretty printing


    def PlotLosses(self, folder, filename, vl, pl, ml):
        """
        Plot and save training loss curves for value, placement, and movement heads.

        Args:
            folder (str): Directory to save the plot.
            filename (str): Plot filename.
            vl (list): Value losses per batch.
            pl (list): Placement policy losses per batch.
            ml (list): Movement policy losses per batch.
        """
        if not os.path.exists(folder):
            os.mkdir(folder)
        filepath = os.path.join(folder, filename)
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # Value loss
        axes[0].plot(np.array(vl)/self.args['epochs'], color="tab:blue")
        axes[0].set_ylabel("Value Loss")
        axes[0].set_yscale("log")
        axes[0].grid(True, linestyle='--', alpha=0.6)

        # Placement loss
        axes[1].plot(np.array(pl)/self.args['epochs'], color="tab:orange")
        axes[1].set_ylabel("Placement Loss")
        axes[1].set_yscale("log")
        axes[1].grid(True, linestyle='--', alpha=0.6)

        # Movement loss
        axes[2].plot(np.array(ml)/self.args['epochs'], color="tab:green")
        axes[2].set_ylabel("Movement Loss")
        axes[2].set_yscale("log")
        axes[2].set_xlabel("Training Iteration")
        axes[2].grid(True, linestyle='--', alpha=0.6)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(filepath, dpi=300)
        plt.close()
