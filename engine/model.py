"""
File: engine/model.py
Gareth Smith, 2025

Neural Network Architecture for Nine Men's Morris (NMM)

This module implements the full PyTorch model used for both training and
inference in the Nine Men's Morris project.  The architecture follows a
lightweight AlphaZero-style design adapted to the 24-point board and its
three distinct action types (placement, movement, removal).

Main Components
---------------
1. **ConvBlock**
   Extracts low-level spatial features from a 2-channel 3x8 board encoding.
   Output is flattened into a 1D feature vector.

2. **ResBlock**
   A fully-connected residual block operating on the flattened feature
   representation, including both the ConvBlock output and a one-hot
   representation of the number of pieces left in hand. Multiple blocks
   are stacked to deepen the network while preserving gradient flow.

3. **Policy Heads**
   Three independent heads produce unnormalized logits for:
     - *Placement*  actions: (24)
     - *Movement*   actions: (24 x 24)
     - *Removal*    actions: (24)
   These logits are combined downstream according to legality masks, not
   softmaxed here.

4. **Value Head**
   Predicts the expected game outcome from the current player's perspective
   in the range [-1, 1].

5. **NMM_Model**
   Integrates the feature extractor, residual tower, and heads.  Provides:
     - `forward()` for raw inference
     - `predict()` for eval-mode inference
     - `forward_with_masks()` to apply legal-move masking and optional
       Dirichlet noise (for training or MCTS)
     - checkpoint loading utilities

6. **_dirichlet_mix_over_legal()**
   Adds Dirichlet exploration noise only to legal actions, maintaining a
   normalized distribution.

Input Encoding
--------------
The model expects input tensors shaped (B, 68), where:
  - 48 entries represent a 2x3x8 binary-plane board encoding
  - 10 entries describe the number of stones left to place for *white* (one-hot)
  - 10 entries describe the number of stones left to place for *black* (one-hot)

Usage Notes
-----------
- `forward_with_masks()` requires masks matching the training pipeline
  shaping: (B, 1 + 576 + 576 + 24 + 24 + 24).
- All logic determining which head is active (placement vs. movement) is
  performed externally through the mask tensor.
- Movement and placement logits are combined with removal logits to produce
  a unified 24x24x24 policy tensor before flattening and softmax.
"""


import numpy as np
from boardgame.board import Board
from boardgame.boardstate_with_history import BoardstateWithHistory

import torch
import torch.nn as nn
import torch.nn.functional as F
import os



# =============================================================================
# Model size configuration
# =============================================================================


# Number of convolutional feature planes extracted from board image
N_PLANES = 64      # 64 for prototype, up to 128 for for alphazero

# How many linear residual blocks to stack.
N_RES_BLOCKS = 4   # 4 to start, 40 for full alphazero

# Final feature dimension after flattening conv output (N_PLANES * 24 board squares)
# plus the 20 scalars appended to the conv features.
N_FEATURES = N_PLANES*24 + 20



# =============================================================================
# Model NN blocks
# =============================================================================

class ConvBlock(nn.Module):
    """
    A simple 2-channel CNN over a 3x8 board (24 positions) for Nine Men's Morris.
    Produces N_PLANES feature maps, then flattens to (N_PLANES * 24).
    Channel 0 = X stones, channel 1 = O stones
    """

    def __init__(self):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=N_PLANES, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features=N_PLANES)

    def forward(self, s):
        # Input shape is (B, 48) -> reshape into two 3x8 planes
        s = s.view(-1, 2, 3, 8)
        s = F.relu(self.bn1(self.conv1(s)))

        # Flatten conv output
        s = s.view(-1,N_PLANES*24)
        return s


class ResBlock(nn.Module):
    """
    A two-layer linear residual block:
        out = ReLU( (ReLU(fc1(x))) + x )
    """
    def __init__(self):
        super(ResBlock, self).__init__()
        self.fc1 = nn.Linear(in_features=N_FEATURES, out_features=N_FEATURES)
        self.fc2 = nn.Linear(in_features=N_FEATURES, out_features=N_FEATURES)

    def forward(self, s):
        residual = s
        out = self.fc1(s)
        out = F.relu(out)
        out = self.fc2(out)
        out += residual
        out = F.relu(out)
        return out
    

class ValueHead(nn.Module):
    """
    Outputs a single scalar in [-1,1] representing the expected value of the position.
    """
    def __init__(self):
        super(ValueHead, self).__init__()
        self.fc1 = nn.Linear(in_features=N_FEATURES, out_features=3*24)
        self.fc2 = nn.Linear(in_features=3*24, out_features=32)
        self.fc3 = nn.Linear(in_features=32, out_features=1)
            
    def forward(self,s):
        v = F.relu(self.fc1(s))
        v = F.relu(self.fc2(v))
        v = torch.tanh(self.fc3(v))
        return v


class MovementPolicyHead(nn.Module):
    """
    Produces logits for movement actions: 24x24 possible (from,to) pairs.
    No softmax here—softmax is applied only after masking.
    """
    def __init__(self):
        super(MovementPolicyHead, self).__init__()
        self.fc1 = nn.Linear(in_features=N_FEATURES, out_features=32*24)
        self.fc2 = nn.Linear(32*24, 24*24)
    
    def forward(self,s):
        mp = F.relu(self.fc1(s))
        mp = self.fc2(mp)
        return mp


class PlacementPolicyHead(nn.Module):
    """
    Produces logits for placement actions: 24 possible positions.
    """
    def __init__(self):
        super(PlacementPolicyHead, self).__init__()
        self.fc1 = nn.Linear(in_features=N_FEATURES, out_features=32*24)
        self.fc2 = nn.Linear(32*24, 24)
    
    def forward(self,s):
        pp = F.relu(self.fc1(s))
        pp = self.fc2(pp)
        return pp


class RemovalPolicyHead(nn.Module):
    """
    Produces logits for removal actions (if a mill is formed).
    """
    def __init__(self):
        super(RemovalPolicyHead, self).__init__()
        self.fc1 = nn.Linear(in_features=N_FEATURES, out_features=32*24)
        self.fc2 = nn.Linear(32*24, 24)
    
    def forward(self,s):
        rp = F.relu(self.fc1(s))
        rp = self.fc2(rp)
        return rp



# =============================================================================
# Main Model
# =============================================================================


class NMM_Model(nn.Module):
    """
    Wraps convolution, residual tower, and all three policy/value heads.
    """

    def __init__(self, device, n_res_blocks=N_RES_BLOCKS):
        super(NMM_Model, self).__init__()
        self.device = device

        self.conv = ConvBlock()
        self.resblocks = nn.ModuleList([ResBlock() for _ in range(n_res_blocks)])

        self.val_head = ValueHead()
        self.pphead = PlacementPolicyHead()
        self.mphead = MovementPolicyHead()
        self.rphead = RemovalPolicyHead()

        self.apply(self.init_weights)
        self.to(device)


    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass:
            x = (x1, x2)
            x1 = board planes (48)
            x2 = metadata (20)
        Produces:
            v   : (B, 1)
            pp  : (B, 24)
            mp  : (B, 576)
            rp  : (B, 24)
        """
        (x1, x2) = torch.split(x, [48,20], dim=1)

        s1 = self.conv(x1)
        s = torch.cat((s1,x2),dim=1)

        for block in self.resblocks:
            s = block(s)

        v = self.val_head(s)
        pp = self.pphead(s)
        mp = self.mphead(s)
        rp = self.rphead(s)
        return v, pp, mp, rp
    

    def predict(self, x):
        """Inference without gradients."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)
        

    def forward_with_masks(self, x:torch.Tensor,
                           masks: torch.Tensor,
                           add_dirichlet: bool = False,
                           epsilon: float = 0.25,
                           alpha_total: float = 10.0,
                           to_cpu: bool = False):
        """
        Takes the unmasked heads (pp, mp, rp), merges them into a full policy head,
        applies legality masks, then softmaxes only over legal actions.

        Masks structure:
            total size = 1 + 576 + 576 + 24 + 24 + 24
        """

        # Unpack masks
        (action_is_move,                     # (B)
         legal_moves_which_mill,             # (B, 24, 24)
         legal_moves_which_dont_mill,        # (B, 24, 24) 
         legal_placements_which_mill,        # (B, 24) 
         legal_placements_which_dont_mill,   # (B, 24)
         legal_removes                       # (B, 24)
         ) = (masks.split([1,576,576,24,24,24],dim=1))
        B = x.shape[0]

        # Inference model
        val, pp, mp, rp = self.forward(x)

        # Reshape heads to combine them
        pp = pp.view(B,1,24,1)
        mp = mp.view(B,24,24,1)
        rp = rp.view(B,1,1,24)

        # Place/remove cube (for placement + optional removal)
        pprp = pp + rp                      # (B, 1, 24, 24)
        pprp = pprp.expand(B, 24, 24, 24)   # (B, 24, 24, 24)

        # Move/remove cube
        mprp = mp + rp  # (B, 24, 24, 24)

        
        # Utility mask to restrict first dimension = “placement plane index”
        mask_first_index = torch.tensor([True]+[False]*23,dtype=torch.bool,device=self.device)
        big_neg = -1e9

        # Placement legality masks
        place_remove = legal_placements_which_mill.view(B,24,1) & legal_removes.view(B,1,24)  # (B, 24, 24)
        place_remove = place_remove.view(B,1,24,24) & mask_first_index[None,:,None, None]  # (B, 24, 24, 24)
        place_no_remove = legal_placements_which_dont_mill.view(B,1,24,1) & mask_first_index[None,:,None, None] & mask_first_index[None,None,None, :]
        place_mask = place_remove | place_no_remove  # (B, 24, 24, 24)
        
        # Movement legality masks
        move_remove = legal_moves_which_mill.view(B,24,24,1) & legal_removes.view(B,1,1,24)  # (B, 24, 24, 24)
        move_no_remove = legal_moves_which_dont_mill.view(B,24,24,1) & mask_first_index[None,None,None, :]
        move_mask = move_remove | move_no_remove  # (B, 24, 24, 24
        
        # Choose which mask applies
        policy = torch.where(action_is_move.view(B,1,1,1), mprp, pprp)
        legal_mask = torch.where(action_is_move.view(B,1,1,1), move_mask, place_mask)

        # Mask, flatten, and softmax
        policy = policy.masked_fill(~legal_mask, big_neg)
        policy = policy.view(B, -1)
        policy = F.softmax(policy,dim=1)

        # Optionally move to CPU
        if to_cpu:
            vals_cpu, policy_cpu = val.to("cpu"), policy.to("cpu")

        # Optionally add Dirichlet noise
        if add_dirichlet:
            if not to_cpu:
                raise Exception("Adding dirichlet noise must be done on cpu")
            legal_mask_flat = legal_mask.view(B, -1).to("cpu")
            policy_cpu = _dirichlet_mix_over_legal(policy_cpu, legal_mask_flat, epsilon=epsilon, alpha_total=alpha_total)

        if to_cpu:
            return vals_cpu, policy_cpu
        else:
            return val, policy



    def predict_with_masks(self, x:torch.Tensor,
                           masks: torch.Tensor, 
                           add_dirichlet: bool = False,
                           epsilon: float = 0.25,
                           alpha_total: float = 10.0):
        """CPU-ready inference wrapper for MCTS use."""

        self.eval()
        with torch.no_grad():
            return self.forward_with_masks(x,masks,add_dirichlet,epsilon,alpha_total,to_cpu=True)

    
    # =============================================================================
    # Utility functions
    # =============================================================================


    def init_weights(self,m):
        """Weight initialization"""
        if isinstance(m, nn.Linear):
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def LoadCheckpoint(self, folder, filename):
        """
        Loads a saved model checkpoint (expects dict with key 'state_dict').
        """
        filepath = os.path.join(folder, filename)
        if filepath[-4:]!=".pth":
            filepath += ".pth"
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.load_state_dict(checkpoint['state_dict'])


def _dirichlet_mix_over_legal(probs: torch.Tensor,
                              legal_mask: torch.Tensor,
                              epsilon: float = 0.25,
                              alpha_total: float = 10.0) -> torch.Tensor:
    """
    Applies Dirichlet noise only over legal entries of each prob row.
    This preserves the legal action distribution while injecting exploration.

    probs:       [B, A] softmaxed over all actions (illegal entries can be zero)
    legal_mask:  [B, A] bool
    Returns a new [B, A] tensor summing to 1 over legal actions per row.
    """
    B, A = probs.shape
    out = probs.clone()

    # Work row-by-row since n_legal varies
    for b in range(B):
        idx = legal_mask[b].nonzero(as_tuple=False).squeeze(1)
        n = int(idx.numel())
        if n == 0:
            continue
        # Keep total concentration ~ alpha_total so alpha scales with action count
        alpha = (alpha_total / n)
        with torch.no_grad():
            noise_np = np.random.dirichlet([alpha] * n).astype(np.float32)
            noise = torch.from_numpy(noise_np)
            mixed = (1.0 - epsilon) * out[b, idx] + epsilon * noise
            s = mixed.sum()
            if s > 0:
                mixed = mixed / s
            out[b, idx] = mixed
            out[b, ~legal_mask[b]] = 0.0
    return out
