"""
File: engine/mcts.py
Gareth Smith, 2025

Monte Carlo Tree Search (MCTS) implementation used to train / evaluate the
Nine Men's Morris neural net.  This module contains:

 - Node: tree node storing priors, visit/value stats, immediate outcomes
 - InferenceBatch: accumulates nodes for batched NN inference and expands them
 - MonteCarloTreeSearch: top-level MCTS driver performing selection, expansion,
   simulation (via the network), and backpropagation.

Design notes:
 - Many steps invert boards so that the network always sees "X to move" orientation.
 - Actions are encoded as a single integer: action = i*576 + j*24 + k
    - i: piece move origin
    - j: piece move destination / piece placement
    - k: opponent piece removal
 - Immediate outcomes: dictionary mapping action -> {-1,0,1} describing
   immediate loss (child is +1 for us), immediate win (child is -1 for us), or 0.
 - Representation size (C) and action space size (A) are hard-coded here to match
   the network's IO: C=68, A = 1 + 576 + 576 + 24 + 24 + 24.
"""

import math
import numpy as np
from boardgame.boardstate_with_history import BoardstateWithHistory
from engine.model import NMM_Model
from boardgame.boardstate import *
from misc.rotation_lookup import the_rotation_lookup
from misc.timer import Timer
import torch
from time import perf_counter
from random import choice


# ------------------------------------------------------------
# Timers (used for optional profiling)
# ------------------------------------------------------------

timer = Timer("Run")
batch_timer = Timer("GetBatch")
leaf_timer = Timer("Expand")
losing_timer = Timer("GetLosing")
timer.AddSubtimer(batch_timer)
timer.AddSubtimer(leaf_timer)
timer.AddSubtimer(losing_timer)
node_timer = Timer("Add Node")
timer.AddSubtimer(node_timer)


# ------------------------------------------------------------
# UCB scoring helper
# ------------------------------------------------------------

def UCB_Score(parent, child):
    """
    Upper-confidence bound score used to pick children during selection.
    - prior_score: exploration driven by the prior and parent visit count.
    - value_score: negative of the child's value (value is from opponent perspective).
    """
    prior_score = child.prior * math.sqrt(parent.visit_count) / (child.visit_count + 1)
    if child.visit_count > 0:
        value_score = -child.Value()
    else:
        value_score = 0
    return value_score + prior_score




# ------------------------------------------------------------
# Node class - stores tree statistics and child nodes
# ------------------------------------------------------------


class Node:
    """
    Tree node used by MCTS.

    Fields:
      - visit_count, prior, value_sum/value_count
      - immediate_outcome: dict[action] -> {-1,0,1} (child outcome relative to node)
      - children: dict[action] -> Node
      - parent: parent Node or None
      - action_from_parent: action that led from parent -> this node
      - state: BoardstateWithHistory when node has been realized (may be None until expansion)
    """

    def __init__(self, prior, parent=None, action_from_parent=-1):
        self.visit_count = 0
        self.prior = prior
        self.value_sum = 0
        self.value_count = 0
        self.immediate_outcome = {}   # action -> -1/0/1
        self.children = {}            # action -> Node
        self.parent:Node = parent
        self.action_from_parent = action_from_parent
        self.state:BoardstateWithHistory = None

    def Expanded(self):
        """True if the node has been expanded."""
        return len(self.children) > 0

    def Value(self):
        """Return average value of this node (0 if unvisited)."""
        if self.value_count == 0:
            return 0
        return self.value_sum / self.value_count

    def SelectAction(self, temperature):
        """
        Sample an action from this node according to visit counts and temperature.
        Immediately prefer any action that is recorded as an immediate win.
        Avoid actions that already lead to immediate loss (unless all do).
        """
        # Explicitly exclude moves which lose immediately
        actions = [action for action in self.children.keys() if self.immediate_outcome[action]!=-1]
        visit_counts = np.array([self.children[action].visit_count for action in self.children.keys() if self.immediate_outcome[action]!=-1])
        if len(actions)==0:   # Unless they all lose immediately
            actions = [action for action in self.children.keys()]
            visit_counts = np.array([self.children[action].visit_count for action in self.children.keys()])
        action = None
        for an_action in actions:
            if self.immediate_outcome[an_action]==1:
                # Take an immediate win no matter what. No point including missed wins in training/exploration.
                action = an_action
                return action
        if temperature == 0:
            action = actions[np.argmax(visit_counts)]
        elif temperature == float("inf"):
            action = np.random.choice(actions)
        else:
            # See paper appendix Data Generation
            visit_count_distribution = visit_counts ** (1 / temperature)
            visit_count_distribution = visit_count_distribution / sum(visit_count_distribution)
            action = np.random.choice(actions, p=visit_count_distribution)
        return action

    def SelectChild(self):
        """
        Pick the child with maximal UCB score, skipping immediate losing moves.
        If any child is an immediate win, return it immediately.
        If all children are immediate losses, return a random child.
        """
        best_score = -np.inf
        best_action = -1
        best_child = None
        for action, child in self.children.items():
            if self.immediate_outcome[action] == -1:
                continue               # Immediate loss, skip
            elif self.immediate_outcome[action] == 1:
                return action, child   # Immediate win, take it!
            # Otherwise maximize UCB score
            score = UCB_Score(self, child)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        # No options which dont lose, take a random one
        if best_child is None:
            actions = [a for a in self.children.keys()]
            best_action = choice(actions)
            best_child = self.children[best_action]
        return best_action, best_child
    
    def SetState(self, state):
        """Assign a boardstate to this node."""
        self.state = state

    def Expand(self, action_probs_cpu):
        """
        Create child nodes for each valid action in action_probs_cpu (a CPU numpy array).
        action_probs_cpu is expected to be an array where nonzero entries correspond to valid actions.
        Returns number of children added.
        """
        # This sends data from mls to cpu
        valid_actions = np.nonzero(action_probs_cpu)[0]
        if self.state.state==Gamestate.X_to_move and self.state.board.GetWhiteOnBoard()==3:
            not_losing = np.array([a for a in valid_actions if not self.IsLosing(a)])
            if len(not_losing)>0:   # If any moves are not losing immediately
                valid_actions = not_losing
        for a in valid_actions:
            prob = action_probs_cpu[a]
            self.children[a] = Node(prior=prob,parent=self,action_from_parent=a)
            self.immediate_outcome[a] = 0
        return len(valid_actions)
    
    def BackpropagateVisits(self):
        """Increment visit counts up the tree."""
        self.visit_count += 1
        if self.parent:
            self.parent.BackpropagateVisits()

    def BackpropagateValue(self, value, discount):
        """
        Backpropagate a scalar value. Note that the sign flips at every level
        because each node's value is measured from the side-to-play's perspective.
        Discount is applied when propagating to parents.
        """
        self.value_count += 1
        # This sends data from mls to cpu
        self.value_sum += float(value)
        if self.parent:
            self.parent.BackpropagateValue(-1*discount*value, discount)

    def IsLosing(self, action:int):
        """
        Heuristic check whether performing `action` would be a losing move immediately.
        Uses the endgame lookup table and simple mill checks.

        This method:
          1. Copies the current state
          2. Applies the action under rotation (action encoding consistent with rest of code)
          3. Checks endgame DB and draw
          4. Inverts so we always read results as "X to move"
          5. Decides losingness depending on terminal state or available mill moves

        Note: this is a relatively expensive check; the original implementation times it
        (losing_timer) for profiling.
        """
        losing_timer.Start()
        testboard = Boardstate(self.state)
        losing_timer.Step("Copy board")
        testboard.ActionUnderRotation(action//576,(action//24)%24,action%24)
        losing_timer.Step("Apply action")
        testboard.CheckEndgameDatabase()
        losing_timer.Step("Check database")
        testboard.Invert()
        losing_timer.Step("Invert")
        if testboard.state==Gamestate.X_wins:
            return True
        elif testboard.state==Gamestate.X_to_move:
            move_makes_mill = testboard.AnyWhiteMoveMakesMill()
            losing_timer.Step("Get removal mask")
            return move_makes_mill
        elif testboard.state==Gamestate.O_wins or testboard.state==Gamestate.game_tie:
            return False
        else:
            print("Bad state in IsLosing()")
            return False

    def FoundWin(self, action):
        """
        Mark that taking `action` from this node leads to a child node that is a loss
        for the opponent (i.e. immediate win for this node).
        Propagate to parent that parent's move was a loss.
        """
        # When the child node is a loss
        # Tell this node that it has an immediate win
        self.immediate_outcome[action] = +1
        # Tell the parent node that this action leads to an immediate loss
        if self.parent:
            self.parent.FoundLoss(self.action_from_parent)
        
    def FoundLoss(self, action):
        """
        Mark that taking `action` from this node leads to a child node that is a win
        for the opponent (i.e. immediate loss for this node).
        If all siblings are also immediate losses, propagate an immediate win to parent.
        """
        # When the child node is a win
        # Tell this node that this action leads to an immediate loss
        self.immediate_outcome[action] = -1
        # If all the other actions are also immedaiate losses, then tell the parent that it has an immediate win
        if all([self.immediate_outcome[sister_action]==-1 for sister_action in self.children.keys()]):
            if self.parent:
                self.parent.FoundWin(self.action_from_parent)
        

    def __repr__(self):
        prior = "{0:.2f}".format(self.prior)
        return "{} Prior: {} Count: {} Value: {}".format(self.state.__str__(), prior, self.visit_count, self.Value())
    
    def Print(self):
        print(f'Node')
        if self.state:
            self.state.Print()
        else:
            print(f'No state')
        print(f'Visit count = {self.visit_count}')
        print(f'Prior = {self.prior}')
        print(f'Value = {self.Value()}')
        print(f'Number of children = {len(self.children)}')



# ------------------------------------------------------------
# InferenceBatch: accumulate nodes, copy to device, run NN, expand nodes
# ------------------------------------------------------------


class InferenceBatch:
    """
    Collects nodes, builds batched inputs, runs the model, and expands nodes.

    Arguments:
      - device: torch device to use for tensors
      - model : NMM_Model instance exposing predict_with_masks(reps, masks, add_dirichlet)
      - max_count: max batch size (MCTS_batch_size)
      - discount: value discount factor propagated up
      - add_dirichlet: whether to add Dirichlet noise on root expansions
    """
    def __init__(self, device, model, max_count, discount, add_dirichlet):
        C = 68

        # Action space
        A = 1+576+576+24+24+24
        self.max_count = max_count
        self.model = model
        self.device = device

        # CPU buffers (float32 / bool)
        self.representations_cpu = torch.empty((max_count, C), dtype=torch.float32)
        self.masks_cpu = torch.empty((max_count, A), dtype=torch.bool)

        # Device buffers
        self.representations_mps = torch.empty((max_count, C), device=device, dtype=torch.float32)
        self.masks_mps = torch.empty((max_count, A), device=device, dtype=torch.bool)

        self.node_list: list[Node]= []
        self.count = 0
        self.discount = discount
        self.add_dirichlet = add_dirichlet
        self.flush_time = perf_counter()

    def AddNode(self, node: Node):
        """
        Stage a node for batched inference. When buffer full, automatically FlushAndExpand.
        """
        i = self.count
        node_timer.Start()
        mask_cpu = torch.tensor(np.array(node.state.GetAllMasks()), dtype=bool)
        node_timer.Step("Compute masks")
        self.representations_cpu[i].copy_(torch.tensor(node.state.Representation()).to(self.representations_cpu.dtype))
        self.masks_cpu[i].copy_(mask_cpu)
        node_timer.Step("To cpu")
        self.node_list.append(node)
        self.count += 1
        if self.count==self.max_count:
            nodes_are_root = (self.node_list[0].parent==None)
            self.FlushAndExpand(add_dirichlet=(nodes_are_root and self.add_dirichlet))
        node_timer.Step("flush and expand")

    def Clear(self):
        self.node_list.clear()
        self.count = 0

    def FlushAndExpand(self, add_dirichlet:bool = False):
        """
        Copy CPU buffers to device, run the model, then expand each node
        using the returned action masks/prior distribution and backpropagate values.
        Returns (values_cpu, actions_cpu) for diagnostic use.
        """
        batch_timer.Start()
        B = self.count

        # copy to device buffers
        self.representations_mps[:B].copy_(self.representations_cpu[:B])
        batch_timer.Step("Copy reps to mps")
        self.masks_mps[:B].copy_(self.masks_cpu[:B])
        batch_timer.Step("Copy masks to mps")

        # model returns (values, action_logits_or_masked_priors)
        vals_mps, actions_mps = self.model.predict_with_masks(self.representations_mps,self.masks_mps,add_dirichlet=add_dirichlet)
        batch_timer.Step("Predict")

        vals_cpu, actions_cpu = vals_mps.to("cpu"), actions_mps.to("cpu")
        batch_timer.Step("Copy predictions to cpu")

        # Expand nodes with the returned actions
        for i_node in range(len(self.node_list)):
            node = self.node_list[i_node]
            val = float(vals_cpu[i_node])
            actions = actions_cpu[i_node].numpy()
            n_added = node.Expand(actions)
            if n_added==0:
                raise Exception("Expanded node with zero children")
            # Backpropagate the value returned by the network for this node
            node.BackpropagateValue(val, self.discount)
        batch_timer.Step("Expand and backprop")

        # Clear buffer
        self.Clear()
        self.flush_time = perf_counter()
        return vals_cpu, actions_cpu



# ------------------------------------------------------------
# MonteCarloTreeSearch driver
# ------------------------------------------------------------


class MonteCarloTreeSearch:
    """
    Top-level MCTS orchestrator. Main methods:
      - RunTreeSearch(states, temperature, isX_for_debug): run sims for a batch of states
      - RunGameStep(states, move, temperature, printgame): wrapper that calls RunTreeSearch and
        returns chosen actions and resulting states/rewards
    """

    def __init__(self, model:NMM_Model, device, args, inference_batch=None, add_dirichlet = False, verbose=0):
        self.verbose = verbose
        self.add_dirichlet = add_dirichlet
        self.model:NMM_Model = model
        self.device = device
        self.args = args
        self.inference_batch = InferenceBatch(device,model,args['MCTS_batch_size'],args['discount'],self.add_dirichlet) if inference_batch is None else inference_batch
        self.root_nodes:list[Node] = []
        if verbose>0:
            print(f'MCTS verbose {verbose}')



    def RunTreeSearch(self, states:list[BoardstateWithHistory], temperature=0.0, isX_for_debug = True):
        """
        Run MCTS search for each state in `states` in parallel using batched inference.
        Returns (action_probabilities_list, chosen_actions_list).
        - action_probabilities_list: list of arrays (len A) normalized visit-count distributions
        - chosen_actions_list: selected action indices (int)
        """
        timer.Start()
        t_start = perf_counter()
        timeout = self.args['MCTS_buffer_timeout']
        sims_per_move = [self.args['num_simulations'] for _ in states] # Could change the number of sims for different states
        max_sims_per_move = max(sims_per_move)
        time_per_move = self.args['time_per_move']
        discount = self.args['discount']
        self.root_nodes = []

        # Set up root nodes for all games
        for i_game in range(len(states)):
            state:BoardstateWithHistory = states[i_game]
            root = Node(0)
            state.CheckForDraw()
            state.CheckEndgameDatabase()
            if state.RewardValue() is not None:
                state.Print()
                raise Exception("Trying to run MCTS from end state")

            # Prep root for expansion
            root.SetState(state)
            self.inference_batch.AddNode(root)
            self.root_nodes.append(root)

        timer.Step("Setup")

        # Expand all roots
        self.inference_batch.FlushAndExpand(add_dirichlet=self.add_dirichlet)
        timer.Step("Expand roots")

        # Main simulation loop
        for i_sim in range(max_sims_per_move):

            # Timeout condition
            if time_per_move > 0 and perf_counter() - t_start > time_per_move:
                break

            for i_game in range(len(self.root_nodes)):

                # Done sims for this game
                if i_sim >= sims_per_move[i_game]:
                    continue

                # Found a win in this game
                if any([outcome==1 for outcome in self.root_nodes[i_game].immediate_outcome.values()]):
                    continue

                leaf_timer.Start()

                # Go down the tree to select an unexpanded node (with no state)
                node:Node = self.root_nodes[i_game]
                while node.Expanded():
                    action, next_node = node.SelectChild()
                    if next_node.state and not next_node.Expanded():       # This node was schedule for expansion
                        self.inference_batch.FlushAndExpand()              # Expand it, and all the others
                        if not next_node.Expanded():
                            raise Exception("Node expansion during node selection failed")
                    node = next_node

                leaf_timer.Step("Node selection")

                # Calculate the state for the new node
                state = BoardstateWithHistory(node.parent.state)
                action_type = state.ActionUnderRotation(action//576,(action//24)%24,action%24)
                if action_type==0:
                    state.Print()
                    raise Exception(f'Trying to enact an illegal action {action} -> {action//576}, {(action//24)%24}, {action%24}')
                state.Invert()  # Always make the player to play white

                leaf_timer.Step("Compute new state")

                # Determine the value of the new state
                state.CheckEndgameDatabase()
                state.CheckForDraw()
                reward = state.RewardValue()
                if reward is None:           # If the game has not ended, schedule this node for expansion
                    node.SetState(state)
                    self.inference_batch.AddNode(node)
                    node.BackpropagateVisits()
                else:                        # If the game has ended, backpropagate the value
                    node.BackpropagateVisits()
                    node.BackpropagateValue(reward, discount)
                    if reward==1:            # If this state is a win, then the parent made a losing move
                        node.parent.FoundLoss(action)
                    elif reward==-1:         # If this state is a loss, then the parent made a winning move
                        node.parent.FoundWin(action)
                    


                leaf_timer.Step("Backprop")

            # Periodically flush buffer
            if ((perf_counter()-self.inference_batch.flush_time) > timeout) or i_sim==max_sims_per_move-1:
                self.inference_batch.FlushAndExpand()

        timer.Step("Move selection")

        # Choose a move when all the simulations are done
        action_probabilities = []
        chosen_actions = []
        values = []
        for i_game in range(len(self.root_nodes)):
            root:Node = self.root_nodes[i_game]

            # Calculate action probabilities
            action_probs = [0 for _ in range(24*24*24)]
            for a, v in root.children.items():
                action_probs[a] = v.visit_count
            action_probs = action_probs / np.sum(action_probs)
            action_probabilities.append(action_probs)

            # Select an action
            action = root.SelectAction(temperature=temperature)
            chosen_actions.append(action)

            # Debug prints
            if self.verbose==1:
                value = root.Value()
                print(f'Value (for {"X" if isX_for_debug else "O"}): {value:.3f}')

            # More detailed debug prints
            if self.verbose>=2:
                action_probs = {}
                values = {}
                priors = {}
                root_value = root.Value()
                for a, v in root.children.items():
                    action_probs[a] = v.visit_count
                    values[a] = v.Value()
                    priors[a] = v.prior
                action_probs = {key: value / np.sum(list(action_probs.values())) for key, value in action_probs.items()}
                action_probs = dict(sorted(action_probs.items(), key=lambda item: -1*item[1]))
                print("")
                print(f'Value (for {"X" if isX_for_debug else "O"}): {root_value:.3f}')
                print(f'Actions:')
                _, r = the_rotation_lookup.GetEquivalenceBoard(root.state.board)
                for a in action_probs.keys():
                    i, j, k = a//576, (a//24)%24, a%24
                    ir = ApplyInverseIndexRotation(i,r) if (i>=0 and i<24) else -1
                    jr = ApplyInverseIndexRotation(j,r) if (j>=0 and j<24) else -1
                    kr = ApplyInverseIndexRotation(k,r) if (k>=0 and k<24) else -1
                    print(f'{ir} -> {jr}, remove {kr} --- prior: {priors[a]:.2f}, visits: {action_probs[a]*100:.2f}%, value (for {"O" if isX_for_debug else "X"}): {values[a]:.2f} {"- immediate win!" if root.immediate_outcome[a]==1 else "- immediate loss" if root.immediate_outcome[a]==-1 else ""}')

        # Debug timer print
        if self.verbose >= 3:
            timer.Print()

        return action_probabilities, chosen_actions




    def RunGameStep(self, states:list[BoardstateWithHistory], move, temperature=0.0, printgame=-1):
        """
        For a list of (possibly None) states, run MCTS to produce chosen actions,
        apply them, and return (action_probs_out, chosen_actions_out, new_states, rewards).
        - states: list with None or BoardstateWithHistory entries
        - move: integer move counter (used only for debug printing)
        """
        
        # Generates list of states to pass to MCTS
        N_games = len(states)
        states_for_mcts = []
        state_ids = []
        for i_state in range(N_games):
            state = states[i_state]
            if state is not None:
                state_ids.append(len(states_for_mcts))
                states_for_mcts.append(state)
            else:
                state_ids.append(None)

        # Get actions by running the tree search
        action_probabilties, chosen_actions = self.RunTreeSearch(states_for_mcts,temperature=temperature)
        
        # Set up output containers
        rewards = []
        new_states = []
        action_probabilties_out = []
        chosen_actions_out = []

        for i_game in range(N_games):
        
            state:BoardstateWithHistory = states[i_game]

            # Empty state (i.e. game is over previously)
            if state is None:
                action_probabilties_out.append(None)
                chosen_actions_out.append(None)
                new_states.append(None)
                rewards.append(None)

            # Non-empty state, game ongoing
            else:

                # Copy the state to apply the chosen action
                new_state = BoardstateWithHistory(state)
                action_probs = action_probabilties[state_ids[i_game]]
                action = chosen_actions[state_ids[i_game]]

                # Apply the action
                if not new_state.ActionUnderRotation(action//576,(action//24)%24,action%24):
                    raise Exception(f'Trying to enact an illegal action {action} -> {action//576}, {(action//24)%24}, {action%24}')

                # Check for a game end
                new_state.CheckEndgameDatabase()
                new_state.CheckForDraw()

                # Debug print
                if printgame==i_game and move%2==0:
                    new_state.Print()

                # Flip the perspective, always make the player to play white
                new_state.Invert()

                # Debug print
                if printgame==i_game and move%2==1:
                    new_state.Print()

                reward = new_state.RewardValue()
                rewards.append(reward)
                new_states.append(new_state)
                action_probabilties_out.append(action_probs)
                chosen_actions_out.append(action)

        return action_probabilties_out, chosen_actions_out, new_states, rewards