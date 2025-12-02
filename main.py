"""
File: main.py
Gareth Smith, 2025

===============================================================================
Nine Men's Morris — Main Application Entrypoint
-------------------------------------------------------------------------------
This module launches the UI menu and hooks up the callbacks for:
    • Player vs Player
    • Player vs Computer (various AI difficulty levels)
    • About page, rules page
    • Tutorial (not implemented)

It integrates the GUI menu with the Game engine, MCTS-based neural network
players, and model checkpoint loading.
===============================================================================
"""

import app.menu
from boardgame.game import Game, DisplayType
import torch
from training.arena_fight_simul import LoadArgs
from engine.model import NMM_Model
from boardgame.player_NN_MCTS import Player_NN_MCTS


if __name__ == "__main__":
    menu = app.menu.NineMensMorrisMenu()


    # -----------------------------------------------------------------------
    # Function setup
    # -----------------------------------------------------------------------

    # Hook up your real callbacks here:
    def start_pvp():
        """
        Launches a human vs human match using the graphical display.
        """
        print(">> Launching Player vs Player...")
        menu._transition_to_game()

        # Game() defaults to p1=human, p2=human for GraphicDisplay
        g = Game(displaytype=DisplayType.GraphicDisplay, display=menu.display)
        g.tickspeed = 30
        g.GameLoop()

        # Return to main menu when the match finishes
        menu._goto_main()

    def start_pvc(diff_str: str, is_white: bool):
        """
        Launches Player vs Computer:
            diff_str : user-facing difficulty label (e.g. "Beginner")
            is_white : True if human plays White, False if human plays Black
        """
        print(f">> Launching Player vs Computer ({diff_str})...")
        menu._transition_to_game()

        device = torch.device('mps')

        # Map menu difficulty to model versions
        version_names = {
            "Beginner": "untrained",
            "Journeyman": "trainup_v5_1",
            "Grandmaster": "from_scratch_with_tie_rewards_and_20_res_5",
            "Magnus": "champion"
        }
        version = version_names[diff_str]

        # Load model config (num_simulations, n_res, etc.)
        args = LoadArgs("./models/"+version+".json")
        args['num_simulations'] = 10000
        args['time_per_move'] = 1

        # Build / load NN model
        model = NMM_Model(device,args['n_res'])
        model.LoadCheckpoint("./models/",version)
        opponent = Player_NN_MCTS(model,args,device,isX=(not is_white), verbose=2)

        # Choose which slot to place the AI in
        if is_white:
            g = Game(displaytype=DisplayType.GraphicDisplay, p2=opponent, display=menu.display)
        else:
            g = Game(displaytype=DisplayType.GraphicDisplay, p1=opponent, display=menu.display)

        # Run game loop
        g.tickspeed = 30
        g.boardstate.max_length = 99999
        g.GameLoop()

        # Return to main menu
        menu._goto_main()


    def show_tutorial():
        """
        Placeholder tutorial callback.
        """
        print(">> Tutorial selected")


    # -----------------------------------------------------------------------
    # Main entrypoint
    # -----------------------------------------------------------------------

    # Register callbacks with main menu
    menu.on_player_vs_player = start_pvp
    menu.on_player_vs_computer = start_pvc
    menu.on_tutorial = show_tutorial

    # Run main menu loop
    menu._build_main_menu()
    menu.run()
