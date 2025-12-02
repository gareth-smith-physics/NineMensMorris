"""
File: boardgame/game.py
Gareth Smith, 2025

Main game loop and controller logic for Nine Men's Morris.
This is used for a human player to play the game - it is not used in model training self-play.

This file holds a BoardstateWithHistory instance, and two Player instances.
It implements the GameLoop() by asking each player in turn for their action,
and then updating the boardstate accordingly.
It also interacts with the visual display.

If a player instance is set to None, the user will input the actions.

"""

from enum import Enum
from time import time, perf_counter
import pygame

from misc.helpers import *
from boardgame.boardstate import Boardstate, Gamestate
from boardgame.player import Player
from app.display import Display
from boardgame.boardstate_with_history import BoardstateWithHistory

# ------------------
# Display type enumeration
# ------------------

class DisplayType(Enum):
    NoDisplay      = 0
    TextDisplay    = 1
    GraphicDisplay = 2


# ------------------
# Game class
# ------------------

class Game:
    """
    High-level controller class managing a single game instance for user gameplay.
    """
    def __init__(self,
                 boardstate:Boardstate = None,
                 displaytype = DisplayType.NoDisplay,
                 p1:Player = None,
                 p2:Player = None,
                 display=None
                 ) -> None:
        

        # Game data
        self.boardstate:BoardstateWithHistory = BoardstateWithHistory(boardstate.board,boardstate.state) if boardstate else BoardstateWithHistory()
        self.p1 = p1
        self.p2 = p2
        self.game_over = False

        # Display data
        self.display_type = displaytype
        self.display = display if display is not None else Display() if displaytype==DisplayType.GraphicDisplay else None
        self.splash_time = 0
        self.splash_text = ""
        self.clicked = -2
        self.click_time = 0
        self.tickspeed = 30

        if ((p1==None or p2==None) and displaytype!=DisplayType.GraphicDisplay):
            raise Exception("Game initialization failure! No player and game is not graphic.")
        

    # --- Debug print

    def Print(self) -> None:
        """Print the current boardstate."""
        self.boardstate.Print()


    # --- Game over splash screen

    def GameOver(self, result:int) -> None:
        """
        Called when the game ends to display a splash screen.
        result = 1 (White wins), -1 (Black wins), 0 (Tie)
        """
        if self.game_over:
            return
        self.game_over = True
        self.splash_text = "White wins!" if result==1 else "Black wins!" if result==-1 else "Tie game."
        self.splash_time = perf_counter()
        print("White wins!" if result==1 else "Black wins!" if result==-1 else "Tie game.")

    # --- Full game loop

    def GameLoop(self) -> Gamestate:
        """
        Main game loop. Handles:
        - Rendering
        - Player input (AI or human)
        - State transitions
        """
        while True:

            # --- Display handling

            if self.display:
                self.display.Draw(self.boardstate.board)

                # --- Display turn/state indicator
                if self.boardstate.state in (Gamestate.X_to_move,Gamestate.X_to_place,Gamestate.X_to_remove,Gamestate.X_wins):
                    self.display.DisplayWhiteText(
                        "White to move." if self.boardstate.state==Gamestate.X_to_move else
                        "White to place." if self.boardstate.state==Gamestate.X_to_place else
                        "White to remove a black piece." if self.boardstate.state==Gamestate.X_to_remove else
                        "White wins!")
                if self.boardstate.state in (Gamestate.O_to_move,Gamestate.O_to_place,Gamestate.O_to_remove,Gamestate.O_wins):
                    self.display.DisplayBlackText(
                        "Black to move." if self.boardstate.state==Gamestate.O_to_move else
                        "Black to place." if self.boardstate.state==Gamestate.O_to_place else
                        "Black to remove a white piece." if self.boardstate.state==Gamestate.O_to_remove else
                        "Black wins!")
                    
                # --- Display splash text
                if perf_counter()>0 and perf_counter()-self.splash_time < 2:
                    self.display.DisplaySplashText(self.splash_text)
                self.display.Update()

                # --- Process pygame mouse/keyboard events
                for event in pygame.event.get():
                    if self.game_over and (event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN):
                        return self.boardstate.state
                    if event.type == pygame.QUIT:
                        return Gamestate.game_tie
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        return Gamestate.game_tie
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.clicked = self.display.HandleClick()
                        self.click_time = time()
                    if event.type ==  pygame.MOUSEBUTTONUP and event.button == 1 and self.display.selected!=-1:
                        if time() > self.click_time + 0.5:
                            self.clicked = self.display.HandleClick()

            # --- Draw check
            self.boardstate.CheckForDraw()

            # --- Game end states
            if self.boardstate.state==Gamestate.X_wins:
                self.GameOver(1)
                if not self.display:
                    return Gamestate.X_wins

            elif self.boardstate.state==Gamestate.O_wins:
                self.GameOver(-1)
                if not self.display:
                    return Gamestate.O_wins

            elif self.boardstate.state==Gamestate.game_tie:
                self.GameOver(0)
                if not self.display:
                    return Gamestate.game_tie


            # --- X to move
            elif self.boardstate.state==Gamestate.X_to_move:
                
                # AI
                if self.p1:
                    if len(self.display.ghost_piece_placements)==0:
                        i, j = self.p1.GetMove(self.boardstate)
                        self.display.DrawPieceMoving(i, j, True)
                        self.boardstate.Move(i,j)

                # Human
                else:
                    if self.clicked!=-2:   # Process click
                        if self.clicked==-1 or self.clicked==self.display.selected:   # Deselection
                            self.display.selected = -1
                        elif self.display.selected==-1:   # Select piece
                            if (SingleTileBitboard(self.clicked) & self.boardstate.board.white) != 0:
                                self.display.selected = self.clicked
                                self.display.selected_colour_is_white = True
                        else:  # Move piece
                            self.boardstate.Move(self.display.selected, self.clicked)
                            self.display.selected = -1
                    self.clicked = -2

            # --- O to move
            elif self.boardstate.state==Gamestate.O_to_move:

                # AI
                if self.p2:
                    if len(self.display.ghost_piece_placements)==0:
                        i, j = self.p2.GetMove(self.boardstate)
                        self.display.DrawPieceMoving(i, j, False)
                        self.boardstate.Move(i,j)

                # Human
                else:
                    if self.clicked!=-2:   # Process click
                        if self.clicked==-1 or self.clicked==self.display.selected:   # Deselection
                            self.display.selected = -1
                        elif self.display.selected==-1:   # Select piece
                            if (SingleTileBitboard(self.clicked) & self.boardstate.board.black) != 0:
                                self.display.selected = self.clicked
                                self.display.selected_colour_is_white = False
                        else:  # Move piece
                            self.boardstate.Move(self.display.selected, self.clicked)
                            self.display.selected = -1
                    self.clicked = -2

            # --- X to place
            elif self.boardstate.state==Gamestate.X_to_place:

                # AI
                if self.p1:
                    if len(self.display.ghost_piece_placements)==0:
                        self.boardstate.Place(self.p1.GetPlacement(self.boardstate))

                # Human
                else:
                    if self.clicked!=-2:   # Process click
                        if self.clicked==-1 or self.clicked==self.display.selected:   # Deselection
                            self.display.selected = -1
                        elif self.display.selected==-1:   # Select piece
                            if self.clicked==24:
                                self.display.selected = self.clicked
                                self.display.selected_colour_is_white = True
                        else:  # Move piece
                            self.boardstate.Place(self.clicked)
                            self.display.selected = -1
                    self.clicked = -2

            # --- O to place
            elif self.boardstate.state==Gamestate.O_to_place:

                # AI
                if self.p2:
                    if len(self.display.ghost_piece_placements)==0:
                        self.boardstate.Place(self.p2.GetPlacement(self.boardstate))

                # Human
                else:
                    if self.clicked!=-2:   # Process click
                        if self.clicked==-1 or self.clicked==self.display.selected:   # Deselection
                            self.display.selected = -1
                        elif self.display.selected==-1:   # Select piece
                            if self.clicked==25:
                                self.display.selected = self.clicked
                                self.display.selected_colour_is_white = False
                        else:  # Move piece
                            self.boardstate.Place(self.clicked)
                            self.display.selected = -1
                    self.clicked = -2

            # --- X to remove
            elif self.boardstate.state==Gamestate.X_to_remove:

                # AI
                if self.p1:
                    removal = self.p1.GetRemoval(self.boardstate)
                    if self.boardstate.Remove(removal):
                        if self.display:
                            self.display.AddGhostPiece(removal,False)
                
                # Human
                else:
                    if self.clicked!=-2 and self.clicked!=-1:
                        if self.boardstate.Remove(self.clicked):
                            if self.display:
                                self.display.AddGhostPiece(self.clicked,False)
                    self.clicked = -2

            # --- O to remove
            elif self.boardstate.state==Gamestate.O_to_remove:

                # AI
                if self.p2:
                    removal = self.p2.GetRemoval(self.boardstate)
                    if self.boardstate.Remove(removal):
                        if self.display:
                            self.display.AddGhostPiece(removal,True)

                # Human
                else:
                    if self.clicked!=-2 and self.clicked!=-1:
                        if self.boardstate.Remove(self.clicked):
                            if self.display:
                                self.display.AddGhostPiece(self.clicked,True)
                    self.clicked = -2

            # Display tick
            if self.display_type==DisplayType.GraphicDisplay:
                pygame.time.Clock().tick(self.tickspeed)

            # Print text display
            elif self.display_type==DisplayType.TextDisplay:
                self.boardstate.board.Print()