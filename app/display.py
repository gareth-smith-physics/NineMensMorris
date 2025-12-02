"""
File: app/display.py
Gareth Smith, 2025

Pygame-based graphical renderer for Nine Men's Morris.
Handles:
  - Drawing the board grid and lines
  - Rendering white/black pieces
  - Ghost-piece fade animations (for captures that just occurred)
  - Moving-piece animations
  - Displaying splash screens and text overlays
  - Handling user clicks for placement/movement selection

• Piece animations use linear interpolation with timers controlled by constants:
      FADE_ANIMATION_SPEED
      MOVE_ANIMATION_SPEED
• Special click indices:
      24 → white unplaced area
      25 → black unplaced area
• `selected` tracks the currently-selected piece or “in-hand” piece.

No game logic is handled here — this class only draws and captures UI events.
"""


import numpy as np
import pygame
from misc.helpers import *
from boardgame.board import Board

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

SCREEN_SIZE = 600               # The size of the screen in pixels
PIECE_SIZE = 50                 # The size of a piece in pixels
MIN_CLICK_DIST = 50             # The number of pixels within which you must click to select a piece
FADE_ANIMATION_SPEED = 0.04     # The speed of the ghost piece fading animation after a piece capture
MOVE_ANIMATION_SPEED = 0.04     # The speed of the piece movement animation



# ----------------------------------------------------------------------
# Display Class
# ----------------------------------------------------------------------


class Display:
    """
    Handles all rendering for Nine Men's Morris using pygame.

    Responsibilities:
        • Load background & piece assets
        • Draw board lines and piece positions
        • Animate piece movements and ghost fades
        • Handle click detection
        • Render text and splash images
    """
    def __init__(self, screen=None) -> None:
        pygame.init()

        # Text rendering fonts
        self.font = pygame.font.SysFont('Arial', 24)
        self.splash_font = pygame.font.SysFont('Arial', 52, bold=True)

        # Screen setup
        self.screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE)) if screen is None else screen
        pygame.display.set_caption("Nine Men's Morris")

        # Board point coordinates
        self.points = self.GetPoints()

        # Assets
        self.bg = pygame.image.load("resources/background_texture.jpg")
        self.white_piece = pygame.transform.scale(pygame.image.load("resources/white_piece.png").convert_alpha(),(PIECE_SIZE,PIECE_SIZE))
        self.black_piece = pygame.transform.scale(pygame.image.load("resources/black_piece.png").convert_alpha(),(PIECE_SIZE,PIECE_SIZE))
        self.splash = pygame.transform.scale(pygame.image.load("resources/splash.png"),(SCREEN_SIZE,SCREEN_SIZE//2))

        # UI State
        self.selected = -1                      # Selected piece index
        self.selected_colour_is_white = True    # Selected piece colour

        # Ghost piece animations
        self.ghost_piece_placements = []
        self.ghost_piece_is_white = []
        self.ghost_piece_timer = []

        # Moving piece animations
        self.piece_moving_from = -1
        self.piece_moving_to = -1
        self.piece_moving_timer = 1.0
        self.piece_moving_is_white = True


    # ------------------------------------------------------------------
    # Top-level draw call
    # ------------------------------------------------------------------

    def Draw(self, board:Board = None) -> None:
        """
        Draws the full board state, pieces, lines, animations, and selection UI.
        """

        # Background
        self.screen.fill((255, 255, 255))
        self.screen.blit(self.bg, (0, 0))

        # Geometry
        self.DrawLines()

        if board:
            # Stationary pieces
            for white in GetPieces(board.white):
                self.DrawPiece(white,True)
            for black in GetPieces(board.black):
                self.DrawPiece(black,False)

            # Unplaced pieces (adjusted if the player currently holds one)
            self.DrawUnplaced(board.GetWhiteInHand()-1*(self.selected==24),board.GetBlackInHand()-1*(self.selected==25))

            # Moving pieces
            self.DrawMovingPiece()
            self.DrawGhosts()

        # Draw piece following the cursor if selected
        if self.selected>=0:
            self.DrawPieceToCursor(self.selected_colour_is_white)

    def Update(self) -> None:
        """Refresh the display."""
        pygame.display.update()


    # ------------------------------------------------------------------
    # Drawing individual components
    # ------------------------------------------------------------------

    def DrawPiece(self, i:int, w:bool, alpha:float = 1.0) -> None:
        """
        Draw a white/black piece at board index i with optional transparency.
        """
        # Do not draw pieces which are currently being moved or selected
        if i!=self.selected and i!=self.piece_moving_to:
            alpha = int(255 * alpha)
            image = self.white_piece if w else self.black_piece
            image.set_alpha(alpha)
            self.screen.blit(image, (self.points[i][0]-PIECE_SIZE//2, self.points[i][1]-PIECE_SIZE//2))


    def DrawUnplaced(self, n_white:int, n_black:int) -> None:
        """
        Draw the row of unplaced pieces for each player.
        """
        for k in range(n_white):
            self.screen.blit(self.white_piece, ((SCREEN_SIZE // 12) + 0.5*PIECE_SIZE*(k-1), SCREEN_SIZE*23 // 24  - 0.75*PIECE_SIZE))
        for k in range(n_black):
            self.screen.blit(self.black_piece, ((SCREEN_SIZE*11 // 12) - 0.5*PIECE_SIZE*(k+1), SCREEN_SIZE*23 // 24 - 0.75*PIECE_SIZE))


    def DrawPieceMoving(self, i_from:int, i_to:int, is_white:bool):
        """
        Initiate a move animation from one point to another.
        """
        self.piece_moving_from = i_from
        self.piece_moving_to = i_to
        self.piece_moving_timer = 1.0
        self.piece_moving_is_white = is_white


    def DrawMovingPiece(self):
        """
        Draw an animatied piece travelling in a straight line from
        piece_moving_from → piece_moving_to using linear interpolation.
        """
        if self.piece_moving_from!=-1:
            x0 = self.points[self.piece_moving_from][0]-PIECE_SIZE//2
            y0 = self.points[self.piece_moving_from][1]-PIECE_SIZE//2
            x1 = self.points[self.piece_moving_to][0]-PIECE_SIZE//2
            y1 = self.points[self.piece_moving_to][1]-PIECE_SIZE//2
            x = x1 + (x0-x1)*self.piece_moving_timer
            y = y1 + (y0-y1)*self.piece_moving_timer
            image = self.white_piece if self.piece_moving_is_white else self.black_piece
            image.set_alpha(255)
            self.screen.blit(image, (x, y))
            self.piece_moving_timer -= MOVE_ANIMATION_SPEED
            if self.piece_moving_timer<=0:
                self.piece_moving_from = -1
                self.piece_moving_to = -1


    def AddGhostPiece(self, i: int, white:bool) -> None:
        """
        Adds a fading ghost piece at position i.
        Used to animate captures.
        """
        self.ghost_piece_placements.append(i)
        self.ghost_piece_timer.append(1.0)
        self.ghost_piece_is_white.append(white)


    def DrawGhosts(self):
        """
        Draw ghost pieces in their current faded state.
        Remove ghosts whose timer has fully expired.
        """
        for i in range(len(self.ghost_piece_placements)):
            self.DrawPiece(self.ghost_piece_placements[i],self.ghost_piece_is_white[i],self.ghost_piece_timer[i])
            if self.piece_moving_from==-1:
                self.ghost_piece_timer[i] -= FADE_ANIMATION_SPEED
        if len(self.ghost_piece_timer)>0 and self.ghost_piece_timer[0] <= 0:
            self.ghost_piece_is_white.pop(0)
            self.ghost_piece_timer.pop(0)
            self.ghost_piece_placements.pop(0)

    def DrawLines(self) -> None:
        """Draw the lines between every pair of adjacent positions."""
        for i in range(24):
            for j in range(24):
                if IsAdjacent(i,j):
                    pygame.draw.line(self.screen, (0, 0, 0), self.points[i], self.points[j], 2)

    def DrawPieceToCursor(self, w:bool) -> None:
        """Draw a white/black piece at the current mouse cursor location."""
        self.screen.blit(self.white_piece if w else self.black_piece, (pygame.mouse.get_pos()[0]-PIECE_SIZE//2, pygame.mouse.get_pos()[1]-PIECE_SIZE//2))


    # ------------------------------------------------------------------
    # Text drawing
    # ------------------------------------------------------------------


    def DisplayWhiteText(self, text:str) -> None:
        """Render text on the left side (white player)."""
        text_surface = self.font.render(text, True, (91, 43, 25))
        self.screen.blit(text_surface,((SCREEN_SIZE // 12), (SCREEN_SIZE // 24)))


    def DisplayBlackText(self, text:str) -> None:
        """Render text on the right side (black player)."""
        text_surface = self.font.render(text, True, (91, 43, 25))
        text_rect = text_surface.get_rect()
        text_rect.topright = (SCREEN_SIZE*11 // 12), (SCREEN_SIZE // 24)
        self.screen.blit(text_surface,text_rect)


    def DisplaySplashText(self, text:str) -> None:
        """Render splash banner with large text in the middle of the screen."""
        self.screen.blit(self.splash, (0, SCREEN_SIZE // 4))
        text_surface = self.splash_font.render(text, True, (0,0,0))
        text_rect = text_surface.get_rect()
        text_rect.center = SCREEN_SIZE //2, SCREEN_SIZE //2
        self.screen.blit(text_surface,text_rect)


    # ------------------------------------------------------------------
    # Click coordinate handling
    # ------------------------------------------------------------------

    def HandleClick(self) -> int:
        """
        Returns:
            24 if clicking white unplaced area
            25 if clicking black unplaced area
            0-23 for board locations
            -1 otherwise
        """
        x, y = pygame.mouse.get_pos()
        if y > ((SCREEN_SIZE*5) // 6 + MIN_CLICK_DIST//2):
            if x < SCREEN_SIZE // 2:
                return 24
            else:
                return 25
        for i in range(24):
            px, py = self.points[i]
            if np.sqrt((x-px)*(x-px)+(y-py)*(y-py))<MIN_CLICK_DIST:
                return i
        return -1


    # ------------------------------------------------------------------
    # Board coordinate construction
    # ------------------------------------------------------------------

    def GetPoints(self) -> list[tuple[int,int]]:
        """
        Compute the pixel coordinates of the 24 board positions.
        These form three concentric squares (outer, middle, inner).
        """
        center = SCREEN_SIZE // 2
        radius = SCREEN_SIZE // 3
        outer = [
            (center - radius, center - radius), # Top-left
            (center, center - radius),              # Top-center
            (center + radius, center - radius), # Top-right
            (center + radius, center),              # Right-center
            (center + radius, center + radius), # Bottom-right
            (center, center + radius),              # Bottom-center
            (center - radius, center + radius), # Bottom-left
            (center - radius, center)               # Left-center
        ]
        middle = [
            (center - radius * 2 // 3, center - radius * 2 // 3), # Top-left
            (center, center - radius  * 2 // 3),                     # Top-center
            (center + radius  * 2 // 3, center - radius  * 2 // 3), # Top-right
            (center + radius  * 2 // 3, center),                     # Right-center
            (center + radius  * 2 // 3, center + radius  * 2 // 3), # Bottom-right
            (center, center + radius  * 2 // 3),                     # Bottom-center
            (center - radius  * 2 // 3, center + radius  * 2 // 3), # Bottom-left
            (center - radius  * 2 // 3, center)                      # Left-center
        ]
        inner = [
            (center - radius // 3, center - radius // 3), # Top-left
            (center, center - radius // 3),                     # Top-center
            (center + radius // 3, center - radius // 3), # Top-right
            (center + radius // 3, center),                     # Right-center
            (center + radius // 3, center + radius // 3), # Bottom-right
            (center, center + radius // 3),                     # Bottom-center
            (center - radius // 3, center + radius // 3), # Bottom-left
            (center - radius // 3, center)                      # Left-center
        ]
        return outer + middle + inner