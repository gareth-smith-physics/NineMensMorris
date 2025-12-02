"""
File: app/animations/piece_stash_animator.py
Gareth Smith, 2025

Utility class for animating the sliding-in of unplaced (stash) pieces
in the Nine Men's Morris UI.

This module provides PieceStashAnimator, which takes the pre-rendered
background, board drawing function, and current stash sizes, and animates
white/black pieces sliding into their positions with an ease-in-out cubic
timing curve.

Generated with ChatGPT-4.
"""

import pygame, time
from typing import List, Tuple, Callable

Point = Tuple[int, int]


# ----- Helper function ---------

def _ease_in_out_cubic(t: float) -> float:
    """
    Smooth cubic easing function.
    Maps t ∈ [0,1] into a curve that accelerates then decelerates.

    Args:
        t: Normalized time in [0, 1].

    Returns:
        Cubic-eased value in [0, 1].
    """
    return 4*t*t*t if t < 0.5 else 1 - pow(-2*t + 2, 3)/2


# ----- Animator class --------

class PieceStashAnimator:
    """
    Animates the white/black unplaced pieces sliding from off-screen into
    their stash positions. This is intended to be called immediately after
    a line-transition effect (e.g., the "draw lines" animation).

    Typical usage:
        animator = PieceStashAnimator(...)
        animator.play(clock)

    Args:
        screen: The main pygame drawing surface.
        bg_surface: Pre-rendered background surface (board + decorations).
        n_white: Number of unplaced white pieces.
        n_black: Number of unplaced black pieces.
        screen_size: Side length of the window in pixels.
        piece_size: Side length of piece sprites in pixels.
        draw_lines_fn: Callback to draw board lines (e.g., DrawLines()).
        duration_ms: Animation duration in milliseconds (default 1000).
    """
    def __init__(
        self,
        screen: pygame.Surface,
        bg_surface: pygame.Surface,
        n_white: int,
        n_black: int,
        screen_size: int,
        piece_size: int,
        draw_lines_fn: Callable[[], None],   # call your DrawLines() here
        duration_ms: int = 1000
    ):
        # --- Store references 
        self.screen = screen
        self.bg = bg_surface
        self.n_white = n_white
        self.n_black = n_black
        self.S = screen_size
        self.P = piece_size
        self.draw_lines_fn = draw_lines_fn
        self.duration = duration_ms

        # --- Load piece images
        self.white_piece = pygame.transform.scale(pygame.image.load("resources/white_piece.png"),(piece_size,piece_size))
        self.black_piece = pygame.transform.scale(pygame.image.load("resources/black_piece.png"),(piece_size,piece_size))

        # --- Precompute the target stash positions
        self.white_targets: List[Point] = [
            (int((self.S // 12) + 0.5*self.P*(k-1)),
             int(self.S*23 // 24 - 0.75*self.P))
            for k in range(self.n_white)
        ]
        self.black_targets: List[Point] = [
            (int((self.S*11 // 12) - 0.5*self.P*(k+1)),
             int(self.S*23 // 24 - 0.75*self.P))
            for k in range(self.n_black)
        ]

        # --- Start positions: off-screen left/right
        self.x_left = -2 * self.P
        self.x_right = self.S + 2 * self.P



    def play(self, clock: pygame.time.Clock, fps: int = 60):
        """
        Runs the animation loop until the pieces reach their targets.

        Args:
            clock: A pygame Clock for frame-rate regulation.
            fps: Target frames per second for the animation loop.
        """
        start = time.perf_counter()
        done = False

        # Prepare alpha-capable copies (so we can fade as they slide in)
        white_surf = self.white_piece.convert_alpha()
        black_surf = self.black_piece.convert_alpha()

        while not done:

            # --- Handle input events to skip animation
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    done = True

            # --- Time progression
            t_ms = (time.perf_counter() - start) * 1000.0
            p = min(1.0, t_ms / self.duration)
            e = _ease_in_out_cubic(p)

            # --- Redraw background + board
            self.screen.fill((255, 255, 255))
            self.screen.blit(self.bg, (0, 0))
            self.draw_lines_fn()  # full board lines

            # --- Animate white pieces
            if self.n_white > 0:
                for (tx, ty) in self.white_targets:
                    # Slide from left -> right until target x
                    cx = min(int(self.x_left + (self.x_right - self.x_left) * e), tx)
                    self.screen.blit(white_surf, (cx, ty))

            # --- Animate black pieces
            if self.n_black > 0:
                for (tx, ty) in self.black_targets:
                    # Slide from right -> left until target x
                    cx = max(int(self.x_right + (self.x_left - self.x_right) * e), tx)
                    self.screen.blit(black_surf, (cx, ty))

            # --- Update display
            pygame.display.flip()
            clock.tick(fps)
            if p >= 1.0:
                done = True
