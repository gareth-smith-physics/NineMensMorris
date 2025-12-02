"""
File: app/menu.py
Gareth Smith, 2025

This module implements the graphical menu system for the Nine Men's Morris
game. It provides multiple navigable screens (main menu, difficulty
selection, side selection, rules, about) and supports both mouse and
keyboard interaction. It also manages animated transitions into the game
screen and binds external callbacks for gameplay startup.

Structure:
    - Internal _Button class
    - NineMensMorrisMenu: main UI controller
    - Submenu builders
    - Rendering pipeline
    - Input handlers
    - Main loop
"""



import pygame
from typing import Callable, List, Tuple, Optional
import app.animations.transition
import app.animations.pieces
from app.display import *
from boardgame.game import *
import torch
from engine.model import NMM_Model
from boardgame.player_NN_MCTS import Player_NN_MCTS
import textwrap
from training.arena_fight_simul import LoadArgs

Color = Tuple[int, int, int]

class _Button:
    """
    Simple clickable/keyboard-focusable button.

    Attributes:
        rect     : pygame.Rect defining the button's geometry
        label    : text label drawn on the button
        callback : function executed when button is selected
        hotkey   : optional keyboard accelerator
        hover    : bool indicating if the mouse is over this button
    """
    def __init__(self, rect: pygame.Rect, label: str, callback: Callable[[], None], hotkey: Optional[int] = None):
        self.rect = rect
        self.label = label
        self.callback = callback
        self.hotkey = hotkey
        self.hover = False

class NineMensMorrisMenu:
    """
    A full-screen menu UI for Nine Men's Morris.

    Screens:
        - main menu
        - side selection (white/black)
        - difficulty selection
        - rules page
        - about page

    Controls:
        Up/Down (or W/S)  : navigate
        Enter             : activate
        Hotkeys           : trigger buttons directly
        Esc               : navigation/back/quit
    """
    def __init__(self, size: Tuple[int, int] = (600, 600), title: str = "Nine Men's Morris"):

        # --- pygame initialization
        pygame.init()
        self.screen = pygame.display.set_mode(size)
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.size = size

        # --- Colors
        self.CARD: Color = (30, 37, 48)
        self.ACCENT: Color = (70, 179, 141)    # hover/active
        self.TEXT_LIGHT: Color = (233, 238, 244)
        self.TEXT_DARK: Color = (91, 43, 25)
        self.MUTED: Color = (160, 170, 185)

        # --- Fonts
        self.font_title = pygame.font.SysFont(None, 56)
        self.font_btn = pygame.font.SysFont(None, 36)
        self.font_small = pygame.font.SysFont("Arial", 20)

        # --- Textures
        self.bg = pygame.image.load("resources/background_texture.jpg")
        self.button_texture = pygame.image.load("resources/dark_wood.png")
        self.white_piece = pygame.transform.scale(pygame.image.load("resources/white_piece.png"),(PIECE_SIZE,PIECE_SIZE))
        self.black_piece = pygame.transform.scale(pygame.image.load("resources/black_piece.png"),(PIECE_SIZE,PIECE_SIZE))
        
        # --- Placeholder callbacks
        self.on_player_vs_player: Callable[[], None] = lambda: print("[Menu] Start Player vs Player")
        self.on_tutorial: Callable[[], None] = lambda: print("[Menu] Show Tutorial")
        self.on_about: Callable[[], None] = lambda: print("[Menu] Show About")
        self.on_player_vs_computer: Callable[[str], None] = lambda diff_str, is_white: print(f"[Menu] Start PvC - {diff_str} - Player is {"White" if is_white else "Black"}")

        # --- Menu state
        self.state: str = "main"
        self.buttons: List[_Button] = []
        self.focus_idx: int = 0    # keyboard focus
        self.is_white = True

        # --- Transition animator
        self.display = Display()


    # ---------- Layout Builders ----------


    def _center_column(self, labels: List[Tuple[str, Optional[int]]], top_offset: int = 120, vgap: int = 16, bw: int = 360, bh: int = 56) -> List[_Button]:
        """
        Helper to generate vertically stacked centered buttons.
        """
        W, H = self.size
        x = (W - bw) // 2
        y = top_offset
        btns: List[_Button] = []
        for text, hotkey in labels:
            rect = pygame.Rect(x, y, bw, bh)
            y += bh + vgap
            btns.append(_Button(rect, text, lambda t=text: None, hotkey=hotkey))
        return btns


    def _build_main_menu(self):
        """
        Main menu builder.
        """
        labels = [
            ("Player vs Computer", pygame.K_c),
            ("Player vs Player",   pygame.K_p),
            ("Tutorial",           pygame.K_t),
            ("Rules",              pygame.K_r),
            ("About",              pygame.K_a),
            ("Quit",               pygame.K_q),
        ]
        self.buttons = self._center_column(labels)
        self.buttons[0].callback = self._goto_side_selection
        self.buttons[1].callback = self.on_player_vs_player
        self.buttons[2].callback = self.on_tutorial
        self.buttons[3].callback = self._goto_rules
        self.buttons[4].callback = self._goto_about
        self.buttons[5].callback = self._quit
        self.state = "main"
        self.focus_idx = 0


    def _build_difficulty_menu(self):
        """
        Difficulty menu builder.
        """
        labels = [
            ("Beginner",   pygame.K_1),
            ("Journeyman", pygame.K_2),
            ("Grandmaster",   pygame.K_3),
            ("Magnus",   pygame.K_4),
        ]
        self.buttons = self._center_column(labels, top_offset=200)
        # wire callbacks
        self.buttons[0].callback = lambda: self._pick_difficulty("Beginner")
        self.buttons[1].callback = lambda: self._pick_difficulty("Journeyman")
        self.buttons[2].callback = lambda: self._pick_difficulty("Grandmaster")
        self.buttons[3].callback = lambda: self._pick_difficulty("Magnus")
        self.state = "difficulty"
        self.focus_idx = 0


    def _build_side_selection_menu(self):
        """
        Side selection menu builder.
        """
        labels = [
            ("Play as White",   pygame.K_1),
            ("Play as Black", pygame.K_2),
        ]
        self.buttons = self._center_column(labels, top_offset=240)
        # wire callbacks
        self.buttons[0].callback = lambda: self._pick_side(True)
        self.buttons[1].callback = lambda: self._pick_side(False)
        self.state = "side selection"
        self.focus_idx = 0


    def _build_rules_menu(self):
        labels = [
            ("Back",   pygame.K_1),
        ]
        self.buttons = self._center_column(labels, top_offset=500)
        # wire callbacks
        self.buttons[0].callback = lambda: self._goto_main()
        self.state = "rules"
        self.focus_idx = -1

        self.rules_text = "      The aim of Nine Mens Morris is to make 'mills', i.e. straight lines of three in a row. When a mill is formed, an opponent's piece is removed. The game is won when the opponent has only two remaining pieces, or has no legal moves.\n\n      First, players take turns to place a piece on any unoccupied point. Once all pieces are placed, players take turns moving one piece along a line to an adjacent point. If a player has only three pieces remaining, they may instead move their piece to any unoccupied point.\n\n      Whenever a player forms a mill, they must remove an opponent's piece. This piece must not be in a mill, unless no other option is available."

    def _build_about_menu(self):
        labels = [
            ("Back",   pygame.K_1),
        ]
        self.buttons = self._center_column(labels, top_offset=500)
        # wire callbacks
        self.buttons[0].callback = lambda: self._goto_main()
        self.state = "about"
        self.focus_idx = -1

        self.about_text = "      Nine Men's Morris is a simple strategy game originating with the Romans, or perhaps even the Ancient Egyptians. It was highly popular in medieval England, and was later featured in Shakespeare's 'A Midsummer Night's Dream'. Today, it is less well-known, although boards can still be found in the Cyclades islands.\n\n      This version was built by Gareth Smith. It features a computer opponent based on the AlphaZero deep reinforcement learning scheme. This AI was trained via hundreds of thousands of self-play games, played over a few days on the apple M1 chip. It encorporates the 16-fold symmetry of the board, and a tabulation of the 3v3 endgame positions."


    # ---------- State Transitions ----------

    def _goto_main(self):
        self._build_main_menu()

    def _goto_difficulty(self):
        self._build_difficulty_menu()

    def _goto_side_selection(self):
        self._build_side_selection_menu()

    def _goto_rules(self):
        self._build_rules_menu()

    def _goto_about(self):
        self._build_about_menu()

    def _pick_difficulty(self, diff_str: str):
        """
        Forward selected difficulty to external callback.
        """
        self.on_player_vs_computer(diff_str, self.is_white)

    def _pick_side(self, is_white: bool):
        """
        Store chosen color then move to difficulty selection.
        """
        self.is_white = is_white
        self._goto_difficulty()
        

    def _quit(self):
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    # ---------- Drawing ----------

    def _get_panel_rect(self):
        """
        Bounding card panel framing the currently displayed buttons.
        """
        W, H = self.size
        top = self.buttons[0].rect.top - 24
        bottom = self.buttons[-1].rect.bottom + 24
        left = W//2 - 420//2
        right = W//2 + 420//2
        return pygame.Rect(left, top, right - left, bottom - top)

    def _draw(self):
        """
        Main render entry point — draws title, panels, text pages, and buttons.
        """
        self.screen.blit(self.bg, (0, 0))
        W, H = self.size

        # Title
        title = "Nine Men's Morris"
        surf_title = self.font_title.render(title, True, self.TEXT_DARK)
        self.screen.blit(surf_title, (W//2 - surf_title.get_width()//2, 32))

        # Card panel behind buttons
        if self.buttons and self.state!="rules" and self.state!="about":
            pygame.draw.rect(self.screen, (0,0,0), self._get_panel_rect(), 2)

        # Paragraph text
        if self.state=="rules":
            self._draw_paragraph(self.rules_text)
        elif self.state=="about":
            self._draw_paragraph(self.about_text)

        # Buttons
        for i, b in enumerate(self.buttons):
            self._draw_button(b, focused=(i == self.focus_idx))

        pygame.display.flip()

    def _draw_button(self, btn: _Button, focused: bool):
        """
        Draws a single button, including background highlight and text label.
        """
        pygame.draw.rect(self.screen, (0,0,0), btn.rect, width=2)
        
        # Highlighted background texture
        if (btn.hover or focused):
            self.screen.blit(self.button_texture.subsurface((0,0,btn.rect[2],btn.rect[3])), (btn.rect[0], btn.rect[1]))

        # Text label
        color = self.TEXT_LIGHT if (btn.hover or focused) else self.TEXT_DARK
        label = self.font_btn.render(btn.label, True, color)
        self.screen.blit(label, (btn.rect.centerx - label.get_width()//2,
                                 btn.rect.centery - label.get_height()//2))
        
    def _draw_paragraph(self, text: str):
        """
        Draws wrapped multi-paragraph text for rules/about pages.
        """
        text_area_width = 500
        start_x, start_y = 50, 100 # Starting coordinates for the text
        line_height = self.font_small.get_linesize() # Get the height of a single line
        paragraphs = text.split("\n")
        current_y = start_y
        for p in paragraphs:
            wrapped_lines = textwrap.wrap(p, width=int(text_area_width / (self.font_small.size("A")[0] * 0.63)))
            for line in wrapped_lines:
                text_surface = self.font_small.render(line, True, self.TEXT_DARK)
                self.screen.blit(text_surface, (start_x, current_y))
                current_y += line_height
            current_y += line_height//2


    # ---------- Transition animations ----------
        
    def _transition_to_game(self):
        """
        Plays UI transition animation into the board scene.
        """
        bpos = []
        for btn in self.buttons:
            label = self.font_btn.render(btn.label, True, (0,0,0))
            bpos.append((btn.rect.centerx - label.get_width()//2, btn.rect.centery - label.get_height()//2))

        # Animation: menu -> board
        transition_animator = app.animations.transition.MenuToBoardAnimator(screen=self.screen, bg_surface=self.bg,
                                                  get_board_points=self.display.GetPoints, title_text="Nine Men's Morris",
                                                  title_font=self.font_title, title_color=self.TEXT_DARK,
                                                  buttons = [btn.rect for btn in self.buttons], button_pos=bpos,
                                                  button_text=[btn.label for btn in self.buttons],
                                                  button_font=self.font_btn, panel_rect=self._get_panel_rect(),
                                                  line_color=(0,0,0), line_width=2, duration_ms=1000)
        
        # Animation: pieces appearing
        piece_animator = app.animations.pieces.PieceStashAnimator(screen=self.screen, bg_surface=self.bg, n_white=9, n_black=9,
                                            screen_size=SCREEN_SIZE, piece_size=PIECE_SIZE,
                                            draw_lines_fn=self.display.DrawLines, duration_ms=1000)
        
        transition_animator.play(clock=self.clock)
        piece_animator.play(clock=self.clock)


    # ---------- Input handling ----------

    def _update_hover(self, mouse_pos):
        for b in self.buttons:
            b.hover = b.rect.collidepoint(mouse_pos)

    def _index_from_mouse(self, mouse_pos) -> Optional[int]:
        for i, b in enumerate(self.buttons):
            if b.rect.collidepoint(mouse_pos):
                return i
        return None

    def _activate(self, idx: int):
        """
        Executes the selected button's callback.
        """
        if 0 <= idx < len(self.buttons):
            self.buttons[idx].callback()

    def _handle_key(self, key: int):
        """
        Handle a keyboard input.
        """
        for i, b in enumerate(self.buttons):
            if b.hotkey and key == b.hotkey:
                self._activate(i)
                return
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._activate(self.focus_idx)
        elif key in (pygame.K_UP, pygame.K_w):
            self.focus_idx = (self.focus_idx - 1) % len(self.buttons)
        elif key in (pygame.K_DOWN, pygame.K_s):
            self.focus_idx = (self.focus_idx + 1) % len(self.buttons)
        elif key == pygame.K_ESCAPE:
            if self.state == "difficulty":
                self._goto_side_selection()
            if self.state == "side selection":
                self._goto_main()
            else:
                self._quit()

    # ---------- Public loop ----------

    def run(self, fps: int = 60):
        """Run the menu loop. Returns when window is closed."""
        running = True
        while running:
            self.clock.tick(fps)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEMOTION:
                    self._update_hover(event.pos)
                    idx = self._index_from_mouse(event.pos)
                    if idx is not None:
                        self.focus_idx = idx
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    idx = self._index_from_mouse(pygame.mouse.get_pos())
                    if idx is not None:
                        self._activate(idx)
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)

            self._draw()

        pygame.quit()

