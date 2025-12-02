"""
File: app/animations/transition.py
Gareth Smith, 2025

Generated using ChatGPT-4.

Purpose:
    Provides a smooth animated transition from the game's menu screen
    into the Nine Men's Morris game board.

    The animation:
      - Fades out menu text.
      - Morphs UI rectangles (panel + buttons) into the three nested squares
        of the Morris board.
      - Additional button edges morph into the four cross-connector lines.

Design Notes:
    - Uses cubic ease-in-out for smooth timing.
    - Interpolates line segments by directly lerping endpoints.
    - Separation of "segment mapping" (source → target) makes it easy to
      change menu layout without touching animation logic.
    - This file assumes your board point layout is:
        pts[0:8]   -> outer square corners
        pts[8:16]  -> middle square corners
        pts[16:24] -> inner square corners
"""


import pygame, time
from typing import List, Tuple, Callable

Point = Tuple[int, int]
RectT = pygame.Rect


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def _rect_edges(r: RectT) -> List[Tuple[Point, Point]]:
    """
    Returns the 4 edges of a pygame.Rect as line segments
    in clockwise order: top, right, bottom, left.
    Each segment is ((x1,y1),(x2,y2)).
    """
    return [
        ((r.left,  r.top),    (r.right, r.top)),     # top
        ((r.right, r.top),    (r.right, r.bottom)),  # right
        ((r.right, r.bottom), (r.left,  r.bottom)),  # bottom
        ((r.left,  r.bottom), (r.left,  r.top)),     # left
    ]


def _bbox_from_points(pts: List[Point]) -> RectT:
    """
    Computes a bounding rectangle from a list of (x,y) points.
    """
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return pygame.Rect(min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys))


def _lerp(a: float, b: float, t: float) -> float:
    """Standard linear interpolation."""
    return a + (b - a) * t


def _ease_in_out_cubic(t: float) -> float:
    """
    Smooth cubic ease in/out.
    t ∈ [0,1].
    """
    return 4*t*t*t if t < 0.5 else 1 - pow(-2*t + 2, 3)/2


def _split_line(points:Tuple[Point,Point], k=2) -> List[Tuple[Point,Point]]:
    """
    Splits a line segment into k equal sub-segments.
    Returns a list of segments [(p0,p1), (p1,p2), ...].
    """
    (x0, y0), (x1, y1) = points
    segs: List[Tuple[Point, Point]] = []
    for i in range(k):
        t0 = i / k
        t1 = (i + 1) / k
        p0 = (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0)
        p1 = (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)
        segs.append((p0, p1))
    return segs
        

# ---------------------------------------------------------------------------
# Animator Class
# ---------------------------------------------------------------------------

class MenuToBoardAnimator:
    """
    Smooth transition effect:
        Menu UI rectangles morph into the three concentric squares
        of the Nine Men's Morris board.

    Mapping:
      - panel_rect edges      → outer square edges
      - button[0] edges       → middle square edges
      - button[1] edges       → inner square edges
      - additional buttons    → four cross-line connectors (split evenly)

    Text (title + button labels) fades out entirely during the animation.
    """
    def __init__(
        self,
        screen: pygame.Surface,
        bg_surface: pygame.Surface,
        get_board_points: Callable[[], List[Point]],
        title_text: str,
        title_font: pygame.font.Font,
        title_color: Tuple[int,int,int],
        buttons: List[pygame.Rect],
        button_text: List[str],
        button_font: pygame.font.Font,
        button_pos: List[Point],
        panel_rect: pygame.Rect,
        line_color=(0,0,0),
        line_width=2,
        duration_ms=1000
    ):
        # Surfaces and geometry
        self.screen = screen
        self.bg = bg_surface
        self.get_board_points = get_board_points

        # Text resources
        self.title_text = title_text
        self.title_font = title_font
        self.title_color = title_color
        self.buttons = buttons
        self.button_text = button_text
        self.button_font = button_font
        self.button_pos = button_pos

        # Visual settings
        self.panel_rect = panel_rect
        self.line_color = line_color
        self.line_width = line_width
        self.duration = duration_ms

        # Target board rectangles from your GetPoints()
        pts = self.get_board_points()
        self.outer_rect  = _bbox_from_points(pts[0:8])
        self.middle_rect = _bbox_from_points(pts[8:16])
        self.inner_rect  = _bbox_from_points(pts[16:24])

        # Build board segments (targets)
        ocx, ocy = self.outer_rect.center
        icx, icy = self.inner_rect.center
        self.cross_targets: List[Tuple[Point, Point]] = [
            ((ocx, self.outer_rect.top),    (icx, self.inner_rect.top)),     # top connector
            ((self.outer_rect.right, ocy),  (self.inner_rect.right, icy)),   # right connector
            ((ocx, self.outer_rect.bottom), (icx, self.inner_rect.bottom)),  # bottom connector
            ((self.outer_rect.left,  ocy),  (self.inner_rect.left,  icy)),   # left connector
        ]

        # Segment maps (source -> target)
        self.seg_maps: List[List[Tuple[Point, Point, Point, Point]]] = []

        # 1) Panel -> outer square (4 segments)
        self._map_rect_to_rect(self.panel_rect, self.outer_rect)

        # 2) Button 0 -> middle square
        if len(self.buttons) >= 1:
            self._map_rect_to_rect(self.buttons[0], self.middle_rect)

        # 3) Button 1 -> inner square
        if len(self.buttons) >= 2:
            self._map_rect_to_rect(self.buttons[1], self.inner_rect)

        # 4) Remaining buttons -> four cross lines
        N_extra_buttons = len(self.buttons[2:])
        for ib in range(N_extra_buttons):
            b = self.buttons[2+ib]
            extra_edges: List[Tuple[Point, Point]] = _rect_edges(b)
            for k in range(4):
                src_seg = extra_edges[k]
                tgt_seg = _split_line(self.cross_targets[k],N_extra_buttons)[ib]
                self._map_seg_to_seg(src_seg, tgt_seg)

        # Title surface
        self.title_surface = self.title_font.render(self.title_text, True, self.title_color)
        W, _ = self.screen.get_size()
        self.title_pos = (W//2 - self.title_surface.get_width()//2, 32)

        # Button surfaces
        self.button_surfaces = []
        for i_button in range(len(button_text)):
            surf = self.button_font.render(self.button_text[i_button], True, self.title_color)
            W, _ = self.screen.get_size()
            self.button_surfaces.append(surf)


    # -----------------------------------------------------------------------
    # Mapping Helpers
    # -----------------------------------------------------------------------

    def _map_rect_to_rect(self, src_rect: RectT, tgt_rect: RectT):
        """
        Maps the four edges of src_rect to the four edges of tgt_rect.
        Each edge becomes one animated line segment.
        """
        src_edges = _rect_edges(src_rect)
        tgt_edges = _rect_edges(tgt_rect)
        group: List[Tuple[Point, Point, Point, Point]] = []
        for (s1, s2), (t1, t2) in zip(src_edges, tgt_edges):
            group.append((s1, s2, t1, t2))
        self.seg_maps.append(group)

    def _map_seg_to_seg(self, src: Tuple[Point, Point], tgt: Tuple[Point, Point]):
        """
        Maps one source segment to one target segment.
        (Used mainly for cross-connector lines.)
        """
        self.seg_maps.append([(src[0], src[1], tgt[0], tgt[1])])


    # -----------------------------------------------------------------------
    # Main Playback
    # -----------------------------------------------------------------------

    def play(self, clock: pygame.time.Clock, fps: int = 60):
        """
        Runs the animation.  
        Allows ESC to abort early.
        """
        start = time.perf_counter()
        done = False
        while not done:
            # Process events
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    done = True

            # Normalized animation progress
            t = (time.perf_counter() - start) * 1000.0
            p = min(1.0, t / self.duration)
            e = _ease_in_out_cubic(p)

            # Draw background
            self.screen.fill((255,255,255))
            self.screen.blit(self.bg, (0,0))

            # Draw interpolated line segments
            for group in self.seg_maps:
                for (s1, s2, t1, t2) in group:
                    x1 = int(_lerp(s1[0], t1[0], e)); y1 = int(_lerp(s1[1], t1[1], e))
                    x2 = int(_lerp(s2[0], t2[0], e)); y2 = int(_lerp(s2[1], t2[1], e))
                    pygame.draw.line(self.screen, self.line_color, (x1,y1), (x2,y2), self.line_width)

            # Fade title text
            ts = self.title_surface.copy()
            ts.set_alpha(int(255 * (1.0 - p)))
            self.screen.blit(ts, self.title_pos)

            # Fade button text
            for i_button in range(len(self.button_surfaces)):
                bs = self.button_surfaces[i_button].copy()
                bs.set_alpha(int(255 * (1.0 - p)))
                self.screen.blit(bs, self.button_pos[i_button])

            pygame.display.flip()
            clock.tick(fps)
            if p >= 1.0:
                done = True
