"""Centralized Tech Dark Mode visual identity for Papers Summary Shorts."""

import os
from PIL import ImageFont

# Canvas dimensions (YouTube Shorts 9:16)
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920

# Safe zones (avoiding YouTube Shorts top/bottom UI chrome)
HEADER_Y = 95
OVERLAY_TOP_Y = 365
OVERLAY_BAND_HEIGHT = 1080
SUBTITLE_ANCHOR_BOTTOM_Y = VIDEO_HEIGHT - 270
PROGRESS_BAR_HEIGHT = 8

# Tech Dark Mode Palette (Teal / Cyan + Warm Orange complementary accent)
COLOR_BG_TINT = (11, 18, 32)               # #0b1220
COLOR_GRADIENT = (8, 13, 24)               # #080d18
COLOR_CARD_DARK = (15, 23, 42, 238)        # #0f172a
COLOR_CARD_LIGHT = (255, 255, 255, 250)    # White card for scientific plots
COLOR_ACCENT_CYAN = (56, 189, 248, 255)    # #38bdf8
COLOR_BADGE_CYAN = (14, 165, 233, 235)     # #0ea5e9
COLOR_ACCENT_ORANGE = (249, 115, 22, 255)  # #f97316 (complementary warm orange)
COLOR_ACCENT_GOLD = COLOR_ACCENT_ORANGE    # Backward-compatible alias
COLOR_TEXT_PRIMARY = (248, 250, 252, 255)
COLOR_TEXT_MUTED = (148, 163, 184, 235)    # #94a3b8
COLOR_PROGRESS_TRACK = (30, 41, 59)
COLOR_PROGRESS_FILL = (56, 189, 248)
COLOR_SHADOW = (0, 0, 0, 180)
COLOR_STROKE = (8, 13, 24, 235)

# Font fallback stacks (macOS + Linux CI safe)
BOLD_FONTS = [
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
]
BLACK_FONTS = [
    '/System/Library/Fonts/Supplemental/Arial Black.ttf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
]


def load_font(size, heavy=False):
    candidates = BLACK_FONTS if heavy else BOLD_FONTS
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()
