import json
import os
import re
import shutil
from dotenv import load_dotenv

# Mantém o cache do HuggingFace (Whisper + Kokoro-82M) no HD externo
load_dotenv()
os.environ.setdefault('HF_HOME', os.path.abspath('.cache/huggingface'))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from moviepy import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoClip,
)
from moviepy.video.fx import CrossFadeIn, CrossFadeOut

from src.theme import (
    COLOR_ACCENT_CYAN,
    COLOR_ACCENT_GOLD,
    COLOR_BADGE_CYAN,
    COLOR_BG_TINT,
    COLOR_CARD_DARK,
    COLOR_CARD_LIGHT,
    COLOR_GRADIENT,
    COLOR_PROGRESS_FILL,
    COLOR_PROGRESS_TRACK,
    COLOR_SHADOW,
    COLOR_STROKE,
    COLOR_TEXT_PRIMARY,
    HEADER_Y,
    OVERLAY_BAND_HEIGHT,
    OVERLAY_TOP_Y,
    PROGRESS_BAR_HEIGHT,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    load_font as _load_font,
)


def _wrap_text(draw, text, font, max_width):
    words = text.split()
    lines = []
    cur = ''
    for w in words:
        cand = f'{cur} {w}'.strip()
        if draw.textlength(cand, font=font) <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _slugify(text, max_len=48):
    slug = re.sub(r'[^a-z0-9]+', '-', (text or 'paper').lower()).strip('-')
    return (slug[:max_len].rstrip('-')) or 'paper'


def _build_output_paths(manifest, final_video=None):
    os.makedirs('output', exist_ok=True)
    if final_video:
        base, _ = os.path.splitext(final_video)
        return final_video, f'{base}_post.txt', f'{base}_thumb.png'

    arxiv_id = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(manifest.get('arxiv_id') or 'arxiv'))
    slug = _slugify(manifest.get('title', 'paper'))
    base = os.path.join('output', f'{arxiv_id}_{slug}')
    return f'{base}.mp4', f'{base}_post.txt', f'{base}_thumb.png'


def _write_post_metadata(post_path, storyboard, manifest):
    post_meta = storyboard.get('post_metadata') or {}
    yt_title = post_meta.get('youtube_title') or manifest.get('title', 'Research Paper Summary')
    yt_desc = post_meta.get('youtube_description') or ''
    hashtags = ' '.join(post_meta.get('hashtags') or ['#AI', '#arXiv', '#Shorts'])
    authors = ', '.join(manifest.get('authors') or [])

    lines = [
        f"TITLE:\n{yt_title}",
        '',
        'DESCRIPTION:',
        yt_desc,
        '',
        f"Paper: {manifest.get('title', '')} ({manifest.get('published_year', '')})",
    ]
    if authors:
        lines.append(f'Authors: {authors}')
    if manifest.get('url'):
        lines.append(f"arXiv: {manifest['url']}")
    lines.extend(['', hashtags])

    with open(post_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).strip() + '\n')
    return post_path


def _prepare_darkened_page(page_path):
    """Carrega página do PDF, amplia para permitir câmera deslizante e aplica tint escuro."""
    with Image.open(page_path) as raw:
        img = raw.convert('RGB')

    scale_w = 1320 / img.width
    scale_h = 2240 / img.height
    scale = max(scale_w, scale_h)
    new_w = max(VIDEO_WIDTH + 160, int(img.width * scale))
    new_h = max(VIDEO_HEIGHT + 280, int(img.height * scale))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    arr = np.asarray(img, dtype=np.float32)
    tint = np.array(COLOR_BG_TINT, dtype=np.float32)
    darkened = arr * 0.27 + tint * 0.73
    return np.clip(darkened, 0, 255).astype(np.uint8)


def _sample_pan_frame(bg_arr, local_t, duration, direction_idx):
    """Recorta um frame 1080x1920 com pan ease-in-out suave sobre a página pré-carregada."""
    h, w, _ = bg_arr.shape
    max_x = max(1, w - VIDEO_WIDTH)
    max_y = max(1, h - VIDEO_HEIGHT)

    pan_down = (direction_idx % 2 == 0)
    pan_right = ((direction_idx // 2) % 2 == 0)

    y_start, y_end = (0, max_y) if pan_down else (max_y, 0)
    x_margin = int(max_x * 0.15)
    x_start, x_end = (x_margin, max_x - x_margin) if pan_right else (max_x - x_margin, x_margin)

    p = min(1.0, max(0.0, local_t / max(0.05, float(duration))))
    eased = 0.5 - 0.5 * np.cos(np.pi * p)
    x = max(0, min(w - VIDEO_WIDTH, int(round(x_start + (x_end - x_start) * eased))))
    y = max(0, min(h - VIDEO_HEIGHT, int(round(y_start + (y_end - y_start) * eased))))
    return bg_arr[y:y + VIDEO_HEIGHT, x:x + VIDEO_WIDTH]


def _make_scrolling_page_clip(page_path, duration, direction_idx=0):
    """Cria clip individual de fundo com câmera deslizante suave sobre uma página."""
    bg_arr = _prepare_darkened_page(page_path)
    return VideoClip(
        lambda t: _sample_pan_frame(bg_arr, t, duration, direction_idx),
        duration=duration,
    )


def _make_background_track(scene_bg_specs, total_duration, crossfade_sec=0.25):
    """Cria trilha única de fundo com pan suave e crossfade NumPy apenas nas transições."""
    page_cache = {}
    for spec in scene_bg_specs:
        path = spec['page_path']
        if path not in page_cache:
            page_cache[path] = _prepare_darkened_page(path)

    def make_frame(t):
        # Localiza a cena correspondente ao instante t
        idx = len(scene_bg_specs) - 1
        for i, spec in enumerate(scene_bg_specs):
            if t < spec['end']:
                idx = i
                break

        cur = scene_bg_specs[idx]
        frame_a = _sample_pan_frame(
            page_cache[cur['page_path']],
            t - cur['start'],
            cur['end'] - cur['start'],
            cur['direction_idx'],
        )

        # Crossfade rápido apenas nos últimos `crossfade_sec` segundos antes da próxima cena
        if idx + 1 < len(scene_bg_specs) and crossfade_sec > 0:
            nxt = scene_bg_specs[idx + 1]
            fade_start = cur['end'] - crossfade_sec
            if t >= fade_start:
                alpha = min(1.0, max(0.0, (t - fade_start) / crossfade_sec))
                frame_b = _sample_pan_frame(
                    page_cache[nxt['page_path']],
                    max(0.0, t - fade_start),
                    nxt['end'] - nxt['start'],
                    nxt['direction_idx'],
                )
                blended = frame_a.astype(np.float32) * (1.0 - alpha) + frame_b.astype(np.float32) * alpha
                return blended.astype(np.uint8)

        return frame_a

    return VideoClip(make_frame, duration=total_duration)


def _render_top_gradient(height=380):
    """Faixa de degradê escuro no topo para legibilidade do header (~60% menos pixels que tela cheia)."""
    arr = np.zeros((height, VIDEO_WIDTH, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = COLOR_GRADIENT
    alpha = np.linspace(230, 0, height, dtype=np.float32)
    arr[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)[:, None]
    return arr


def _render_bottom_gradient(height=440):
    """Faixa de degradê escuro na base para legibilidade das legendas."""
    arr = np.zeros((height, VIDEO_WIDTH, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = COLOR_GRADIENT
    alpha = np.linspace(0, 232, height, dtype=np.float32)
    arr[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)[:, None]
    return arr


def _render_edge_gradients():
    """Compatibilidade: retorna imagem 1080x1920 combinando os gradientes de topo e base."""
    arr = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 4), dtype=np.uint8)
    top = _render_top_gradient(380)
    bot = _render_bottom_gradient(440)
    arr[:top.shape[0]] = top
    arr[VIDEO_HEIGHT - bot.shape[0]:] = bot
    return arr


def _render_header_overlay(paper_title, published_year):
    """Renderiza cabeçalho tech de alto impacto com banner glassmorphism, acento laranja e título bold."""
    badge_font = _load_font(24, heavy=True)
    title_size = 38 if len(paper_title) <= 58 else (34 if len(paper_title) <= 85 else 30)
    title_font = _load_font(title_size, heavy=True)

    card_w = 980
    pad_x = 38
    dummy = Image.new('RGBA', (1, 1))
    ddraw = ImageDraw.Draw(dummy)
    lines = _wrap_text(ddraw, paper_title, title_font, card_w - pad_x * 2)[:3]
    line_step = title_size + 11
    card_h = 84 + len(lines) * line_step + 24

    shadow_pad = 20
    canvas_h = max(260, card_h + shadow_pad * 2)
    canvas = Image.new('RGBA', (VIDEO_WIDTH, canvas_h), (0, 0, 0, 0))

    # Sombra projetada suave atrás do banner
    cx = (VIDEO_WIDTH - card_w) // 2
    cy = shadow_pad
    shadow = Image.new('RGBA', (VIDEO_WIDTH, canvas_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(cx, cy + 8), (cx + card_w, cy + card_h + 8)],
        radius=26,
        fill=(0, 0, 0, 175),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))
    canvas.alpha_composite(shadow, (0, 0))

    draw = ImageDraw.Draw(canvas)
    # Banner glassmorphism escuro com borda ciano discreta
    draw.rounded_rectangle(
        [(cx, cy), (cx + card_w, cy + card_h)],
        radius=24,
        fill=(15, 23, 42, 232),
        outline=(56, 189, 248, 170),
        width=3,
    )

    # Badge ARXIV • <ANO> em laranja vibrante
    badge_text = f'ARXIV • {published_year}' if published_year else 'ARXIV'
    bw = int(draw.textlength(badge_text, font=badge_font)) + 40
    bh = 38
    bx = (VIDEO_WIDTH - bw) // 2
    by = cy + 18
    draw.rounded_rectangle(
        [(bx, by), (bx + bw, by + bh)],
        radius=19,
        fill=COLOR_ACCENT_GOLD,
    )
    draw.text(
        (bx + 20, by + 5),
        badge_text,
        font=badge_font,
        fill=(15, 23, 42, 255),
    )

    # Título em fonte heavy branca com alta nitidez
    ty = by + bh + 18
    for line in lines:
        lw = int(draw.textlength(line, font=title_font))
        tx = (VIDEO_WIDTH - lw) // 2
        draw.text(
            (tx, ty),
            line,
            font=title_font,
            fill=(255, 255, 255, 255),
            stroke_width=2,
            stroke_fill=COLOR_STROKE,
        )
        ty += line_step

    return np.array(canvas)


ROLE_LABELS = {
    'hook': 'HOOK',
    'problem': 'PROBLEM',
    'gap': 'THE GAP',
    'method': 'METHOD',
    'architecture': 'METHOD',
    'result': 'RESULTS',
    'limitation': 'LIMITATION',
    'takeaway': 'TAKEAWAY',
}


def _format_role_tag(role):
    if not role:
        return ''
    return ROLE_LABELS.get(str(role).strip().lower(), str(role).strip().upper()[:14])


def _draw_role_pill(draw, role_tag, x, y, fill=(30, 41, 59, 235), text_color=COLOR_ACCENT_CYAN):
    if not role_tag:
        return 0
    pill_font = _load_font(20, heavy=True)
    pw = int(draw.textlength(role_tag, font=pill_font)) + 28
    ph = 32
    draw.rounded_rectangle([(x, y), (x + pw, y + ph)], radius=16, fill=fill, outline=text_color, width=2)
    draw.text((x + 14, y + 4), role_tag, font=pill_font, fill=text_color)
    return ph


def _render_figure_card(img_path, caption='', role=''):
    """Renderiza figura do paper dentro de um card arredondado com sombra, tag de seção e legenda."""
    with Image.open(img_path) as raw:
        if raw.mode in ('RGBA', 'LA') or (raw.mode == 'P' and 'transparency' in raw.info):
            rgba = raw.convert('RGBA')
            white_bg = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            fig = Image.alpha_composite(white_bg, rgba).convert('RGB')
        else:
            fig = raw.convert('RGB')

    max_w, max_h = 900, 780
    fig.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    role_tag = _format_role_tag(role)
    pad = 26
    top_bar_h = 46 if role_tag else 0
    caption_h = 64 if caption else 0
    card_w = max(fig.width + pad * 2, 360)
    card_h = fig.height + pad * 2 + top_bar_h + caption_h

    shadow_pad = 30
    total_w = card_w + shadow_pad * 2
    total_h = card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 12), (shadow_pad + card_w, shadow_pad + card_h + 12)],
        radius=28,
        fill=COLOR_SHADOW,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=24,
        fill=COLOR_CARD_LIGHT,
        outline=COLOR_ACCENT_CYAN,
        width=4,
    )
    if role_tag:
        _draw_role_pill(cdraw, role_tag, pad, 14, fill=(15, 23, 42, 235), text_color=COLOR_ACCENT_CYAN)

    fig_x = (card_w - fig.width) // 2
    card.paste(fig, (fig_x, pad + top_bar_h))

    if caption:
        cap_font = _load_font(30, heavy=False)
        cdraw.rounded_rectangle(
            [(0, card_h - caption_h), (card_w - 1, card_h - 1)],
            radius=20,
            fill=(15, 23, 42, 244),
        )
        cap_lines = _wrap_text(cdraw, caption, cap_font, card_w - 40)[:1]
        if cap_lines:
            lw = int(cdraw.textlength(cap_lines[0], font=cap_font))
            cdraw.text(
                ((card_w - lw) // 2, card_h - caption_h + 15),
                cap_lines[0],
                font=cap_font,
                fill=(226, 232, 240, 255),
            )

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


def _render_stat_card(stat_value, stat_label='', role=''):
    """Renderiza um card tipográfico de alto impacto para métricas/resultados."""
    val_font = _load_font(112, heavy=True)
    lbl_font = _load_font(38, heavy=False)
    role_tag = _format_role_tag(role)

    card_w, card_h = 900, 380 if role_tag else 350
    shadow_pad = 28
    total_w, total_h = card_w + shadow_pad * 2, card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 12), (shadow_pad + card_w, shadow_pad + card_h + 12)],
        radius=32,
        fill=COLOR_SHADOW,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=28,
        fill=COLOR_CARD_DARK,
        outline=COLOR_ACCENT_GOLD,
        width=5,
    )
    cdraw.rounded_rectangle(
        [(card_w // 2 - 90, 16), (card_w // 2 + 90, 24)],
        radius=4,
        fill=COLOR_ACCENT_GOLD,
    )

    val_y = 52
    if role_tag:
        pill_font = _load_font(20, heavy=True)
        pw = int(cdraw.textlength(role_tag, font=pill_font)) + 28
        _draw_role_pill(cdraw, role_tag, (card_w - pw) // 2, 36, fill=(30, 41, 59, 235), text_color=COLOR_ACCENT_CYAN)
        val_y = 82

    val_str = str(stat_value).strip()
    vw = int(cdraw.textlength(val_str, font=val_font))
    cdraw.text(
        ((card_w - vw) // 2, val_y),
        val_str,
        font=val_font,
        fill=COLOR_ACCENT_GOLD,
        stroke_width=4,
        stroke_fill=(0, 0, 0, 255),
    )

    if stat_label:
        lines = _wrap_text(cdraw, stat_label, lbl_font, card_w - 80)[:2]
        ly = val_y + 150
        for line in lines:
            lw = int(cdraw.textlength(line, font=lbl_font))
            cdraw.text(
                ((card_w - lw) // 2, ly),
                line,
                font=lbl_font,
                fill=COLOR_TEXT_PRIMARY,
            )
            ly += 48

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


def _parse_countup_stat(stat_value):
    """Extrai (prefix, target_float, decimals, suffix) para animar count-up de métricas."""
    text = str(stat_value or '').strip()
    m = re.match(r'^([^0-9-]*)(\d+(?:\.\d+)?)(.*)$', text)
    if not m:
        return None
    prefix, num_str, suffix = m.group(1), m.group(2), m.group(3)
    target = float(num_str)
    if target <= 0:
        return None
    decimals = len(num_str.split('.')[1]) if '.' in num_str else 0
    return prefix, target, decimals, suffix


def _make_animated_stat_clips(stat_value, stat_label, start, duration, role=''):
    """Anima count-up rápido (0 -> valor) nos primeiros 0.48s e mantém o card final nítido."""
    parsed = _parse_countup_stat(stat_value)
    final_arr = _render_stat_card(stat_value, stat_label=stat_label, role=role)
    if not parsed or duration < 0.8:
        return [_make_animated_overlay_clip(final_arr, start, duration)]

    prefix, target, decimals, suffix = parsed
    card_h, card_w, _ = final_arr.shape
    target_x = (VIDEO_WIDTH - card_w) // 2
    target_y = OVERLAY_TOP_Y + max(0, (OVERLAY_BAND_HEIGHT - card_h) // 2)

    countup_dur = min(0.48, duration * 0.35)
    steps = 12
    step_dur = countup_dur / steps
    clips = []

    for i in range(steps):
        p = (i + 1) / float(steps)
        eased = 1.0 - (1.0 - p) ** 3
        cur_val = target * eased
        formatted = f'{prefix}{cur_val:.{decimals}f}{suffix}' if decimals > 0 else f'{prefix}{int(round(cur_val))}{suffix}'
        arr = _render_stat_card(formatted, stat_label=stat_label, role=role)
        dy = int(round((1.0 - eased) * 55))
        clips.append(
            ImageClip(arr)
            .with_start(start + i * step_dur)
            .with_duration(step_dur)
            .with_position((target_x, target_y + dy))
        )

    hold_start = start + countup_dur
    hold_dur = max(0.2, duration - countup_dur)
    fade_out_dur = min(0.20, hold_dur * 0.25)
    hold_clip = ImageClip(final_arr).with_start(hold_start).with_duration(hold_dur).with_position((target_x, target_y))
    if fade_out_dur > 0.05:
        hold_clip = hold_clip.with_effects([CrossFadeOut(fade_out_dur)])
    clips.append(hold_clip)
    return clips


def _render_outro_card(paper_title, published_year, closing_line=''):
    """Renderiza card de encerramento limpo para a última cena (takeaway)."""
    title_font = _load_font(36, heavy=True)
    sub_font = _load_font(30, heavy=False)
    cta_font = _load_font(28, heavy=True)

    card_w = 900
    pad_x = 46
    dummy = Image.new('RGBA', (1, 1))
    ddraw = ImageDraw.Draw(dummy)
    headline = (closing_line or paper_title).strip()
    h_lines = _wrap_text(ddraw, headline, title_font, card_w - pad_x * 2)[:3]
    card_h = 150 + len(h_lines) * 48 + 90

    shadow_pad = 28
    total_w, total_h = card_w + shadow_pad * 2, card_h + shadow_pad * 2
    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 12), (shadow_pad + card_w, shadow_pad + card_h + 12)],
        radius=30,
        fill=COLOR_SHADOW,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=26,
        fill=COLOR_CARD_DARK,
        outline=COLOR_ACCENT_GOLD,
        width=4,
    )
    cdraw.rounded_rectangle([(card_w // 2 - 90, 16), (card_w // 2 + 90, 24)], radius=4, fill=COLOR_ACCENT_GOLD)

    tag = f'FULL PAPER • ARXIV {published_year}' if published_year else 'FULL PAPER • ARXIV'
    pill_font = _load_font(20, heavy=True)
    pw = int(cdraw.textlength(tag, font=pill_font)) + 28
    _draw_role_pill(cdraw, tag, (card_w - pw) // 2, 42, fill=(30, 41, 59, 235), text_color=COLOR_ACCENT_GOLD)

    y = 104
    for line in h_lines:
        lw = int(cdraw.textlength(line, font=title_font))
        cdraw.text(((card_w - lw) // 2, y), line, font=title_font, fill=COLOR_TEXT_PRIMARY)
        y += 48

    cta = 'Link to the full paper in description'
    cw = int(cdraw.textlength(cta, font=cta_font)) + 44
    cx = (card_w - cw) // 2
    cy = card_h - 74
    cdraw.rounded_rectangle([(cx, cy), (cx + cw, cy + 48)], radius=24, fill=(14, 165, 233, 45), outline=COLOR_ACCENT_CYAN, width=2)
    cdraw.text((cx + 22, cy + 9), cta, font=cta_font, fill=COLOR_ACCENT_CYAN)

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


def _render_concept_card(title, bullets, visible_count=None, role=''):
    """Renderiza card escuro tech com barra de acento, tag de seção e suporte a bullets progressivos."""
    title_font = _load_font(42, heavy=True)
    bullet_font = _load_font(34, heavy=False)
    role_tag = _format_role_tag(role)

    bullets = bullets[:3]
    if visible_count is None:
        visible_count = len(bullets)
    visible_count = max(1, min(len(bullets), visible_count))

    card_w = 900
    pad_x = 46
    pad_y = 40
    role_h = 40 if role_tag else 0

    dummy = Image.new('RGBA', (1, 1))
    ddraw = ImageDraw.Draw(dummy)
    wrapped_bullets = [_wrap_text(ddraw, b, bullet_font, card_w - pad_x * 2 - 48)[:2] for b in bullets]
    bullet_block_h = sum(len(lines) * 44 + 22 for lines in wrapped_bullets)
    card_h = max(300, pad_y * 2 + role_h + 76 + bullet_block_h)

    shadow_pad = 28
    total_w, total_h = card_w + shadow_pad * 2, card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 12), (shadow_pad + card_w, shadow_pad + card_h + 12)],
        radius=30,
        fill=COLOR_SHADOW,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=26,
        fill=COLOR_CARD_DARK,
        outline=COLOR_ACCENT_CYAN,
        width=4,
    )
    cdraw.rounded_rectangle(
        [(pad_x, 18), (pad_x + 120, 26)],
        radius=4,
        fill=COLOR_ACCENT_CYAN,
    )
    if role_tag:
        _draw_role_pill(cdraw, role_tag, pad_x, 38, fill=(30, 41, 59, 235), text_color=COLOR_ACCENT_CYAN)

    title_y = pad_y + role_h + 4
    title_lines = _wrap_text(cdraw, title, title_font, card_w - pad_x * 2)[:1]
    if title_lines:
        cdraw.text((pad_x, title_y), title_lines[0], font=title_font, fill=COLOR_ACCENT_CYAN)

    y = title_y + 70
    for b_idx, lines in enumerate(wrapped_bullets):
        if b_idx < visible_count:
            is_newest = (b_idx == visible_count - 1)
            dot_color = COLOR_ACCENT_GOLD if is_newest else COLOR_ACCENT_CYAN
            txt_color = COLOR_TEXT_PRIMARY if is_newest else (203, 213, 225, 240)
            cdraw.ellipse([(pad_x + 4, y + 12), (pad_x + 18, y + 26)], fill=dot_color)
            for line in lines:
                cdraw.text((pad_x + 40, y), line, font=bullet_font, fill=txt_color)
                y += 44
        else:
            y += len(lines) * 44
        y += 20

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


_STOPWORDS = {
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'over', 'under',
    'are', 'was', 'were', 'has', 'have', 'had', 'not', 'but', 'can', 'will',
    'they', 'their', 'them', 'when', 'where', 'what', 'which', 'how', 'why',
    'our', 'its', 'more', 'most', 'very', 'than', 'then', 'only', 'also',
}


def _compute_bullet_reveal_times(bullets, start, duration, scene_words=None):
    """Calcula timestamps reais de entrada para cada bullet usando palavras faladas na cena."""
    n = len(bullets)
    if n <= 1:
        return [start]

    end = start + duration
    reveal_times = [start]
    words = [w for w in (scene_words or []) if start - 0.15 <= w['start'] <= end]

    # Identifica inícios de frase na cena (para fallback natural caso não haja match exato)
    sentence_starts = []
    for i, w in enumerate(words):
        if i == 0:
            sentence_starts.append(w['start'])
        elif re.search(r'[.?!;:]$', words[i - 1]['word']):
            sentence_starts.append(w['start'])

    min_gap = min(1.0, duration / (n * 2.2))

    for b_idx in range(1, n):
        prev_t = reveal_times[-1]
        remaining_bullets = n - b_idx
        max_allowed = end - max(0.8, remaining_bullets * 0.7)

        # 1. Tenta casar palavras-chave do bullet na transcrição da cena
        tokens = [
            tok for tok in re.findall(r'[a-z0-9]+', bullets[b_idx].lower())
            if len(tok) >= 4 and tok not in _STOPWORDS
        ]
        matched_t = None
        if tokens and words:
            for w in words:
                if w['start'] < prev_t + min_gap or w['start'] > max_allowed:
                    continue
                w_norm = re.sub(r'[^a-z0-9]+', '', w['word'].lower())
                if any(w_norm.startswith(tok[:5]) or tok.startswith(w_norm[:5]) for tok in tokens if len(w_norm) >= 4):
                    matched_t = max(prev_t + min_gap, w['start'] - 0.15)
                    break

        # 2. Fallback: alinha no próximo início de frase dentro da janela válida
        if matched_t is None and sentence_starts:
            for st in sentence_starts:
                if prev_t + min_gap <= st <= max_allowed:
                    matched_t = st
                    break

        # 3. Fallback final: distribui proporcionalmente no tempo restante
        if matched_t is None:
            matched_t = prev_t + (end - prev_t) / (remaining_bullets + 1)

        reveal_times.append(min(max_allowed, max(prev_t + 0.4, matched_t)))

    return reveal_times


def _make_progressive_concept_clips(title, bullets, start, duration, scene_words=None, role=''):
    """Cria sequência de clips revelando os bullets do concept_card sincronizados com a fala."""
    bullets = bullets[:3]
    n = max(1, len(bullets))
    reveal_times = _compute_bullet_reveal_times(bullets, start, duration, scene_words=scene_words)

    sample = _render_concept_card(title, bullets, visible_count=n, role=role)
    card_h, card_w, _ = sample.shape
    target_x = (VIDEO_WIDTH - card_w) // 2
    target_y = OVERLAY_TOP_Y + max(0, (OVERLAY_BAND_HEIGHT - card_h) // 2)

    first_dur = (reveal_times[1] - reveal_times[0]) if n > 1 else duration
    last_dur = (start + duration) - reveal_times[-1]
    enter_dur = min(0.32, first_dur * 0.4)
    fade_out_dur = min(0.20, last_dur * 0.3)

    clips = []
    for idx in range(n):
        seg_start = reveal_times[idx]
        seg_end = reveal_times[idx + 1] if idx + 1 < n else (start + duration)
        seg_dur = max(0.15, seg_end - seg_start)
        arr = _render_concept_card(title, bullets, visible_count=idx + 1, role=role)

        if idx == 0:
            def pos_fn(t, _ed=enter_dur, _tx=target_x, _ty=target_y):
                if t < _ed and _ed > 0:
                    p = t / _ed
                    ease_out = 1.0 - (1.0 - p) ** 3
                    return (_tx, _ty + int(round((1.0 - ease_out) * 85)))
                return (_tx, _ty)

            clip = ImageClip(arr).with_start(seg_start).with_duration(seg_dur).with_position(pos_fn)
            effects = [CrossFadeIn(enter_dur)] if enter_dur > 0.05 else []
            if n == 1 and fade_out_dur > 0.05:
                effects.append(CrossFadeOut(fade_out_dur))
            if effects:
                clip = clip.with_effects(effects)
        else:
            clip = ImageClip(arr).with_start(seg_start).with_duration(seg_dur).with_position((target_x, target_y))
            if idx == n - 1 and fade_out_dur > 0.05:
                clip = clip.with_effects([CrossFadeOut(fade_out_dur)])
        clips.append(clip)

    return clips


def _make_progress_bar_clip(duration, bar_height=PROGRESS_BAR_HEIGHT):
    """Cria uma barra de progresso fina no topo da tela avançando de 0% a 100%."""
    dur = max(0.05, float(duration))

    def make_frame(t):
        bar = np.zeros((bar_height, VIDEO_WIDTH, 3), dtype=np.uint8)
        bar[:, :] = COLOR_PROGRESS_TRACK
        fill_w = int(round(VIDEO_WIDTH * min(1.0, max(0.0, t / dur))))
        if fill_w > 0:
            bar[:, :fill_w] = COLOR_PROGRESS_FILL
        return bar

    return VideoClip(make_frame, duration=duration).with_position((0, 0))


def _make_animated_overlay_clip(card_arr, start, duration):
    """Anima entrada suave (slide-up + fade-in) e saída (fade-out) do card no centro da tela."""
    card_h, card_w, _ = card_arr.shape
    target_x = (VIDEO_WIDTH - card_w) // 2
    target_y = OVERLAY_TOP_Y + max(0, (OVERLAY_BAND_HEIGHT - card_h) // 2)

    enter_dur = min(0.32, duration * 0.25)
    fade_out_dur = min(0.20, duration * 0.2)

    def pos_fn(t):
        if t < enter_dur and enter_dur > 0:
            p = t / enter_dur
            ease_out = 1.0 - (1.0 - p) ** 3
            dy = int(round((1.0 - ease_out) * 90))
            return (target_x, target_y + dy)
        return (target_x, target_y)

    clip = (
        ImageClip(card_arr)
        .with_start(start)
        .with_duration(duration)
        .with_position(pos_fn)
    )
    effects = []
    if enter_dur > 0.05:
        effects.append(CrossFadeIn(enter_dur))
    if fade_out_dur > 0.05:
        effects.append(CrossFadeOut(fade_out_dur))
    if effects:
        clip = clip.with_effects(effects)
    return clip


def _render_and_save_thumbnail(thumb_path, storyboard, manifest):
    """Gera thumbnail vertical 1080x1920 para capa do YouTube Short no padrão Tech Dark Mode."""
    pages = manifest.get('pages', [])
    if pages and os.path.exists(pages[0]):
        bg = _prepare_darkened_page(pages[0])[:VIDEO_HEIGHT, :VIDEO_WIDTH]
        canvas = Image.fromarray(bg).convert('RGBA')
    else:
        canvas = Image.new('RGBA', (VIDEO_WIDTH, VIDEO_HEIGHT), (*COLOR_BG_TINT, 255))

    # Gradientes topo e base
    top_grad = Image.fromarray(_render_top_gradient(460))
    bot_grad = Image.fromarray(_render_bottom_gradient(520))
    canvas.alpha_composite(top_grad, (0, 0))
    canvas.alpha_composite(bot_grad, (0, VIDEO_HEIGHT - bot_grad.height))

    # Reutiliza o mesmo banner tech de alto impacto no topo da thumbnail
    year = manifest.get('published_year', storyboard.get('published_year', ''))
    title = manifest.get('title', storyboard.get('paper_title', 'Research Paper'))
    header_img = Image.fromarray(_render_header_overlay(title, year))
    canvas.alpha_composite(header_img, (0, 95))
    ty = 95 + header_img.height
    draw = ImageDraw.Draw(canvas)

    # Escolhe a melhor figura usada no storyboard (ou primeira disponível)
    figures = {fig['index']: fig['path'] for fig in manifest.get('figures', [])}
    chosen_fig = None
    chosen_stat = None
    for s in storyboard.get('scenes', []):
        ov = s.get('overlay') or {}
        if chosen_fig is None and ov.get('type') == 'figure':
            p = figures.get(ov.get('fig_index'))
            if p and os.path.exists(p):
                chosen_fig = (p, ov.get('caption', ''))
        if chosen_stat is None and ov.get('type') == 'stat_callout' and ov.get('stat_value'):
            chosen_stat = (ov['stat_value'], ov.get('stat_label', ''))

    if chosen_fig is None and manifest.get('figures'):
        first_p = manifest['figures'][0]['path']
        if os.path.exists(first_p):
            chosen_fig = (first_p, '')

    if chosen_fig is not None:
        fig_card = Image.fromarray(_render_figure_card(chosen_fig[0], caption=chosen_fig[1]))
        fx = (VIDEO_WIDTH - fig_card.width) // 2
        fy = max(ty + 30, 560)
        canvas.alpha_composite(fig_card, (fx, min(fy, VIDEO_HEIGHT - fig_card.height - 260)))

    # Destaque da métrica principal na área inferior da capa (2 linhas limpas, nunca corta texto)
    if chosen_stat is not None:
        val_font = _load_font(54, heavy=True)
        lbl_font = _load_font(32, heavy=False)
        val_txt = str(chosen_stat[0]).strip()
        lbl_txt = str(chosen_stat[1]).strip()
        lbl_lines = _wrap_text(draw, lbl_txt, lbl_font, VIDEO_WIDTH - 180)[:2] if lbl_txt else []

        sw = VIDEO_WIDTH - 120
        sh = 104 + len(lbl_lines) * 38
        sx = (VIDEO_WIDTH - sw) // 2
        sy = VIDEO_HEIGHT - sh - 120
        draw.rounded_rectangle(
            [(sx, sy), (sx + sw, sy + sh)],
            radius=26,
            fill=COLOR_CARD_DARK,
            outline=COLOR_ACCENT_GOLD,
            width=5,
        )
        vw = int(draw.textlength(val_txt, font=val_font))
        draw.text(((VIDEO_WIDTH - vw) // 2, sy + 18), val_txt, font=val_font, fill=COLOR_ACCENT_GOLD)
        ly = sy + 84
        for line in lbl_lines:
            lw = int(draw.textlength(line, font=lbl_font))
            draw.text(((VIDEO_WIDTH - lw) // 2, ly), line, font=lbl_font, fill=COLOR_TEXT_PRIMARY)
            ly += 38

    canvas.convert('RGB').save(thumb_path, quality=95)
    return thumb_path


def build_final_video(
    storyboard_path='workspace/storyboard.json',
    manifest_path='workspace/assets_manifest.json',
    final_video=None,
    voice='am_michael',
    speed=1.22,
    bgm='auto',
    enable_sfx=True,
    cleanup=True,
):
    from src.tts_kokoro import synthesize_storyboard
    from src.subtitles import build_dynamic_subtitles
    from src.audio_post import mix_final_audio

    with open(storyboard_path, 'r', encoding='utf-8') as f:
        storyboard = json.load(f)
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    out_mp4, out_post, out_thumb = _build_output_paths(manifest, final_video=final_video)
    os.makedirs(os.path.dirname(out_mp4) or '.', exist_ok=True)

    pages = manifest.get('pages', [])
    figures = {fig['index']: fig['path'] for fig in manifest.get('figures', [])}
    if not pages:
        raise FileNotFoundError('Nenhuma página renderizada encontrada em workspace/pages/.')

    # 1. Síntese de voz local por cena com Kokoro-82M (MLX)
    raw_audio_path, scene_timeline, total_duration = synthesize_storyboard(
        storyboard=storyboard,
        voice=voice,
        speed=speed,
    )

    # 2. Legendas dinâmicas palavra-a-palavra com ênfase (retorna também words para sincronia de bullets)
    subtitle_clips, transcribed_words = build_dynamic_subtitles(
        audio_path=raw_audio_path,
        scene_timeline=scene_timeline,
        total_duration=total_duration,
        return_words=True,
    )

    # 3. Trilha de fundo otimizada (pan suave + crossfade NumPy) + overlays animados sincronizados
    scene_bg_specs = []
    overlay_clips = []
    overlay_entry_times = []
    bullet_reveal_times = []
    transition_times = []
    scenes_by_id = {s['id']: s for s in storyboard['scenes']}

    for idx, entry in enumerate(scene_timeline):
        scene = scenes_by_id[entry['scene_id']]
        seg_start = entry['start']
        seg_end = scene_timeline[idx + 1]['start'] if idx + 1 < len(scene_timeline) else total_duration

        page_idx = min(max(0, scene.get('bg_page', 0)), len(pages) - 1)
        scene_bg_specs.append({
            'page_path': pages[page_idx],
            'start': seg_start,
            'end': max(seg_start + 0.2, seg_end),
            'direction_idx': idx,
        })
        if idx > 0:
            transition_times.append(max(0.0, seg_start - 0.15))

        ov = scene.get('overlay') or {'type': 'none'}
        ov_type = ov.get('type', 'none')
        ov_dur = max(0.3, entry['end'] - entry['start'])
        role = scene.get('role', '')
        is_last_scene = (idx == len(scene_timeline) - 1)

        if ov_type == 'figure':
            fig_path = figures.get(ov.get('fig_index'))
            if fig_path and os.path.exists(fig_path):
                card_arr = _render_figure_card(fig_path, caption=ov.get('caption', ''), role=role)
                overlay_clips.append(_make_animated_overlay_clip(card_arr, seg_start, ov_dur))
                overlay_entry_times.append(seg_start)
        elif ov_type == 'stat_callout' and ov.get('stat_value'):
            stat_clips = _make_animated_stat_clips(
                ov['stat_value'], ov.get('stat_label', ''), seg_start, ov_dur, role=role
            )
            overlay_clips.extend(stat_clips)
            overlay_entry_times.append(seg_start)
        elif ov_type == 'concept_card' and ov.get('title') and ov.get('bullets'):
            scene_words = [
                w for w in transcribed_words
                if entry['start'] - 0.15 <= w['start'] <= entry['end'] + 0.15
            ]
            rev_times = _compute_bullet_reveal_times(ov['bullets'][:3], seg_start, ov_dur, scene_words=scene_words)
            prog_clips = _make_progressive_concept_clips(
                ov['title'], ov['bullets'], seg_start, ov_dur, scene_words=scene_words, role=role
            )
            overlay_clips.extend(prog_clips)
            overlay_entry_times.append(seg_start)
            bullet_reveal_times.extend(rev_times[1:])
        elif is_last_scene and ov_type == 'none':
            # Card de encerramento limpo na última cena (takeaway)
            narration_sentences = [s.strip() for s in re.split(r'(?<=[.?!])\s+', scene.get('narration', '')) if s.strip()]
            closing_line = narration_sentences[-1] if narration_sentences else ''
            outro_arr = _render_outro_card(
                manifest.get('title', storyboard.get('paper_title', 'Research Paper')),
                manifest.get('published_year', storyboard.get('published_year', '')),
                closing_line=closing_line,
            )
            overlay_clips.append(_make_animated_overlay_clip(outro_arr, seg_start, ov_dur))
            overlay_entry_times.append(seg_start)

    bg_track = _make_background_track(scene_bg_specs, total_duration=total_duration, crossfade_sec=0.25)

    # 4. Pós-processamento de áudio (estúdio -14 LUFS + BGM sutil + swooshes nos cards/transições + pops nos bullets)
    mixed_audio_path = mix_final_audio(
        voice_wav=raw_audio_path,
        out_wav='workspace/audio_mixed.wav',
        overlay_times=overlay_entry_times,
        bullet_times=bullet_reveal_times,
        transition_times=transition_times,
        bgm_option=bgm,
        enable_sfx=enable_sfx,
    )

    # 5. Gradientes otimizados em faixas (topo/base), cabeçalho fiel ao paper e barra de progresso
    top_grad_arr = _render_top_gradient(380)
    bot_grad_arr = _render_bottom_gradient(440)
    top_grad_clip = ImageClip(top_grad_arr).with_duration(total_duration).with_position((0, 0))
    bot_grad_clip = (
        ImageClip(bot_grad_arr)
        .with_duration(total_duration)
        .with_position((0, VIDEO_HEIGHT - bot_grad_arr.shape[0]))
    )

    header_arr = _render_header_overlay(
        manifest.get('title', storyboard.get('paper_title', 'Research Paper')),
        manifest.get('published_year', storyboard.get('published_year')),
    )
    header_clip = (
        ImageClip(header_arr)
        .with_duration(total_duration)
        .with_position(('center', HEADER_Y))
    )
    progress_clip = _make_progress_bar_clip(total_duration)

    audio = AudioFileClip(mixed_audio_path)
    final_clip = CompositeVideoClip(
        [bg_track, top_grad_clip, bot_grad_clip, header_clip, *overlay_clips, *subtitle_clips, progress_clip],
        size=(VIDEO_WIDTH, VIDEO_HEIGHT),
    ).with_audio(audio)

    try:
        try:
            final_clip.write_videofile(
                out_mp4,
                fps=30,
                codec='h264_videotoolbox',
                audio_codec='aac',
                ffmpeg_params=['-b:v', '5000k', '-pix_fmt', 'yuv420p'],
            )
        except Exception:
            final_clip.write_videofile(
                out_mp4,
                fps=30,
                codec='libx264',
                audio_codec='aac',
                ffmpeg_params=['-b:v', '5000k', '-pix_fmt', 'yuv420p'],
            )
    finally:
        final_clip.close()
        audio.close()

    _write_post_metadata(out_post, storyboard, manifest)
    _render_and_save_thumbnail(out_thumb, storyboard, manifest)

    # Exporta o relatório de fact-checking em Markdown se existir
    report_path = 'workspace/fact_check_report.json'
    out_fc = None
    if os.path.exists(report_path):
        from src.fact_check import export_factcheck_markdown
        base_out, _ = os.path.splitext(out_mp4)
        out_fc = f'{base_out}_factcheck.md'
        export_factcheck_markdown(report_path, out_fc)

    # Marca o paper como 'ready' no banco de histórico SQLite
    try:
        from src.history_db import HistoryDB
        HistoryDB().update_status(
            arxiv_id=manifest.get('arxiv_id'),
            title=manifest.get('title'),
            status='ready',
            output_video=out_mp4,
        )
    except Exception:
        pass

    if cleanup:
        shutil.rmtree('workspace', ignore_errors=True)
        os.makedirs('workspace/images', exist_ok=True)
        os.makedirs('workspace/pages', exist_ok=True)

    print(f'Vídeo v4.0 pronto em: {out_mp4} ({total_duration:.1f}s)')
    print(f'Thumbnail Shorts salva em: {out_thumb}')
    print(f'Metadados para postagem salvos em: {out_post}')
    if out_fc:
        print(f'Relatório de fact-checking salvo em: {out_fc}')
    return out_mp4


if __name__ == '__main__':
    build_final_video()

