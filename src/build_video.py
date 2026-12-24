import json
import os
import shutil
from dotenv import load_dotenv

# Mantém o cache do HuggingFace (Whisper + Kokoro-82M) no HD externo
load_dotenv()
os.environ.setdefault('HF_HOME', os.path.abspath('.cache/huggingface'))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from moviepy import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoClip,
    concatenate_videoclips,
)
from moviepy.video.fx import CrossFadeIn, CrossFadeOut

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920

BOLD_FONTS = [
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
]
BLACK_FONTS = [
    '/System/Library/Fonts/Supplemental/Arial Black.ttf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
]


def _load_font(size, heavy=False):
    candidates = BLACK_FONTS if heavy else BOLD_FONTS
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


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

    # Aplica tint escuro azul-marinho para manter o documento visível sem brigar com overlays/legendas
    arr = np.asarray(img, dtype=np.float32)
    tint = np.array([11.0, 18.0, 32.0], dtype=np.float32)
    darkened = arr * 0.27 + tint * 0.73
    return np.clip(darkened, 0, 255).astype(np.uint8)


def _make_scrolling_page_clip(page_path, duration, direction_idx=0):
    """Cria clip de fundo com câmera deslizante suave sobre a página do paper."""
    bg_arr = _prepare_darkened_page(page_path)
    h, w, _ = bg_arr.shape
    max_x = max(1, w - VIDEO_WIDTH)
    max_y = max(1, h - VIDEO_HEIGHT)

    # Alterna direção do pan entre cenas para manter ritmo visual orgânico
    pan_down = (direction_idx % 2 == 0)
    pan_right = ((direction_idx // 2) % 2 == 0)

    y_start, y_end = (0, max_y) if pan_down else (max_y, 0)
    x_margin = int(max_x * 0.15)
    x_start, x_end = (x_margin, max_x - x_margin) if pan_right else (max_x - x_margin, x_margin)

    dur = max(0.05, float(duration))

    def make_frame(t):
        p = min(1.0, max(0.0, t / dur))
        # Ease-in-out suave
        eased = 0.5 - 0.5 * np.cos(np.pi * p)
        x = int(round(x_start + (x_end - x_start) * eased))
        y = int(round(y_start + (y_end - y_start) * eased))
        x = max(0, min(w - VIDEO_WIDTH, x))
        y = max(0, min(h - VIDEO_HEIGHT, y))
        return bg_arr[y:y + VIDEO_HEIGHT, x:x + VIDEO_WIDTH]

    return VideoClip(make_frame, duration=duration)


def _render_header_overlay(short_title, category_badge):
    """Renderiza cabeçalho fixo discreto com badge arXiv e título curto do paper."""
    badge_font = _load_font(28, heavy=True)
    title_font = _load_font(38, heavy=False)

    canvas = Image.new('RGBA', (VIDEO_WIDTH, 220), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Badge no topo central
    badge_text = (category_badge or 'arXiv • cs.AI').strip()
    bw = int(draw.textlength(badge_text, font=badge_font)) + 44
    bh = 48
    bx = (VIDEO_WIDTH - bw) // 2
    by = 12
    draw.rounded_rectangle(
        [(bx, by), (bx + bw, by + bh)],
        radius=24,
        fill=(14, 165, 233, 225),
    )
    draw.text(
        (bx + 22, by + 8),
        badge_text,
        font=badge_font,
        fill=(255, 255, 255, 255),
    )

    # Título curto logo abaixo
    lines = _wrap_text(draw, short_title, title_font, VIDEO_WIDTH - 120)[:2]
    ty = by + bh + 16
    for line in lines:
        lw = int(draw.textlength(line, font=title_font))
        tx = (VIDEO_WIDTH - lw) // 2
        draw.text(
            (tx, ty),
            line,
            font=title_font,
            fill=(248, 250, 252, 245),
            stroke_width=3,
            stroke_fill=(10, 15, 28, 230),
        )
        ty += 48

    return np.array(canvas)


def _render_figure_card(img_path, caption=''):
    """Renderiza figura do paper dentro de um card arredondado com sombra e legenda."""
    with Image.open(img_path) as raw:
        if raw.mode in ('RGBA', 'LA') or (raw.mode == 'P' and 'transparency' in raw.info):
            rgba = raw.convert('RGBA')
            white_bg = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            fig = Image.alpha_composite(white_bg, rgba).convert('RGB')
        else:
            fig = raw.convert('RGB')

    max_w, max_h = 900, 820
    fig.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    pad = 26
    caption_h = 64 if caption else 0
    card_w = fig.width + pad * 2
    card_h = fig.height + pad * 2 + caption_h

    shadow_pad = 30
    total_w = card_w + shadow_pad * 2
    total_h = card_h + shadow_pad * 2

    # Sombra projetada suave
    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 10), (shadow_pad + card_w, shadow_pad + card_h + 10)],
        radius=28,
        fill=(0, 0, 0, 170),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))

    # Card branco para destacar gráficos científicos
    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=24,
        fill=(255, 255, 255, 250),
        outline=(56, 189, 248, 210),
        width=4,
    )
    card.paste(fig, (pad, pad))

    if caption:
        cap_font = _load_font(30, heavy=False)
        cdraw.rounded_rectangle(
            [(0, card_h - caption_h), (card_w - 1, card_h - 1)],
            radius=20,
            fill=(15, 23, 42, 240),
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


def _render_stat_card(stat_value, stat_label=''):
    """Renderiza um card tipográfico de alto impacto para métricas/resultados."""
    val_font = _load_font(112, heavy=True)
    lbl_font = _load_font(38, heavy=False)

    card_w, card_h = 900, 340
    shadow_pad = 28
    total_w, total_h = card_w + shadow_pad * 2, card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 10), (shadow_pad + card_w, shadow_pad + card_h + 10)],
        radius=32,
        fill=(0, 0, 0, 185),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=28,
        fill=(15, 23, 42, 238),
        outline=(250, 204, 21, 245),
        width=5,
    )

    val_str = str(stat_value).strip()
    vw = int(cdraw.textlength(val_str, font=val_font))
    cdraw.text(
        ((card_w - vw) // 2, 48),
        val_str,
        font=val_font,
        fill=(250, 204, 21, 255),
        stroke_width=4,
        stroke_fill=(0, 0, 0, 255),
    )

    if stat_label:
        lines = _wrap_text(cdraw, stat_label, lbl_font, card_w - 80)[:2]
        ly = 198
        for line in lines:
            lw = int(cdraw.textlength(line, font=lbl_font))
            cdraw.text(
                ((card_w - lw) // 2, ly),
                line,
                font=lbl_font,
                fill=(241, 245, 249, 255),
            )
            ly += 48

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


def _make_animated_overlay_clip(card_arr, start, duration):
    """Anima entrada suave (slide-up + fade-in) e saída (fade-out) do card no centro da tela."""
    card_h, card_w, _ = card_arr.shape
    target_x = (VIDEO_WIDTH - card_w) // 2
    # Centraliza na faixa nobre entre cabeçalho (~320px) e legendas (~1480px)
    target_y = 330 + max(0, (1120 - card_h) // 2)

    enter_dur = min(0.35, duration * 0.25)
    fade_out_dur = min(0.22, duration * 0.2)

    def pos_fn(t):
        if t < enter_dur and enter_dur > 0:
            p = t / enter_dur
            ease_out = 1.0 - (1.0 - p) ** 3
            dy = int(round((1.0 - ease_out) * 95))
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


def build_final_video(
    storyboard_path='workspace/storyboard.json',
    manifest_path='workspace/assets_manifest.json',
    final_video='output/short_final.mp4',
    voice='am_michael',
    speed=1.0,
    cleanup=True,
):
    from src.tts_kokoro import synthesize_storyboard
    from src.subtitles import build_dynamic_subtitles

    os.makedirs(os.path.dirname(final_video) or '.', exist_ok=True)

    with open(storyboard_path, 'r', encoding='utf-8') as f:
        storyboard = json.load(f)
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    pages = manifest.get('pages', [])
    figures = {fig['index']: fig['path'] for fig in manifest.get('figures', [])}
    if not pages:
        raise FileNotFoundError('Nenhuma página renderizada encontrada em workspace/pages/.')

    # 1. Síntese de voz local por cena com Kokoro-82M (MLX)
    audio_path, scene_timeline, total_duration = synthesize_storyboard(
        storyboard=storyboard,
        voice=voice,
        speed=speed,
    )

    # 2. Legendas dinâmicas palavra-a-palavra com ênfase
    subtitle_clips = build_dynamic_subtitles(
        audio_path=audio_path,
        scene_timeline=scene_timeline,
        total_duration=total_duration,
    )

    # 3. Camada de fundo: páginas do paper com câmera deslizante
    bg_clips = []
    overlay_clips = []
    scenes_by_id = {s['id']: s for s in storyboard['scenes']}

    for idx, entry in enumerate(scene_timeline):
        scene = scenes_by_id[entry['scene_id']]
        seg_start = entry['start']
        # Estende o fundo até o início da próxima cena (cobrindo a pequena pausa)
        if idx + 1 < len(scene_timeline):
            seg_dur = scene_timeline[idx + 1]['start'] - seg_start
        else:
            seg_dur = max(0.2, total_duration - seg_start)

        page_idx = min(max(0, scene.get('bg_page', 0)), len(pages) - 1)
        bg_clip = _make_scrolling_page_clip(pages[page_idx], duration=seg_dur, direction_idx=idx)
        bg_clips.append(bg_clip)

        # Camada de overlay sincronizada com a fala desta cena
        ov = scene.get('overlay') or {'type': 'none'}
        ov_type = ov.get('type', 'none')
        ov_dur = max(0.3, entry['end'] - entry['start'])

        if ov_type == 'figure':
            fig_path = figures.get(ov.get('fig_index'))
            if fig_path and os.path.exists(fig_path):
                card_arr = _render_figure_card(fig_path, caption=ov.get('caption', ''))
                overlay_clips.append(_make_animated_overlay_clip(card_arr, seg_start, ov_dur))
        elif ov_type == 'stat_callout' and ov.get('stat_value'):
            card_arr = _render_stat_card(ov['stat_value'], stat_label=ov.get('stat_label', ''))
            overlay_clips.append(_make_animated_overlay_clip(card_arr, seg_start, ov_dur))

    bg_track = concatenate_videoclips(bg_clips, method='chain')

    # 4. Camada de cabeçalho fixo no topo
    header_arr = _render_header_overlay(
        storyboard.get('short_title', manifest.get('title', 'Research Paper')),
        storyboard.get('category_badge', 'arXiv • cs.AI'),
    )
    header_clip = (
        ImageClip(header_arr)
        .with_duration(total_duration)
        .with_position(('center', 100))
    )

    audio = AudioFileClip(audio_path)
    final_clip = CompositeVideoClip(
        [bg_track, header_clip, *overlay_clips, *subtitle_clips],
        size=(VIDEO_WIDTH, VIDEO_HEIGHT),
    ).with_audio(audio)

    try:
        try:
            final_clip.write_videofile(
                final_video,
                fps=30,
                codec='h264_videotoolbox',
                audio_codec='aac',
                ffmpeg_params=['-b:v', '5000k', '-pix_fmt', 'yuv420p'],
            )
        except Exception:
            final_clip.write_videofile(
                final_video,
                fps=30,
                codec='libx264',
                audio_codec='aac',
                ffmpeg_params=['-b:v', '5000k', '-pix_fmt', 'yuv420p'],
            )
    finally:
        final_clip.close()
        audio.close()

    if cleanup:
        shutil.rmtree('workspace', ignore_errors=True)
        os.makedirs('workspace/images', exist_ok=True)
        os.makedirs('workspace/pages', exist_ok=True)

    print(f'Vídeo v2 pronto em: {final_video} ({total_duration:.1f}s)')
    return final_video


if __name__ == '__main__':
    build_final_video()

