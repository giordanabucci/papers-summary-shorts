import json
import os
import re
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


def _slugify(text, max_len=48):
    slug = re.sub(r'[^a-z0-9]+', '-', (text or 'paper').lower()).strip('-')
    return (slug[:max_len].rstrip('-')) or 'paper'


def _build_output_paths(manifest, final_video=None):
    os.makedirs('output', exist_ok=True)
    if final_video:
        base, _ = os.path.splitext(final_video)
        return final_video, f'{base}_post.txt'

    arxiv_id = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(manifest.get('arxiv_id') or 'arxiv'))
    slug = _slugify(manifest.get('title', 'paper'))
    base = os.path.join('output', f'{arxiv_id}_{slug}')
    return f'{base}.mp4', f'{base}_post.txt'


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
        eased = 0.5 - 0.5 * np.cos(np.pi * p)
        x = int(round(x_start + (x_end - x_start) * eased))
        y = int(round(y_start + (y_end - y_start) * eased))
        x = max(0, min(w - VIDEO_WIDTH, x))
        y = max(0, min(h - VIDEO_HEIGHT, y))
        return bg_arr[y:y + VIDEO_HEIGHT, x:x + VIDEO_WIDTH]

    return VideoClip(make_frame, duration=duration)


def _render_edge_gradients():
    """Gera degradê escuro suave no topo e na base para legibilidade do header e legendas."""
    arr = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 4), dtype=np.uint8)
    arr[:, :, 0] = 8
    arr[:, :, 1] = 13
    arr[:, :, 2] = 24

    top_h = 400
    top_alpha = np.linspace(225, 0, top_h, dtype=np.float32) ** 1.0
    arr[:top_h, :, 3] = np.clip(top_alpha, 0, 255).astype(np.uint8)[:, None]

    bot_h = 460
    bot_alpha = np.linspace(0, 230, bot_h, dtype=np.float32)
    arr[VIDEO_HEIGHT - bot_h:, :, 3] = np.clip(bot_alpha, 0, 255).astype(np.uint8)[:, None]

    return arr


def _render_header_overlay(paper_title, published_year):
    """Renderiza cabeçalho fixo com badge 'arXiv • <ano>' e o título original do paper."""
    badge_font = _load_font(26, heavy=True)
    # Ajusta fonte dinamicamente para títulos longos caberem limpos em até 3 linhas
    title_size = 34 if len(paper_title) <= 68 else 30
    title_font = _load_font(title_size, heavy=False)

    canvas = Image.new('RGBA', (VIDEO_WIDTH, 260), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    badge_text = f'arXiv • {published_year}' if published_year else 'arXiv'
    bw = int(draw.textlength(badge_text, font=badge_font)) + 44
    bh = 44
    bx = (VIDEO_WIDTH - bw) // 2
    by = 10
    draw.rounded_rectangle(
        [(bx, by), (bx + bw, by + bh)],
        radius=22,
        fill=(14, 165, 233, 235),
    )
    draw.text(
        (bx + 22, by + 7),
        badge_text,
        font=badge_font,
        fill=(255, 255, 255, 255),
    )

    lines = _wrap_text(draw, paper_title, title_font, VIDEO_WIDTH - 120)[:3]
    ty = by + bh + 16
    line_step = title_size + 10
    for line in lines:
        lw = int(draw.textlength(line, font=title_font))
        tx = (VIDEO_WIDTH - lw) // 2
        draw.text(
            (tx, ty),
            line,
            font=title_font,
            fill=(248, 250, 252, 250),
            stroke_width=3,
            stroke_fill=(8, 13, 24, 235),
        )
        ty += line_step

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

    max_w, max_h = 900, 800
    fig.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    pad = 26
    caption_h = 64 if caption else 0
    card_w = fig.width + pad * 2
    card_h = fig.height + pad * 2 + caption_h

    shadow_pad = 30
    total_w = card_w + shadow_pad * 2
    total_h = card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 10), (shadow_pad + card_w, shadow_pad + card_h + 10)],
        radius=28,
        fill=(0, 0, 0, 175),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=24,
        fill=(255, 255, 255, 250),
        outline=(56, 189, 248, 215),
        width=4,
    )
    card.paste(fig, (pad, pad))

    if caption:
        cap_font = _load_font(30, heavy=False)
        cdraw.rounded_rectangle(
            [(0, card_h - caption_h), (card_w - 1, card_h - 1)],
            radius=20,
            fill=(15, 23, 42, 242),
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
        fill=(15, 23, 42, 240),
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


def _render_concept_card(title, bullets):
    """Renderiza card escuro com título e 2-3 bullets para cenas explicativas sem figura."""
    title_font = _load_font(42, heavy=True)
    bullet_font = _load_font(34, heavy=False)

    card_w = 900
    pad_x = 44
    pad_y = 36

    dummy = Image.new('RGBA', (1, 1))
    ddraw = ImageDraw.Draw(dummy)
    wrapped_bullets = [_wrap_text(ddraw, b, bullet_font, card_w - pad_x * 2 - 44)[:2] for b in bullets[:3]]
    bullet_block_h = sum(len(lines) * 44 + 18 for lines in wrapped_bullets)
    card_h = max(280, pad_y * 2 + 64 + bullet_block_h)

    shadow_pad = 28
    total_w, total_h = card_w + shadow_pad * 2, card_h + shadow_pad * 2

    shadow = Image.new('RGBA', (total_w, total_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [(shadow_pad, shadow_pad + 10), (shadow_pad + card_w, shadow_pad + card_h + 10)],
        radius=30,
        fill=(0, 0, 0, 180),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))

    card = Image.new('RGBA', (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=26,
        fill=(15, 23, 42, 238),
        outline=(56, 189, 248, 225),
        width=4,
    )

    title_lines = _wrap_text(cdraw, title, title_font, card_w - pad_x * 2)[:1]
    if title_lines:
        cdraw.text((pad_x, pad_y), title_lines[0], font=title_font, fill=(56, 189, 248, 255))

    y = pad_y + 66
    for lines in wrapped_bullets:
        cdraw.ellipse([(pad_x + 4, y + 12), (pad_x + 18, y + 26)], fill=(250, 204, 21, 255))
        for line in lines:
            cdraw.text((pad_x + 38, y), line, font=bullet_font, fill=(241, 245, 249, 255))
            y += 44
        y += 16

    shadow.alpha_composite(card, (shadow_pad, shadow_pad))
    return np.array(shadow)


def _make_progress_bar_clip(duration, bar_height=8):
    """Cria uma barra de progresso fina no topo da tela avançando de 0% a 100%."""
    dur = max(0.05, float(duration))

    def make_frame(t):
        bar = np.zeros((bar_height, VIDEO_WIDTH, 3), dtype=np.uint8)
        bar[:, :] = (30, 41, 59)  # trilho discreto
        fill_w = int(round(VIDEO_WIDTH * min(1.0, max(0.0, t / dur))))
        if fill_w > 0:
            bar[:, :fill_w] = (56, 189, 248)  # ciano vibrante
        return bar

    return VideoClip(make_frame, duration=duration).with_position((0, 0))


def _make_animated_overlay_clip(card_arr, start, duration):
    """Anima entrada suave (slide-up + fade-in) e saída (fade-out) do card no centro da tela."""
    card_h, card_w, _ = card_arr.shape
    target_x = (VIDEO_WIDTH - card_w) // 2
    target_y = 370 + max(0, (1080 - card_h) // 2)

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

    out_mp4, out_post = _build_output_paths(manifest, final_video=final_video)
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

    # 2. Legendas dinâmicas palavra-a-palavra com ênfase (usando a voz limpa para precisão máxima)
    subtitle_clips = build_dynamic_subtitles(
        audio_path=raw_audio_path,
        scene_timeline=scene_timeline,
        total_duration=total_duration,
    )

    # 3. Camada de fundo com câmera deslizante + crossfade suave entre cenas
    bg_clips = []
    overlay_clips = []
    overlay_entry_times = []
    scenes_by_id = {s['id']: s for s in storyboard['scenes']}
    crossfade_sec = 0.25

    for idx, entry in enumerate(scene_timeline):
        scene = scenes_by_id[entry['scene_id']]
        seg_start = entry['start']
        if idx + 1 < len(scene_timeline):
            seg_dur = scene_timeline[idx + 1]['start'] - seg_start
        else:
            seg_dur = max(0.2, total_duration - seg_start)

        page_idx = min(max(0, scene.get('bg_page', 0)), len(pages) - 1)
        # Estende um pouco cada cena (exceto a última) para cobrir o crossfade
        clip_dur = seg_dur + (crossfade_sec if idx + 1 < len(scene_timeline) else 0.0)
        bg_clip = _make_scrolling_page_clip(pages[page_idx], duration=clip_dur, direction_idx=idx)
        if idx > 0:
            bg_clip = bg_clip.with_effects([CrossFadeIn(crossfade_sec)])
        bg_clips.append(bg_clip)

        # Camada de overlay sincronizada com a fala desta cena
        ov = scene.get('overlay') or {'type': 'none'}
        ov_type = ov.get('type', 'none')
        ov_dur = max(0.3, entry['end'] - entry['start'])
        card_arr = None

        if ov_type == 'figure':
            fig_path = figures.get(ov.get('fig_index'))
            if fig_path and os.path.exists(fig_path):
                card_arr = _render_figure_card(fig_path, caption=ov.get('caption', ''))
        elif ov_type == 'stat_callout' and ov.get('stat_value'):
            card_arr = _render_stat_card(ov['stat_value'], stat_label=ov.get('stat_label', ''))
        elif ov_type == 'concept_card' and ov.get('title') and ov.get('bullets'):
            card_arr = _render_concept_card(ov['title'], ov['bullets'])

        if card_arr is not None:
            overlay_clips.append(_make_animated_overlay_clip(card_arr, seg_start, ov_dur))
            overlay_entry_times.append(seg_start)

    bg_track = concatenate_videoclips(bg_clips, padding=-crossfade_sec, method='compose')

    # 4. Pós-processamento de áudio (estúdio -14 LUFS + BGM sutil + SFX nos cards)
    mixed_audio_path = mix_final_audio(
        voice_wav=raw_audio_path,
        out_wav='workspace/audio_mixed.wav',
        overlay_times=overlay_entry_times,
        bgm_option=bgm,
        enable_sfx=enable_sfx,
    )

    # 5. Gradientes topo/base, cabeçalho fiel ao paper e barra de progresso
    grad_clip = ImageClip(_render_edge_gradients()).with_duration(total_duration)
    header_arr = _render_header_overlay(
        manifest.get('title', storyboard.get('paper_title', 'Research Paper')),
        manifest.get('published_year', storyboard.get('published_year')),
    )
    header_clip = (
        ImageClip(header_arr)
        .with_duration(total_duration)
        .with_position(('center', 95))
    )
    progress_clip = _make_progress_bar_clip(total_duration)

    audio = AudioFileClip(mixed_audio_path)
    final_clip = CompositeVideoClip(
        [bg_track, grad_clip, header_clip, *overlay_clips, *subtitle_clips, progress_clip],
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

    if cleanup:
        shutil.rmtree('workspace', ignore_errors=True)
        os.makedirs('workspace/images', exist_ok=True)
        os.makedirs('workspace/pages', exist_ok=True)

    print(f'Vídeo v2.1 pronto em: {out_mp4} ({total_duration:.1f}s)')
    print(f'Metadados para postagem salvos em: {out_post}')
    return out_mp4


if __name__ == '__main__':
    build_final_video()

