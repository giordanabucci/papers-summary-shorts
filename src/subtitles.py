import os
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import ImageClip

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


def _normalize(text):
    return re.sub(r'[^a-z0-9%]+', ' ', text.lower()).strip()


def _has_metric(text):
    return bool(re.search(r'\b\d+(\.\d+)?(%|x|k|m|b)?\b', text.lower()))


def _is_chunk_emphasis(chunk_text, emphasis_phrases):
    if _has_metric(chunk_text):
        return True
    norm_chunk = _normalize(chunk_text)
    if not norm_chunk:
        return False
    chunk_tokens = set(norm_chunk.split())
    for phrase in emphasis_phrases or []:
        norm_p = _normalize(phrase)
        if not norm_p:
            continue
        if norm_p in norm_chunk or norm_chunk in norm_p:
            return True
        p_tokens = [t for t in norm_p.split() if len(t) > 2]
        if p_tokens and len(chunk_tokens.intersection(p_tokens)) >= min(2, len(p_tokens)):
            return True
    return False


def _fmt_srt_time(t):
    hrs = int(t // 3600)
    mins = int((t % 3600) // 60)
    secs = int(t % 60)
    ms = int((t - int(t)) * 1000)
    return f'{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}'


def transcribe_words(audio_path='workspace/audio_full.wav', srt_path='workspace/subs.srt'):
    """Transcreve o áudio com timestamps palavra-a-palavra usando mlx-whisper."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo='mlx-community/whisper-small-mlx',
        word_timestamps=True,
    )
    segments = result.get('segments', [])

    with open(srt_path, 'w', encoding='utf-8') as f:
        for i, seg in enumerate(segments, start=1):
            f.write(
                f"{i}\n{_fmt_srt_time(seg['start'])} --> {_fmt_srt_time(seg['end'])}\n"
                f"{seg['text'].strip()}\n\n"
            )

    words = []
    for seg in segments:
        seg_words = seg.get('words') or []
        if seg_words:
            for w in seg_words:
                txt = (w.get('word') or '').strip()
                if not txt:
                    continue
                words.append({
                    'word': txt,
                    'start': float(w['start']),
                    'end': float(w['end']),
                })
        else:
            # Fallback caso algum segmento não tenha word timestamps
            tokens = seg['text'].strip().split()
            if not tokens:
                continue
            dur = max(0.1, float(seg['end']) - float(seg['start']))
            step = dur / len(tokens)
            for idx, tok in enumerate(tokens):
                words.append({
                    'word': tok,
                    'start': float(seg['start']) + idx * step,
                    'end': float(seg['start']) + (idx + 1) * step,
                })

    return words


def _group_words_into_chunks(words, max_words=4, max_chars=24, pause_gap=0.45):
    chunks = []
    current = []

    for w in words:
        if current:
            prev = current[-1]
            cur_text = ' '.join(x['word'] for x in current)
            gap = w['start'] - prev['end']
            ends_punct = bool(re.search(r'[.!?,;:]$', prev['word']))
            if (
                len(current) >= max_words
                or len(cur_text) + 1 + len(w['word']) > max_chars
                or gap > pause_gap
                or ends_punct
            ):
                chunks.append(current)
                current = []
        current.append(w)

    if current:
        chunks.append(current)
    return chunks


def _render_chunk_frame(words_list, active_idx, is_emphasis=False, scale=1.0):
    """Renderiza um bloco de 2-4 palavras com destaque na palavra falada e estilo de ênfase."""
    base_size = 64 if is_emphasis else 50
    font_size = max(24, int(round(base_size * scale)))
    font = _load_font(font_size, heavy=is_emphasis)
    stroke_w = 6 if is_emphasis else 5

    dummy = Image.new('RGBA', (1, 1))
    draw = ImageDraw.Draw(dummy)

    space_w = int(draw.textlength(' ', font=font))
    max_line_w = VIDEO_WIDTH - 140

    # Quebra em até 2 linhas se necessário
    lines = []
    cur_line = []
    cur_w = 0
    for idx, item in enumerate(words_list):
        token = item['word']
        tok_w = int(draw.textlength(token, font=font))
        extra = (space_w if cur_line else 0) + tok_w
        if cur_line and cur_w + extra > max_line_w:
            lines.append(cur_line)
            cur_line = [(idx, token, tok_w)]
            cur_w = tok_w
        else:
            cur_line.append((idx, token, tok_w))
            cur_w += extra
    if cur_line:
        lines.append(cur_line)

    line_metrics = []
    for line in lines:
        line_text = ' '.join(t for _, t, _ in line)
        bbox = draw.textbbox((0, 0), line_text, font=font, stroke_width=stroke_w)
        lw = sum(w for _, _, w in line) + space_w * max(0, len(line) - 1)
        lh = bbox[3] - bbox[1]
        line_metrics.append((lw, lh, bbox[1]))

    pad_x = int(34 * scale) if is_emphasis else int(28 * scale)
    pad_y = int(20 * scale) if is_emphasis else int(16 * scale)
    line_gap = int(12 * scale)

    box_w = min(VIDEO_WIDTH - 60, max(m[0] for m in line_metrics) + pad_x * 2)
    box_h = sum(m[1] for m in line_metrics) + line_gap * max(0, len(lines) - 1) + pad_y * 2

    overlay = Image.new('RGBA', (box_w, box_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    if is_emphasis:
        odraw.rounded_rectangle(
            [(2, 2), (box_w - 3, box_h - 3)],
            radius=22,
            fill=(15, 23, 42, 225),
            outline=(250, 204, 21, 240),
            width=4,
        )
    else:
        odraw.rounded_rectangle(
            [(0, 0), (box_w - 1, box_h - 1)],
            radius=18,
            fill=(10, 15, 28, 195),
        )

    y = pad_y
    for line, (lw, lh, y_off) in zip(lines, line_metrics):
        x = (box_w - lw) // 2
        for idx, token, tok_w in line:
            if is_emphasis:
                fill = (255, 255, 255, 255) if idx == active_idx else (250, 204, 21, 255)
            else:
                fill = (56, 189, 248, 255) if idx == active_idx else (255, 255, 255, 255)

            odraw.text(
                (x, y - y_off),
                token,
                font=font,
                fill=fill,
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 255),
            )
            x += tok_w + space_w
        y += lh + line_gap

    return np.array(overlay)


def build_dynamic_subtitles(
    audio_path,
    scene_timeline,
    total_duration,
    srt_path='workspace/subs.srt',
):
    """Gera lista de ImageClips de legendas dinâmicas palavra-a-palavra com ênfase."""
    words = transcribe_words(audio_path=audio_path, srt_path=srt_path)
    chunks = _group_words_into_chunks(words)

    def find_scene_emphasis(t_mid):
        for sc in scene_timeline:
            if sc['start'] <= t_mid <= sc['end']:
                return sc.get('emphasis_phrases', [])
        return []

    clips = []
    anchor_bottom_y = VIDEO_HEIGHT - 270  # zona segura acima da UI do YouTube Shorts

    for chunk in chunks:
        c_start = max(0.0, chunk[0]['start'])
        c_end = min(total_duration, chunk[-1]['end'])
        if c_end <= c_start:
            continue

        chunk_text = ' '.join(w['word'] for w in chunk)
        emphasis_phrases = find_scene_emphasis((c_start + c_end) / 2.0)
        is_emph = _is_chunk_emphasis(chunk_text, emphasis_phrases)

        for idx, w in enumerate(chunk):
            w_start = max(c_start, w['start'])
            if idx + 1 < len(chunk):
                w_end = max(w_start + 0.04, chunk[idx + 1]['start'])
            else:
                w_end = max(w_start + 0.06, c_end)
            w_end = min(total_duration, w_end)
            if w_end <= w_start:
                continue

            # Micro efeito "pop" no início de blocos de ênfase
            if is_emph and idx == 0 and (w_end - w_start) > 0.14:
                pop_dur = 0.11
                pop_arr = _render_chunk_frame(chunk, idx, is_emphasis=True, scale=1.08)
                pop_y = anchor_bottom_y - pop_arr.shape[0]
                clips.append(
                    ImageClip(pop_arr)
                    .with_start(w_start)
                    .with_end(w_start + pop_dur)
                    .with_position(('center', pop_y))
                )
                norm_arr = _render_chunk_frame(chunk, idx, is_emphasis=True, scale=1.0)
                norm_y = anchor_bottom_y - norm_arr.shape[0]
                clips.append(
                    ImageClip(norm_arr)
                    .with_start(w_start + pop_dur)
                    .with_end(w_end)
                    .with_position(('center', norm_y))
                )
            else:
                arr = _render_chunk_frame(chunk, idx, is_emphasis=is_emph, scale=1.0)
                y_pos = anchor_bottom_y - arr.shape[0]
                clips.append(
                    ImageClip(arr)
                    .with_start(w_start)
                    .with_end(w_end)
                    .with_position(('center', y_pos))
                )

    return clips
