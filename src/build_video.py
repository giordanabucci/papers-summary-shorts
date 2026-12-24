import os
import glob
import shutil
import subprocess
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault('HF_HOME', os.path.abspath('.cache/huggingface'))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import AudioFileClip, CompositeVideoClip, ImageClip, concatenate_videoclips

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
BG_COLOR = (15, 23, 42)


def _load_font(size=44):
    for path in (
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _prepare_slide_frame(img_path):
    with Image.open(img_path) as raw:
        img = raw.convert('RGB')
        img.thumbnail((VIDEO_WIDTH - 40, VIDEO_HEIGHT - 360), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (VIDEO_WIDTH, VIDEO_HEIGHT), BG_COLOR)
        canvas.paste(img, ((VIDEO_WIDTH - img.width) // 2, max(40, (VIDEO_HEIGHT - img.height) // 2 - 60)))
        return np.array(canvas)


def _render_subtitle_overlay(text, font_size=44):
    font = _load_font(font_size)
    dummy = Image.new('RGBA', (1, 1))
    draw = ImageDraw.Draw(dummy)
    words = text.split()
    lines, current = [], ''
    for word in words:
        cand = f'{current} {word}'.strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= VIDEO_WIDTH - 160 or not current:
            current = cand
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    widths = [draw.textbbox((0, 0), l, font=font)[2] for l in lines]
    heights = [draw.textbbox((0, 0), l, font=font)[3] for l in lines]
    box_w = min(VIDEO_WIDTH - 80, max(widths, default=0) + 64)
    box_h = sum(heights) + 12 * max(0, len(lines) - 1) + 40
    overlay = Image.new('RGBA', (box_w, box_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rounded_rectangle([(0, 0), (box_w - 1, box_h - 1)], radius=18, fill=(0, 0, 0, 195))
    y = 20
    for line, lw, lh in zip(lines, widths, heights):
        odraw.text(((box_w - lw) // 2, y), line, font=font, fill=(255, 255, 255, 255))
        y += lh + 12
    return np.array(overlay)


def generate_audio(script_path='workspace/script.txt', out_audio='workspace/audio.mp3'):
    with open(script_path, 'r', encoding='utf-8') as f:
        text = f.read().strip()
    aiff_path = 'workspace/temp_audio.aiff'
    subprocess.run(['say', '-v', 'Samantha', '-o', aiff_path, text], check=True)
    subprocess.run(['ffmpeg', '-y', '-i', aiff_path, out_audio], check=True)
    os.remove(aiff_path)


def generate_srt(audio_path='workspace/audio.mp3', srt_path='workspace/subs.srt'):
    import mlx_whisper
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo='mlx-community/whisper-small-mlx')
    return result.get('segments', [])


def build_final_video(script_path='workspace/script.txt', final_video='output/short_final.mp4', cleanup=True):
    os.makedirs(os.path.dirname(final_video) or '.', exist_ok=True)
    audio_path = 'workspace/audio.mp3'
    generate_audio(script_path=script_path, out_audio=audio_path)
    segments = generate_srt(audio_path=audio_path)
    audio = AudioFileClip(audio_path)
    images = sorted(glob.glob('workspace/images/*.*'))
    if not images:
        audio.close()
        raise FileNotFoundError('Nenhuma figura encontrada em workspace/images/.')
    dur = audio.duration / len(images)
    base = concatenate_videoclips([ImageClip(_prepare_slide_frame(i)).with_duration(dur) for i in images], method='chain')
    subs = []
    for seg in segments:
        arr = _render_subtitle_overlay(seg['text'].strip())
        subs.append(ImageClip(arr).with_start(seg['start']).with_end(seg['end']).with_position(('center', VIDEO_HEIGHT - 220 - arr.shape[0])))
    final = CompositeVideoClip([base, *subs], size=(VIDEO_WIDTH, VIDEO_HEIGHT)).with_audio(audio)
    final.write_videofile(final_video, fps=30, codec='h264_videotoolbox', audio_codec='aac', ffmpeg_params=['-b:v', '4500k', '-pix_fmt', 'yuv420p'])
    final.close()
    audio.close()
    if cleanup:
        shutil.rmtree('workspace', ignore_errors=True)
        os.makedirs('workspace/images', exist_ok=True)
    return final_video


if __name__ == '__main__':
    build_final_video()
