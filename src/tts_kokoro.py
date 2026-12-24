import os
import re
from dotenv import load_dotenv

# Garante cache do HuggingFace (Kokoro-82M) no HD externo
load_dotenv()
os.environ.setdefault('HF_HOME', os.path.abspath('.cache/huggingface'))

import numpy as np
import soundfile as sf

DEFAULT_MODEL = 'mlx-community/Kokoro-82M-bf16'
SAMPLE_RATE = 24000


def _clean_text_for_tts(text):
    text = re.sub(r'\s+', ' ', (text or '').strip())
    return text


def synthesize_storyboard(
    storyboard,
    out_dir='workspace/audio',
    full_audio_path='workspace/audio_full.wav',
    model_id=DEFAULT_MODEL,
    voice='am_michael',
    speed=1.22,
    lang_code=None,
    scene_pause_sec=0.125,
):
    """Sintetiza cada cena do storyboard com Kokoro-82M (MLX) e retorna a timeline exata."""
    from mlx_audio.tts.utils import load_model

    if lang_code is None:
        lang_code = 'b' if (voice or '').startswith('b') else 'a'

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(full_audio_path) or '.', exist_ok=True)

    print(f'Carregando Kokoro-82M ({model_id}) via MLX | HF_HOME={os.environ.get("HF_HOME")}')
    model = load_model(model_id)

    all_chunks = []
    timeline = []
    cursor_sec = 0.0
    sample_rate = SAMPLE_RATE

    scenes = storyboard.get('scenes', [])
    for idx, scene in enumerate(scenes):
        scene_id = scene.get('id', idx + 1)
        text = _clean_text_for_tts(scene.get('narration', ''))
        if not text:
            continue

        scene_segments = []
        for res in model.generate(
            text=text,
            voice=voice,
            speed=speed,
            lang_code=lang_code,
        ):
            audio_np = np.asarray(res.audio, dtype=np.float32).reshape(-1)
            sample_rate = int(getattr(res, 'sample_rate', SAMPLE_RATE) or SAMPLE_RATE)
            if audio_np.size > 0:
                scene_segments.append(audio_np)

        if not scene_segments:
            raise RuntimeError(f'Kokoro-82M não gerou áudio para a cena {scene_id}.')

        scene_audio = np.concatenate(scene_segments)
        scene_wav_path = os.path.join(out_dir, f'scene_{scene_id:02d}.wav')
        sf.write(scene_wav_path, scene_audio, sample_rate)

        dur_sec = len(scene_audio) / float(sample_rate)
        timeline.append({
            'scene_id': scene_id,
            'start': cursor_sec,
            'end': cursor_sec + dur_sec,
            'duration': dur_sec,
            'audio_path': scene_wav_path,
            'emphasis_phrases': scene.get('emphasis_phrases', []),
        })

        all_chunks.append(scene_audio)
        cursor_sec += dur_sec

        # Pausa curta e natural entre cenas
        if idx + 1 < len(scenes) and scene_pause_sec > 0:
            pause_samples = int(round(scene_pause_sec * sample_rate))
            all_chunks.append(np.zeros(pause_samples, dtype=np.float32))
            cursor_sec += pause_samples / float(sample_rate)

        print(f'  Cena {scene_id:02d} sintetizada: {dur_sec:.2f}s')

    if not all_chunks:
        raise ValueError('Nenhuma cena com narração válida foi sintetizada.')

    full_audio = np.concatenate(all_chunks)
    # Normalização suave de pico para volume consistente
    peak = float(np.max(np.abs(full_audio)))
    if peak > 0:
        full_audio = full_audio * (0.92 / peak)

    sf.write(full_audio_path, full_audio, sample_rate)
    total_duration = len(full_audio) / float(sample_rate)
    print(f'Áudio completo gerado em "{full_audio_path}" ({total_duration:.2f}s)')

    return full_audio_path, timeline, total_duration
