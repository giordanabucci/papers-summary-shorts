import os
import subprocess
import numpy as np
import soundfile as sf


def polish_voice_audio(in_wav, out_wav):
    """Aplica EQ leve (highpass 80Hz), compressão suave e normalização -14 LUFS via ffmpeg."""
    af_filter = (
        'highpass=f=80,'
        'acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120:makeup=2,'
        'loudnorm=I=-14:TP=-1.5:LRA=11'
    )
    try:
        subprocess.run(
            [
                'ffmpeg', '-y', '-i', in_wav,
                '-af', af_filter,
                '-ar', '24000', '-ac', '1',
                out_wav,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav
    except Exception:
        # Fallback seguro caso o ffmpeg falhe em algum filtro
        data, sr = sf.read(in_wav, dtype='float32')
        sf.write(out_wav, data, sr)
        return out_wav


def generate_ambient_bgm(duration_sec, sample_rate=24000):
    """Sintetiza um pad ambient tech quente e discreto para fundo de vídeo técnico."""
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)

    # Acorde suave em Ré menor 9 (D2, A2, F3, C4, E4) com movimento lento
    freqs = [73.42, 110.0, 174.61, 261.63, 329.63]
    weights = [0.35, 0.28, 0.18, 0.12, 0.07]
    pad = np.zeros(n_samples, dtype=np.float32)
    for idx, (freq, w) in enumerate(zip(freqs, weights)):
        lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * (0.06 + idx * 0.017) * t + idx * 1.1)
        pad += w * lfo * np.sin(2.0 * np.pi * freq * t)

    # Suaviza entrada (1.5s) e saída (2.5s)
    fade_in = min(n_samples // 4, int(1.5 * sample_rate))
    fade_out = min(n_samples // 4, int(2.5 * sample_rate))
    if fade_in > 0:
        pad[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        pad[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    peak = float(np.max(np.abs(pad)))
    if peak > 0:
        pad = pad / peak
    return pad


def generate_swoosh_sfx(sample_rate=24000, duration_sec=0.26):
    """Gera um efeito sonoro de 'swoosh' cinematográfico para entrada de cards e imagens."""
    n = max(1, int(round(duration_sec * sample_rate)))
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)

    # Filtro passa-faixa suave via FFT para som de ar/vento limpo (sem chiado agudo)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    spec = np.fft.rfft(noise)
    band = np.exp(-0.5 * ((freqs - 950.0) / 520.0) ** 2)
    filtered = np.fft.irfft(spec * band, n=n).astype(np.float32)

    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    # Envelope em sino assimétrico (ataque rápido, cauda suave) + leve sub-sweep
    env = (np.sin(np.pi * (t / duration_sec) ** 0.75) ** 1.6)
    sweep_freq = 160.0 + 240.0 * (t / duration_sec)
    sub = 0.25 * np.sin(2.0 * np.pi * np.cumsum(sweep_freq) / sample_rate) * env

    swoosh = (filtered * env + sub).astype(np.float32)
    peak = float(np.max(np.abs(swoosh)))
    if peak > 0:
        swoosh = swoosh / peak
    return swoosh


def generate_pop_sfx(sample_rate=24000):
    """Gera um efeito sonoro curto e suave (tick/pop) para revelação de bullets."""
    dur = 0.085
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    freq = 340.0 + 260.0 * (t / dur)
    phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
    env = np.sin(np.pi * t / dur) * np.exp(-t * 22.0)
    sfx = (np.sin(phase) * env).astype(np.float32)
    peak = float(np.max(np.abs(sfx)))
    if peak > 0:
        sfx = sfx / peak
    return sfx


def _load_bgm_file(bgm_path, n_samples, sample_rate):
    """Carrega um arquivo de áudio (.mp3/.wav) via ffmpeg em mono 24kHz e faz loop."""
    tmp_wav = 'workspace/bgm_decoded.wav'
    os.makedirs('workspace', exist_ok=True)
    subprocess.run(
        [
            'ffmpeg', '-y', '-i', bgm_path,
            '-ar', str(sample_rate), '-ac', '1',
            tmp_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    bgm, _ = sf.read(tmp_wav, dtype='float32')
    if bgm.ndim > 1:
        bgm = bgm.mean(axis=1)
    if len(bgm) == 0:
        return np.zeros(n_samples, dtype=np.float32)

    repeats = int(np.ceil(n_samples / len(bgm)))
    looped = np.tile(bgm, repeats)[:n_samples].astype(np.float32)

    fade_in = min(n_samples // 4, int(1.5 * sample_rate))
    fade_out = min(n_samples // 4, int(2.5 * sample_rate))
    if fade_in > 0:
        looped[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        looped[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    peak = float(np.max(np.abs(looped)))
    if peak > 0:
        looped = looped / peak
    return looped


def mix_final_audio(
    voice_wav,
    out_wav='workspace/audio_mixed.wav',
    overlay_times=None,
    bullet_times=None,
    transition_times=None,
    bgm_option='auto',
    bgm_db=-24.0,
    swoosh_db=-14.5,
    bullet_sfx_db=-20.0,
    transition_sfx_db=-21.0,
    enable_sfx=True,
):
    """Aplica tratamento de estúdio na voz e mixa BGM sutil + swooshes nos cards/transições + pops nos bullets."""
    polished_wav = os.path.join(os.path.dirname(out_wav) or '.', 'audio_polished.wav')
    polish_voice_audio(voice_wav, polished_wav)

    voice, sr = sf.read(polished_wav, dtype='float32')
    if voice.ndim > 1:
        voice = voice.mean(axis=1)
    n_samples = len(voice)
    duration_sec = n_samples / float(sr)

    mixed = voice.copy()

    # 1. Música de fundo sutil
    bgm_arr = None
    if bgm_option and bgm_option != 'none':
        if bgm_option == 'auto':
            default_bgm = 'assets/bgm.mp3'
            if os.path.exists(default_bgm):
                bgm_arr = _load_bgm_file(default_bgm, n_samples, sr)
            else:
                bgm_arr = generate_ambient_bgm(duration_sec, sample_rate=sr)[:n_samples]
        elif os.path.exists(bgm_option):
            bgm_arr = _load_bgm_file(bgm_option, n_samples, sr)

    if bgm_arr is not None:
        bgm_gain = 10.0 ** (bgm_db / 20.0)
        mixed += bgm_arr * bgm_gain

    def _stamp_sfx(sfx_arr, times, gain_db):
        if not times:
            return
        gain = 10.0 ** (gain_db / 20.0)
        for t_sec in times:
            start_idx = int(round(max(0.0, t_sec) * sr))
            end_idx = min(n_samples, start_idx + len(sfx_arr))
            if end_idx > start_idx:
                mixed[start_idx:end_idx] += sfx_arr[:end_idx - start_idx] * gain

    # 2. SFX: swoosh na entrada de cards/imagens, swoosh leve em transições de cena e pop nos bullets
    if enable_sfx:
        if overlay_times:
            _stamp_sfx(generate_swoosh_sfx(sample_rate=sr, duration_sec=0.26), overlay_times, swoosh_db)
        if transition_times:
            _stamp_sfx(generate_swoosh_sfx(sample_rate=sr, duration_sec=0.22), transition_times, transition_sfx_db)
        if bullet_times:
            _stamp_sfx(generate_pop_sfx(sample_rate=sr), bullet_times, bullet_sfx_db)

    # Limiter suave para evitar qualquer clipping
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.96:
        mixed = mixed * (0.96 / peak)

    sf.write(out_wav, mixed, sr)
    return out_wav
