import os
import numpy as np
import soundfile as sf
from PIL import Image

from src.audio_post import generate_ambient_bgm, generate_pop_sfx, mix_final_audio
from src.build_video import (
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    _build_output_paths,
    _make_progress_bar_clip,
    _make_scrolling_page_clip,
    _render_concept_card,
    _render_edge_gradients,
    _render_figure_card,
    _render_header_overlay,
    _render_stat_card,
    _write_post_metadata,
)


def test_header_and_gradients_dimensions():
    header = _render_header_overlay(
        'When Should Gene Semantics Correct Graph-Based Perturbation Predictions?',
        2026,
    )
    assert header.shape == (260, VIDEO_WIDTH, 4)

    grad = _render_edge_gradients()
    assert grad.shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 4)
    # Topo e base têm alpha > 0; centro é transparente
    assert grad[0, 0, 3] > 150
    assert grad[VIDEO_HEIGHT // 2, 0, 3] == 0
    assert grad[-1, 0, 3] > 150


def test_cards_and_scrolling_page_render(tmp_path):
    # PNG com transparência para garantir composite em fundo branco
    fig_path = tmp_path / 'fig.png'
    Image.new('RGBA', (600, 400), (20, 40, 80, 180)).save(fig_path)
    fig_card = _render_figure_card(str(fig_path), caption='Model comparison')
    assert fig_card.ndim == 3 and fig_card.shape[2] == 4

    stat_card = _render_stat_card('+67.5%', 'Max 20-DE Correlation Gain')
    assert stat_card.ndim == 3 and stat_card.shape[2] == 4

    concept_card = _render_concept_card('Core Bottleneck', ['Sparse graph support', 'Noisy semantic priors'])
    assert concept_card.ndim == 3 and concept_card.shape[2] == 4

    page_path = tmp_path / 'page.png'
    Image.new('RGB', (1200, 1600), (245, 245, 245)).save(page_path)
    clip = _make_scrolling_page_clip(str(page_path), duration=2.0, direction_idx=0)
    frame0 = clip.get_frame(0.0)
    frame1 = clip.get_frame(1.5)
    assert frame0.shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    assert frame1.shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    clip.close()

    bar = _make_progress_bar_clip(duration=10.0)
    bar_mid = bar.get_frame(5.0)
    assert bar_mid.shape == (8, VIDEO_WIDTH, 3)
    bar.close()


def test_audio_post_and_output_metadata(tmp_path):
    sr = 24000
    voice_path = tmp_path / 'voice.wav'
    out_wav = tmp_path / 'mixed.wav'
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sf.write(voice_path, 0.3 * np.sin(2 * np.pi * 220 * t), sr)

    bgm = generate_ambient_bgm(2.0, sample_rate=sr)
    sfx = generate_pop_sfx(sample_rate=sr)
    assert len(bgm) == sr * 2
    assert len(sfx) > 0

    mixed = mix_final_audio(
        str(voice_path),
        out_wav=str(out_wav),
        overlay_times=[0.5, 1.2],
        bgm_option='auto',
        enable_sfx=True,
    )
    assert os.path.exists(mixed)
    data, out_sr = sf.read(mixed)
    assert out_sr == sr and len(data) > 0

    manifest = {
        'arxiv_id': '2612.01234v1',
        'title': 'Smart Semantic Routing for Graphs',
        'published_year': 2026,
        'authors': ['Alice', 'Bob'],
        'url': 'https://arxiv.org/abs/2612.01234',
    }
    mp4, post = _build_output_paths(manifest)
    assert mp4.endswith('2612.01234v1_smart-semantic-routing-for-graphs.mp4')
    assert post.endswith('_post.txt')

    post_file = tmp_path / 'post.txt'
    _write_post_metadata(str(post_file), {'post_metadata': {'youtube_title': 'Test Title'}}, manifest)
    content = post_file.read_text(encoding='utf-8')
    assert 'Test Title' in content and 'https://arxiv.org/abs/2612.01234' in content
