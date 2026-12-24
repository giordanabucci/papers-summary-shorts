import os
import numpy as np
import pymupdf
import soundfile as sf
from PIL import Image

from src.audio_post import generate_ambient_bgm, generate_pop_sfx, mix_final_audio
from src.build_video import (
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    _build_output_paths,
    _make_background_track,
    _make_progress_bar_clip,
    _make_progressive_concept_clips,
    _make_scrolling_page_clip,
    _render_and_save_thumbnail,
    _render_bottom_gradient,
    _render_concept_card,
    _render_edge_gradients,
    _render_figure_card,
    _render_header_overlay,
    _render_stat_card,
    _render_top_gradient,
    _write_post_metadata,
)
from src.fetch_paper import _extract_vector_figures


def test_header_and_gradients_dimensions():
    header = _render_header_overlay(
        'When Should Gene Semantics Correct Graph-Based Perturbation Predictions?',
        2026,
    )
    assert header.shape == (260, VIDEO_WIDTH, 4)

    top = _render_top_gradient(380)
    bot = _render_bottom_gradient(440)
    assert top.shape == (380, VIDEO_WIDTH, 4)
    assert bot.shape == (440, VIDEO_WIDTH, 4)
    assert top[0, 0, 3] > 150 and top[-1, 0, 3] == 0
    assert bot[0, 0, 3] == 0 and bot[-1, 0, 3] > 150

    grad = _render_edge_gradients()
    assert grad.shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 4)
    assert grad[VIDEO_HEIGHT // 2, 0, 3] == 0


def test_cards_progressive_bullets_and_background_track(tmp_path):
    fig_path = tmp_path / 'fig.png'
    Image.new('RGBA', (600, 400), (20, 40, 80, 180)).save(fig_path)
    fig_card = _render_figure_card(str(fig_path), caption='Model comparison')
    assert fig_card.ndim == 3 and fig_card.shape[2] == 4

    stat_card = _render_stat_card('+67.5%', 'Max 20-DE Correlation Gain')
    assert stat_card.ndim == 3 and stat_card.shape[2] == 4

    bullets = ['Sparse graph support', 'Noisy semantic priors', 'Adaptive evidence gate']
    stage1 = _render_concept_card('Core Bottleneck', bullets, visible_count=1)
    stage3 = _render_concept_card('Core Bottleneck', bullets, visible_count=3)
    # Tamanho do card permanece estável entre estágios para não "pular" na tela
    assert stage1.shape == stage3.shape and stage1.shape[2] == 4
    assert not np.array_equal(stage1, stage3)

    prog_clips = _make_progressive_concept_clips('Core Bottleneck', bullets, start=2.0, duration=6.0)
    assert len(prog_clips) == 3
    for c in prog_clips:
        c.close()

    page0 = tmp_path / 'page0.png'
    page1 = tmp_path / 'page1.png'
    Image.new('RGB', (1200, 1600), (240, 240, 240)).save(page0)
    Image.new('RGB', (1200, 1600), (180, 200, 220)).save(page1)

    single = _make_scrolling_page_clip(str(page0), duration=2.0, direction_idx=0)
    assert single.get_frame(0.5).shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    single.close()

    specs = [
        {'page_path': str(page0), 'start': 0.0, 'end': 2.0, 'direction_idx': 0},
        {'page_path': str(page1), 'start': 2.0, 'end': 4.0, 'direction_idx': 1},
    ]
    bg_track = _make_background_track(specs, total_duration=4.0, crossfade_sec=0.25)
    assert bg_track.get_frame(0.5).shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    assert bg_track.get_frame(1.9).shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)  # durante o crossfade
    assert bg_track.get_frame(3.0).shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    bg_track.close()

    bar = _make_progress_bar_clip(duration=10.0)
    assert bar.get_frame(5.0).shape == (8, VIDEO_WIDTH, 3)
    bar.close()


def test_vector_figure_extraction_and_thumbnail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs('workspace/images', exist_ok=True)
    os.makedirs('output', exist_ok=True)

    # Cria PDF sintético com desenho vetorial + legenda "Figure 1: ..."
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(80, 120, 520, 340), color=(0, 0.4, 0.8), fill=(0.9, 0.95, 1.0), width=2)
    page.draw_line((100, 300), (500, 160), color=(0.8, 0.2, 0.1), width=3)
    page.insert_text((80, 370), 'Figure 1: Synthetic vector architecture diagram.', fontsize=12)

    extracted = _extract_vector_figures(page, page_num=0, start_idx=0, max_remaining=4)
    doc.close()

    assert len(extracted) == 1
    assert extracted[0]['source'] == 'vector'
    assert os.path.exists(extracted[0]['path'])

    # Testa geração de thumbnail vertical 1080x1920
    page_png = tmp_path / 'p0.png'
    Image.new('RGB', (1200, 1600), (245, 245, 245)).save(page_png)
    manifest = {
        'arxiv_id': '2612.01234v1',
        'title': 'Smart Semantic Routing for Graphs',
        'published_year': 2026,
        'pages': [str(page_png)],
        'figures': extracted,
    }
    storyboard = {
        'scenes': [
            {'id': 1, 'overlay': {'type': 'figure', 'fig_index': 0, 'caption': 'Architecture'}},
            {'id': 2, 'overlay': {'type': 'stat_callout', 'stat_value': '+67.5%', 'stat_label': 'Gain'}},
        ]
    }
    thumb_path = tmp_path / 'thumb.png'
    _render_and_save_thumbnail(str(thumb_path), storyboard, manifest)
    with Image.open(thumb_path) as im:
        assert im.size == (VIDEO_WIDTH, VIDEO_HEIGHT)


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
    mp4, post, thumb = _build_output_paths(manifest)
    assert mp4.endswith('2612.01234v1_smart-semantic-routing-for-graphs.mp4')
    assert post.endswith('_post.txt')
    assert thumb.endswith('_thumb.png')

    post_file = tmp_path / 'post.txt'
    _write_post_metadata(str(post_file), {'post_metadata': {'youtube_title': 'Test Title'}}, manifest)
    content = post_file.read_text(encoding='utf-8')
    assert 'Test Title' in content and 'https://arxiv.org/abs/2612.01234' in content
