from src.subtitles import (
    _group_words_into_chunks,
    _is_chunk_emphasis,
    _render_chunk_frame,
)


def test_group_words_respects_punctuation_and_max_words():
    words = [
        {'word': 'Graph', 'start': 0.0, 'end': 0.2},
        {'word': 'models', 'start': 0.2, 'end': 0.4},
        {'word': 'fail.', 'start': 0.4, 'end': 0.7},
        {'word': 'Here', 'start': 0.8, 'end': 1.0},
        {'word': 'is', 'start': 1.0, 'end': 1.1},
        {'word': 'why', 'start': 1.1, 'end': 1.3},
        {'word': 'they', 'start': 1.3, 'end': 1.5},
        {'word': 'break', 'start': 1.5, 'end': 1.8},
    ]
    chunks = _group_words_into_chunks(words, max_words=4, max_chars=24)
    assert [w['word'] for w in chunks[0]] == ['Graph', 'models', 'fail.']
    assert all(len(c) <= 4 for c in chunks)


def test_is_chunk_emphasis_detects_metrics_and_phrases():
    assert _is_chunk_emphasis('by 67.5 percent', [])
    assert _is_chunk_emphasis('runs 3x faster', [])
    assert _is_chunk_emphasis('zero fine tuning', ['zero fine-tuning'])
    assert not _is_chunk_emphasis('in this paper', ['zero fine-tuning'])


def test_render_chunk_frame_normal_and_emphasis_rgba():
    chunk = [
        {'word': 'up', 'start': 0.0, 'end': 0.2},
        {'word': 'to', 'start': 0.2, 'end': 0.3},
        {'word': '67.5%', 'start': 0.3, 'end': 0.7},
    ]
    normal = _render_chunk_frame(chunk, active_idx=2, is_emphasis=False)
    emph = _render_chunk_frame(chunk, active_idx=2, is_emphasis=True)
    assert normal.ndim == 3 and normal.shape[2] == 4
    assert emph.ndim == 3 and emph.shape[2] == 4
    # Bloco de ênfase deve ter altura maior que o normal
    assert emph.shape[0] > normal.shape[0]
