from src.generate_script import _count_words, _sanitize_storyboard


def test_sanitize_storyboard_fixes_invalid_indices_and_preserves_paper_header():
    manifest = {
        'title': 'When Should Gene Semantics Correct Graph-Based Perturbation Predictions?',
        'published_year': 2026,
        'pages': ['p0.png', 'p1.png'],
        'figures': [{'index': 0, 'path': 'fig_0.png', 'page': 0, 'width': 800, 'height': 600}],
    }
    raw = {
        'scenes': [
            {
                'id': 1,
                'role': 'hook',
                'narration': 'First scene narration with several words.',
                'bg_page': 99,  # inválido -> deve cair no fallback válido
                'overlay': {'type': 'figure', 'fig_index': 7},  # inválido -> none
                'emphasis_phrases': ['several words'],
            },
            {
                'id': 2,
                'role': 'method',
                'narration': 'Second scene explains the architecture clearly.',
                'bg_page': 1,
                'overlay': {
                    'type': 'concept_card',
                    'title': 'Key Idea',
                    'bullets': ['Point one', 'Point two', 'Point three', 'Point four'],
                },
                'emphasis_phrases': ['architecture clearly'],
            },
            {
                'id': 3,
                'role': 'result',
                'narration': '   ',  # vazia -> removida
                'bg_page': 0,
                'overlay': {'type': 'none'},
            },
        ]
    }

    cleaned = _sanitize_storyboard(raw, manifest)
    assert cleaned['paper_title'] == manifest['title']
    assert cleaned['published_year'] == 2026
    assert len(cleaned['scenes']) == 2
    assert 0 <= cleaned['scenes'][0]['bg_page'] < 2
    assert cleaned['scenes'][0]['overlay'] == {'type': 'none'}
    assert cleaned['scenes'][1]['overlay']['type'] == 'concept_card'
    assert len(cleaned['scenes'][1]['overlay']['bullets']) == 3
    assert _count_words(cleaned) == 12
