import json
from src.fact_check import (
    apply_audit_fixes,
    check_numeric_grounding,
    export_factcheck_markdown,
    extract_numeric_claims,
)


def test_extract_numeric_claims_normalizes_formats():
    text = 'Accuracy jumped by 67.5 percent, reaching 30 out of 30 sessions, running 3.2 times faster with 0.960 correlation.'
    claims = [c['normalized'] for c in extract_numeric_claims(text)]
    assert '67.5%' in claims
    assert '30/30' in claims
    assert '3.2x' in claims
    assert '0.960' in claims


def test_check_numeric_grounding_distinguishes_verified_and_hallucinated():
    paper_text = (
        '--- PAGE 0 ---\n'
        'Our framework achieves up to 67.5% relative gain.\n'
        '--- PAGE 5 ---\n'
        'Models obeyed in 30/30 embedded sessions.\n'
    )
    storyboard = {
        'scenes': [
            {
                'id': 1,
                'narration': 'The method boosts performance by 67.5 percent across benchmarks.',
                'overlay': {'type': 'stat_callout', 'stat_value': '+67.5%', 'stat_label': 'Gain'},
            },
            {
                'id': 2,
                'narration': 'In embedded sessions, models obeyed 30 out of 30 times, achieving 99.9 percent accuracy.',
                'overlay': {'type': 'stat_callout', 'stat_value': '30/30', 'stat_label': 'Obedience'},
            },
        ]
    }

    res = check_numeric_grounding(storyboard, paper_text)
    verified_vals = {(c['claim'], tuple(c['pages'])) for c in res['verified_claims']}
    unverified_vals = [c['claim'] for c in res['unverified_claims']]

    assert ('67.5%', (0,)) in verified_vals
    assert ('30/30', (5,)) in verified_vals
    assert '99.9%' in unverified_vals
    assert res['stat_mismatches'] == []


def test_apply_audit_fixes_and_export_markdown(tmp_path):
    manifest = {
        'title': 'Test Paper',
        'published_year': 2026,
        'pages': ['p0.png'],
        'figures': [],
    }
    storyboard = {
        'scenes': [
            {
                'id': 1,
                'role': 'result',
                'narration': 'It achieves 99.9 percent accuracy.',
                'bg_page': 0,
                'overlay': {'type': 'stat_callout', 'stat_value': '99.9%', 'stat_label': 'Accuracy'},
                'emphasis_phrases': ['99.9 percent'],
            }
        ]
    }
    audit_result = {
        'scenes': [
            {
                'scene_id': 1,
                'verdict': 'inaccurate',
                'source_page': 5,
                'evidence_quote': 'Models achieved 67.5% relative gain.',
                'issue': 'Wrong number (99.9% not in paper)',
                'corrected_narration': 'It achieves 67.5 percent relative gain.',
                'corrected_overlay': {'type': 'stat_callout', 'stat_value': '67.5%', 'stat_label': 'Relative gain'},
            }
        ]
    }

    updated, fixes = apply_audit_fixes(storyboard, audit_result, manifest)
    assert fixes == 1
    assert '67.5 percent' in updated['scenes'][0]['narration']
    assert updated['scenes'][0]['overlay']['stat_value'] == '67.5%'

    report_path = tmp_path / 'report.json'
    report_path.write_text(json.dumps({
        'paper_title': 'Test Paper',
        'fixes_applied': fixes,
        'numeric_check_before': {'verified_claims': [], 'unverified_claims': [{'scene_id': 1, 'claim': '99.9%'}]},
        'numeric_check_after': {'verified_claims': [{'scene_id': 1, 'claim': '67.5%', 'pages': [5]}], 'unverified_claims': []},
        'scene_audits': audit_result['scenes'],
    }), encoding='utf-8')

    md_path = tmp_path / 'report.md'
    export_factcheck_markdown(str(report_path), str(md_path))
    md = md_path.read_text(encoding='utf-8')
    assert 'Fact-Check Report — Test Paper' in md
    assert '`inaccurate`' in md
    assert 'p. 5' in md
