import os
import pymupdf

from src.curator import (
    _extract_arxiv_id_from_openalex,
    compute_impact_score,
    select_next_paper,
)
from src.fetch_paper import fetch_local_pdf
from src.history_db import HistoryDB, canonicalize_arxiv_id, normalize_title


def test_canonicalize_arxiv_id_and_deduplication(tmp_path):
    assert canonicalize_arxiv_id('https://arxiv.org/abs/2612.39769v2') == '2612.39769'
    assert canonicalize_arxiv_id('2402.08954v1') == '2402.08954'
    assert normalize_title('Attention Is All You Need!') == 'attention is all you need'

    db = HistoryDB(str(tmp_path / 'history.db'))
    assert not db.is_already_seen(arxiv_id='1706.03762v1', title='Attention Is All You Need')

    db.record_paper(
        title='Attention Is All You Need',
        arxiv_id='1706.03762v1',
        published_year=2017,
        track='classic_impact',
        citations=120000,
        status='published',
    )
    # Mesmo ID em versão v7 ou mesmo título com pontuação diferente -> bloqueado!
    assert db.is_already_seen(arxiv_id='1706.03762v7')
    assert db.is_already_seen(title='Attention is all you need?!')
    assert not db.is_already_seen(arxiv_id='2305.14314', title='QLoRA')


def test_track_rotation_cycles_across_all_three_tracks(tmp_path):
    db = HistoryDB(str(tmp_path / 'history.db'))
    assert db.get_next_track() == 'daily_hot'

    db.record_paper(title='Paper A', arxiv_id='2601.00001', track='daily_hot', status='ready')
    assert db.get_next_track() == 'recent_5y'

    db.record_paper(title='Paper B', arxiv_id='2401.00002', track='recent_5y', status='ready')
    assert db.get_next_track() == 'classic_impact'

    db.record_paper(title='Paper C', arxiv_id='1706.03762', track='classic_impact', status='ready')
    assert db.get_next_track() == 'daily_hot'


def test_impact_score_and_openalex_parsing():
    high = compute_impact_score(citations=50000, published_year=2017, current_year=2026)
    low = compute_impact_score(citations=10, published_year=2017, current_year=2026)
    assert high > low

    work = {
        'locations': [
            {'landing_page_url': 'https://arxiv.org/abs/2307.09288', 'pdf_url': 'https://arxiv.org/pdf/2307.09288.pdf'}
        ]
    }
    assert _extract_arxiv_id_from_openalex(work) == '2307.09288'


def test_select_next_paper_skips_already_seen(tmp_path, monkeypatch):
    db = HistoryDB(str(tmp_path / 'history.db'))
    db.record_paper(title='Seen Paper', arxiv_id='2612.11111', track='daily_hot', status='published')

    fake_candidates = [
        {'arxiv_id': '2612.11111', 'title': 'Seen Paper', 'published_year': 2026, 'url': '', 'track': 'daily_hot', 'citations': 99, 'impact_score': 2.0},
        {'arxiv_id': '2612.22222', 'title': 'Fresh Paper', 'published_year': 2026, 'url': '', 'track': 'daily_hot', 'citations': 50, 'impact_score': 1.7},
    ]
    monkeypatch.setattr('src.curator.fetch_daily_hot_candidates', lambda limit=25: fake_candidates)

    chosen = select_next_paper(track='daily_hot', db=db)
    assert chosen['arxiv_id'] == '2612.22222'


def test_fetch_local_pdf_records_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pdf_path = tmp_path / 'sample_paper.pdf'
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 100), 'Local AI Paper Test Content', fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    db = HistoryDB(str(tmp_path / 'data/history.db'))
    manifest = fetch_local_pdf(str(pdf_path), title='Local AI Paper', published_year=2026, db=db)
    assert manifest['title'] == 'Local AI Paper'
    assert os.path.exists('workspace/assets_manifest.json')
    assert db.is_already_seen(title='Local AI Paper')
