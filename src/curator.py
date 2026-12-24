import math
import re
from datetime import datetime
import requests

from src.history_db import HistoryDB, canonicalize_arxiv_id

HF_DAILY_PAPERS_URL = 'https://huggingface.co/api/daily_papers'
OPENALEX_WORKS_URL = 'https://api.openalex.org/works'
# OpenAlex IDs: arXiv source = S4306400194; Artificial Intelligence subfield = subfields/1702
OPENALEX_ARXIV_SOURCE = 'S4306400194'
OPENALEX_AI_SUBFIELD = 'subfields/1702'

USER_AGENT = 'papers-summary-shorts/5.0 (https://github.com/giordanabucci/papers-summary-shorts)'


def compute_impact_score(citations, published_year, current_year=None, has_arxiv=True):
    """Score composto de impacto científico: citações totais + velocidade/ano + acesso aberto."""
    cur_year = current_year or datetime.now().year
    pub_year = int(published_year or cur_year)
    age_years = max(1, cur_year - pub_year)
    cites = max(0, int(citations or 0))
    cites_per_year = cites / float(age_years)

    score = (
        0.55 * math.log10(1.0 + cites)
        + 0.30 * math.log10(1.0 + cites_per_year)
        + (0.15 if has_arxiv else 0.0)
    )
    return round(score, 4)


def _extract_arxiv_id_from_openalex(work):
    """Extrai o ID arXiv de um objeto work do OpenAlex (locations ou ids)."""
    for loc in (work.get('locations') or []):
        for field in ('landing_page_url', 'pdf_url'):
            url = loc.get(field) or ''
            if 'arxiv.org' in url.lower():
                aid = canonicalize_arxiv_id(url)
                if aid:
                    return aid
    doi = (work.get('doi') or '')
    if 'arxiv' in doi.lower():
        aid = canonicalize_arxiv_id(doi)
        if aid:
            return aid
    return None


def fetch_daily_hot_candidates(limit=25):
    """Trilha 1: busca os papers de IA/ML mais quentes do dia (Hugging Face Daily Papers)."""
    candidates = []
    try:
        resp = requests.get(
            HF_DAILY_PAPERS_URL,
            headers={'User-Agent': USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        items = resp.json()
        for item in items:
            paper = item.get('paper') or {}
            arxiv_id = canonicalize_arxiv_id(paper.get('id'))
            title = (paper.get('title') or item.get('title') or '').strip().replace('\n', ' ')
            if not arxiv_id or not title:
                continue
            upvotes = int(paper.get('upvotes') or item.get('upvotes') or 0)
            pub_str = paper.get('publishedAt') or item.get('publishedAt') or ''
            m_year = re.match(r'(\d{4})', pub_str)
            year = int(m_year.group(1)) if m_year else datetime.now().year
            candidates.append({
                'arxiv_id': arxiv_id,
                'title': title,
                'published_year': year,
                'url': f'https://arxiv.org/abs/{arxiv_id}',
                'track': 'daily_hot',
                'citations': upvotes,  # upvotes usados como proxy de tração diária
                'impact_score': round(math.log10(1.0 + max(0, upvotes)), 4),
            })
        candidates.sort(key=lambda c: c['citations'], reverse=True)
        return candidates[:limit]
    except Exception as exc:
        print(f'Aviso: Hugging Face Daily Papers indisponível ({exc}). Usando fallback arXiv.')

    # Fallback para busca recente no arXiv (IA/ML)
    import arxiv
    client = arxiv.Client(page_size=min(20, limit), delay_seconds=4.0, num_retries=2)
    search = arxiv.Search(
        query='cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV',
        max_results=min(20, limit),
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    for paper in client.results(search):
        aid = canonicalize_arxiv_id(paper.get_short_id())
        if not aid:
            continue
        candidates.append({
            'arxiv_id': aid,
            'title': paper.title.strip().replace('\n', ' '),
            'published_year': paper.published.year if paper.published else datetime.now().year,
            'url': paper.entry_id,
            'track': 'daily_hot',
            'citations': 0,
            'impact_score': 0.15,
        })
    return candidates


def _query_openalex_ai_ml(year_filter=None, per_page=40, track='classic_impact'):
    """Consulta OpenAlex API filtrando papers de IA/ML com versão no arXiv."""
    filters = [
        f'primary_location.source.id:{OPENALEX_ARXIV_SOURCE}',
        f'primary_topic.subfield.id:{OPENALEX_AI_SUBFIELD}',
    ]
    if year_filter:
        filters.append(f'publication_year:{year_filter}')

    params = {
        'filter': ','.join(filters),
        'sort': 'cited_by_count:desc',
        'per-page': per_page,
        'select': 'id,title,publication_year,cited_by_count,doi,locations',
    }
    resp = requests.get(
        OPENALEX_WORKS_URL,
        params=params,
        headers={'User-Agent': USER_AGENT},
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()

    cur_year = datetime.now().year
    candidates = []
    for work in data.get('results') or []:
        title = (work.get('title') or '').strip()
        aid = _extract_arxiv_id_from_openalex(work)
        if not title or not aid:
            continue
        year = int(work.get('publication_year') or cur_year)
        cites = int(work.get('cited_by_count') or 0)
        score = compute_impact_score(cites, year, current_year=cur_year, has_arxiv=True)
        age = max(1, cur_year - year)
        candidates.append({
            'arxiv_id': aid,
            'title': title,
            'published_year': year,
            'url': f'https://arxiv.org/abs/{aid}',
            'track': track,
            'citations': cites,
            'citations_per_year': round(cites / float(age), 2),
            'impact_score': score,
        })

    if track == 'recent_5y':
        candidates.sort(key=lambda c: c['citations_per_year'], reverse=True)
    else:
        candidates.sort(key=lambda c: c['impact_score'], reverse=True)
    return candidates


def fetch_recent_5y_candidates(limit=35):
    """Trilha 2: papers de IA/ML dos últimos 5 anos ordenados por citações/ano."""
    cur_year = datetime.now().year
    year_range = f'{cur_year - 5}-{cur_year}'
    return _query_openalex_ai_ml(year_filter=year_range, per_page=limit, track='recent_5y')


def fetch_classic_impact_candidates(limit=35):
    """Trilha 3: papers de IA/ML mais impactantes no geral pelo ImpactScore composto."""
    return _query_openalex_ai_ml(year_filter=None, per_page=limit, track='classic_impact')


def select_next_paper(track='auto', db=None):
    """Seleciona o próximo paper inédito para a trilha escolhida (nunca repete papers do HistoryDB)."""
    history = db or HistoryDB()
    chosen_track = history.get_next_track() if track == 'auto' else track

    fetchers = {
        'daily_hot': fetch_daily_hot_candidates,
        'recent_5y': fetch_recent_5y_candidates,
        'classic_impact': fetch_classic_impact_candidates,
    }
    if chosen_track not in fetchers:
        raise ValueError(f'Trilha inválida: {chosen_track}. Use: {list(fetchers.keys())}')

    candidates = fetchers[chosen_track]()
    for cand in candidates:
        if not history.is_already_seen(arxiv_id=cand['arxiv_id'], title=cand['title']):
            print(
                f"Curadoria [{chosen_track}]: selecionado {cand['arxiv_id']} — {cand['title']} "
                f"({cand['published_year']} | citas/upvotes={cand['citations']} | score={cand['impact_score']})"
            )
            return cand

    raise RuntimeError(
        f'Nenhum paper inédito encontrado na trilha "{chosen_track}" '
        f'(todos os {len(candidates)} candidatos já estão no histórico).'
    )
