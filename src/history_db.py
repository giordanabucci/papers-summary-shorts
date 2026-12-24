import os
import re
import sqlite3
from datetime import datetime, timezone

DEFAULT_DB_PATH = 'data/papers_history.db'
DEFAULT_TRACK_ROTATION = ('daily_hot', 'recent_5y', 'classic_impact')
ACTIVE_STATUSES = ('queued', 'generating', 'ready', 'published')


def canonicalize_arxiv_id(raw):
    """Extrai o ID canônico do arXiv sem sufixo de versão (ex.: '2612.39769v2' -> '2612.39769')."""
    if not raw:
        return None
    s = str(raw).strip()
    m = re.search(r'(\d{4}\.\d{4,5})(?:v\d+)?', s)
    if m:
        return m.group(1)
    # Suporte a IDs antigos (ex.: cs/0112017v1)
    m_old = re.search(r'([a-z-]+/\d{7})(?:v\d+)?', s, re.IGNORECASE)
    if m_old:
        return m_old.group(1).lower()
    return None


def normalize_title(title):
    """Normaliza título para deduplicação independente de caixa ou pontuação."""
    return re.sub(r'[^a-z0-9]+', ' ', (title or '').lower()).strip()


class HistoryDB:
    """Banco SQLite leve para deduplicação definitiva e rastreamento de estado dos papers."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or '.', exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_arxiv_id TEXT UNIQUE,
                    normalized_title TEXT UNIQUE,
                    title TEXT NOT NULL,
                    published_year INTEGER,
                    track TEXT,
                    impact_score REAL DEFAULT 0.0,
                    citations INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'queued',
                    url TEXT,
                    output_video TEXT,
                    youtube_video_id TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.commit()

    def is_already_seen(self, arxiv_id=None, title=None, include_failed=False):
        """Retorna True se o paper já foi processado/enfileirado (nunca repete)."""
        canon_id = canonicalize_arxiv_id(arxiv_id) if arxiv_id else None
        norm_title = normalize_title(title) if title else None
        if not canon_id and not norm_title:
            return False

        statuses = ACTIVE_STATUSES + (('failed', 'skipped') if include_failed else ())
        placeholders = ','.join('?' for _ in statuses)

        clauses = []
        params = []
        if canon_id:
            clauses.append('canonical_arxiv_id = ?')
            params.append(canon_id)
        if norm_title:
            clauses.append('normalized_title = ?')
            params.append(norm_title)

        query = f"SELECT 1 FROM papers WHERE ({' OR '.join(clauses)}) AND status IN ({placeholders}) LIMIT 1"
        params.extend(statuses)

        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
            return row is not None

    def record_paper(
        self,
        title,
        arxiv_id=None,
        published_year=None,
        track='manual',
        impact_score=0.0,
        citations=0,
        status='generating',
        url=None,
    ):
        """Registra ou atualiza um paper no banco de histórico."""
        now = datetime.now(timezone.utc).isoformat()
        canon_id = canonicalize_arxiv_id(arxiv_id) if arxiv_id else None
        norm_title = normalize_title(title)

        with self._connect() as conn:
            existing = None
            if canon_id:
                existing = conn.execute(
                    'SELECT id FROM papers WHERE canonical_arxiv_id = ?', (canon_id,)
                ).fetchone()
            if existing is None and norm_title:
                existing = conn.execute(
                    'SELECT id FROM papers WHERE normalized_title = ?', (norm_title,)
                ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE papers
                    SET status = ?, track = COALESCE(?, track),
                        impact_score = ?, citations = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, track, float(impact_score or 0.0), int(citations or 0), now, existing['id']),
                )
                conn.commit()
                return existing['id']

            cur = conn.execute(
                """
                INSERT INTO papers (
                    canonical_arxiv_id, normalized_title, title, published_year,
                    track, impact_score, citations, status, url, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canon_id,
                    norm_title,
                    title.strip(),
                    published_year,
                    track,
                    float(impact_score or 0.0),
                    int(citations or 0),
                    status,
                    url,
                    now,
                    now,
                ),
            )
            conn.commit()
            return cur.lastrowid

    def update_status(
        self,
        arxiv_id=None,
        title=None,
        status='ready',
        output_video=None,
        youtube_video_id=None,
        error_message=None,
    ):
        now = datetime.now(timezone.utc).isoformat()
        canon_id = canonicalize_arxiv_id(arxiv_id) if arxiv_id else None
        norm_title = normalize_title(title) if title else None

        clauses, params = [], []
        if canon_id:
            clauses.append('canonical_arxiv_id = ?')
            params.append(canon_id)
        if norm_title:
            clauses.append('normalized_title = ?')
            params.append(norm_title)
        if not clauses:
            return

        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE papers
                SET status = ?,
                    output_video = COALESCE(?, output_video),
                    youtube_video_id = COALESCE(?, youtube_video_id),
                    error_message = COALESCE(?, error_message),
                    updated_at = ?
                WHERE {' OR '.join(clauses)}
                """,
                [status, output_video, youtube_video_id, error_message, now, *params],
            )
            conn.commit()

    def get_next_track(self, rotation=DEFAULT_TRACK_ROTATION):
        """Alterna automaticamente entre as trilhas com base no último paper ativo."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT track FROM papers
                WHERE track IN ({}) AND status IN ('queued', 'generating', 'ready', 'published')
                ORDER BY id DESC LIMIT 1
                """.format(','.join('?' for _ in rotation)),
                list(rotation),
            ).fetchone()

        if not row or row['track'] not in rotation:
            return rotation[0]
        idx = rotation.index(row['track'])
        return rotation[(idx + 1) % len(rotation)]

    def list_papers(self, limit=25):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, canonical_arxiv_id, title, published_year, track,
                       citations, impact_score, status, output_video, created_at
                FROM papers
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_status_counts(self):
        with self._connect() as conn:
            rows = conn.execute(
                'SELECT status, COUNT(*) AS cnt FROM papers GROUP BY status'
            ).fetchall()
            return {r['status']: r['cnt'] for r in rows}

    def get_next_ready_paper(self):
        """Retorna o vídeo pronto mais antigo da fila (FIFO) para publicação."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM papers
                WHERE status = 'ready' AND output_video IS NOT NULL
                ORDER BY id ASC
                LIMIT 1
                """
            ).fetchone()
            return dict(row) if row else None
