import logging
import sqlite3
import struct
from pathlib import Path
from typing import cast

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).with_name("providers.sqlite")

_GAP = 0.10
_MAX = 2
_K = 30
_TOP_N = 3
_MIN_SCORE = 0.50
WEAK_SCORE = 0.60


def connect() -> sqlite3.Connection:
    import sqlite_vec

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    return conn


def route_query(query: str) -> list[dict[str, object]]:
    try:
        from runtime.search.embedding import shared_embedder
        vec = shared_embedder().embed(query)
    except Exception as e:
        logger.warning('[SEARCH] embedding failed: %s', e)
        return []
    if vec is None:
        logger.warning('[SEARCH] embedding unavailable')
        return []

    try:
        conn = connect()
        try:
            hits = conn.execute(
                "SELECT rowid, distance FROM example_embeddings "
                "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (struct.pack(f"{len(vec)}f", *vec), _K),
            ).fetchall()

            id_to_provider = dict(conn.execute(
                "SELECT pe.id, p.name FROM provider_examples pe "
                "JOIN providers p ON p.id = pe.provider_id"
            ).fetchall())
        finally:
            conn.close()
    except Exception as e:
        logger.warning('[SEARCH] routing query failed: %s', e)
        return []

    if not hits:
        return []

    scores: dict[str, list[float]] = {}
    for rowid, distance in hits:
        name = id_to_provider.get(rowid)
        if name:
            scores.setdefault(name, []).append(max(0.0, 1.0 - distance / 2.0))

    if not scores:
        return []

    ranked: list[dict[str, object]] = sorted(
        [{'name': n, 'score': round(sum(sorted(s, reverse=True)[:_TOP_N]) / min(len(s), _TOP_N), 4)}
         for n, s in scores.items()],
        key=lambda p: cast("float", p['score']), reverse=True,
    )

    top = cast("float", ranked[0]['score'])
    if top < _MIN_SCORE:
        logger.info('[SEARCH] routing_miss query="%s" top=%.3f', query, top)
        return []

    selected = [p for p in ranked if cast("float", p['score']) >= top - _GAP][:_MAX]
    logger.info('[SEARCH] routed "%s" → %s', query, [(p['name'], p['score']) for p in selected])
    return selected


def load_providers() -> dict[str, dict[str, object]]:
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM providers WHERE enabled = 1").fetchall()
    finally:
        conn.close()
    return {row["name"]: dict(row) for row in rows}
