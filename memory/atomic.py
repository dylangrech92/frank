from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from memory import anchor as _anchor

KINDS = ("project", "convention", "discovery", "misc")

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _escape_fts_query(query: str) -> str:
    tokens = [t for t in query.replace('"', " ").split() if t]
    if not tokens:
        return '""'
    return " OR ".join('"' + t + '"' for t in tokens)


if TYPE_CHECKING:
    from memory.recall import MemoryContext  # type: ignore[attr-defined]


def remember(
    ctx: "MemoryContext",
    kind: str,
    key: str,
    value: str,
    *,
    salience_floor: float = 0.1,
    d_base: float = 0.3,
    now: str | None = None,
    anchor_path: str | None = None,
    anchor_symbol: str | None = None,
    anchor_hash: str | None = None,
    learned_commit: str | None = None,
    confidence: float = 0.5,
    source: str = "legacy",
) -> int:
    if kind not in KINDS:
        raise ValueError(f"Unknown facts kind {kind!r}; allowed: {KINDS}")

    now = now or _now_iso()
    conn = ctx.store.conn

    conn.execute(
        """
        UPDATE facts
        SET valid_to = ?, active = 0
        WHERE kind = ? AND key = ? AND valid_to IS NULL AND active = 1 AND deleted_at IS NULL
        """,
        (now, kind, key),
    )

    cur = conn.execute(
        """
        INSERT INTO facts(
            kind, key, value,
            salience_floor, d_base, retrieval_weight,
            first_seen_at, last_confirmed_at, last_accessed_at,
            valid_from, valid_to, active, deleted_at,
            anchor_path, anchor_symbol, anchor_hash, learned_commit, confidence, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, NULL, ?, ?, ?, ?, ?, ?)
        """,
        (
            kind,
            key,
            value,
            salience_floor,
            d_base,
            1.0,
            now,
            now,
            None,
            now,
            anchor_path,
            anchor_symbol,
            anchor_hash,
            learned_commit,
            confidence,
            source,
        ),
    )
    new_id = cur.lastrowid

    conn.execute(
        "INSERT INTO facts_fts(rowid, key, value, kind) VALUES (?, ?, ?, ?)",
        (new_id, key, value, kind),
    )

    if ctx.store.vec_enabled and ctx.embedder.available:
        try:
            import sqlite_vec  # noqa: F811

            _vec_ok = True
        except (ImportError, ModuleNotFoundError):
            _vec_ok = False

        key_emb = ctx.embedder.embed(key)
        val_emb = ctx.embedder.embed(value)

        if key_emb is not None and _vec_ok:
            conn.execute(
                "INSERT INTO facts_key_vec(rowid, embedding) VALUES (?, ?)",
                (new_id, sqlite_vec.serialize_float32(key_emb)),
            )

        if val_emb is not None and _vec_ok:
            conn.execute(
                "INSERT INTO facts_value_vec(rowid, embedding) VALUES (?, ?)",
                (new_id, sqlite_vec.serialize_float32(val_emb)),
            )

    conn.commit()
    return new_id


def forget(
    ctx: "MemoryContext",
    key: str,
    kind: str | None = None,
    *,
    now: str | None = None,
) -> int:
    now = now or _now_iso()
    conn = ctx.store.conn

    if kind is not None:
        live_rows = conn.execute(
            "SELECT id, key, value, kind FROM facts WHERE key = ? AND kind = ? AND valid_to IS NULL AND active = 1 AND deleted_at IS NULL",
            (key, kind),
        ).fetchall()
    else:
        live_rows = conn.execute(
            "SELECT id, key, value, kind FROM facts WHERE key = ? AND valid_to IS NULL AND active = 1 AND deleted_at IS NULL",
            (key,),
        ).fetchall()

    if not live_rows:
        return 0

    ids = [r["id"] for r in live_rows]
    placeholders = ",".join(str(i) for i in ids)

    conn.execute(
        f"UPDATE facts SET deleted_at = ?, active = 0, valid_to = COALESCE(valid_to, ?) WHERE id IN ({placeholders})",
        (now, now),
    )

    for r in live_rows:
        rid, rkey, rval = r["id"], r["key"], r["value"]
        fts_kind = r["kind"]
        conn.execute(
            "INSERT INTO facts_fts(facts_fts, rowid, key, value, kind) VALUES('delete', ?, ?, ?, ?)",
            (rid, rkey, rval, fts_kind),
        )

    if ctx.store.vec_enabled:
        conn.execute(f"DELETE FROM facts_key_vec WHERE rowid IN ({placeholders})")
        conn.execute(f"DELETE FROM facts_value_vec WHERE rowid IN ({placeholders})")

    conn.commit()
    return len(ids)


def recall_facts(ctx: "MemoryContext", query: str, limit: int) -> list[dict]:
    now = _now_iso()
    conn = ctx.store.conn

    s_fts_rows: list[tuple[int, float]] = []
    s_vec_rows: dict[int, float] = {}

    fts_query = _escape_fts_query(query)
    try:
        fts_results = conn.execute(
            f"SELECT rowid, bm25(facts_fts) AS b FROM facts_fts WHERE facts_fts MATCH ?",
            (fts_query,),
        ).fetchall()

        bm25_values = [r["b"] for r in fts_results]
        if bm25_values:
            b_min = min(bm25_values)
            b_max = max(bm25_values)
            for r in fts_results:
                raw = r["b"]
                if b_max == b_min:
                    s_fts = 1.0
                else:
                    s_fts = (b_max - raw) / (b_max - b_min)
                s_fts = max(0.0, min(1.0, float(s_fts)))
                s_fts_rows.append((r["rowid"], s_fts))
    except Exception:
        pass

    if ctx.store.vec_enabled and ctx.embedder.available:
        qv = ctx.embedder.embed(query)
        if qv is not None:
            try:
                import sqlite_vec

                vec_bytes = sqlite_vec.serialize_float32(qv)

                vec_results = conn.execute(
                    """
                    SELECT rowid, distance FROM facts_value_vec
                    WHERE embedding MATCH ? ORDER BY distance LIMIT ?
                    """,
                    (vec_bytes, limit * 4),
                ).fetchall()

                dist_values = [r["distance"] for r in vec_results]
                if dist_values:
                    d_min = min(dist_values)
                    d_max = max(dist_values)
                    for r in vec_results:
                        dist = r["distance"]
                        if d_min == d_max:
                            s_vec = 1.0 / (1.0 + abs(dist))
                        else:
                            normalised = (dist - d_min) / (d_max - d_min)
                            s_vec = 1.0 - float(normalised) * 0.999
                        s_vec = max(0.0, min(1.0, s_vec))
                        s_vec_rows[r["rowid"]] = round(s_vec, 6)
            except (ImportError, ModuleNotFoundError):
                pass

    if not s_fts_rows and not s_vec_rows:
        return []

    all_ids = set()
    if s_fts_rows:
        all_ids.update(rowid for rowid, _ in s_fts_rows)
    all_ids.update(s_vec_rows.keys())

    placeholders = ",".join(str(i) for i in all_ids)
    facts_map: dict[int, sqlite3.Row] = {
        r["id"]: r
        for r in conn.execute(
            f"""
            SELECT id, kind, key, value, valid_from, salience_floor, d_base,
                   anchor_path, anchor_symbol, anchor_hash, learned_commit,
                   confidence, source
            FROM facts
            WHERE id IN ({placeholders})
              AND valid_to IS NULL AND deleted_at IS NULL AND active = 1
            """,
        ).fetchall()
    }

    s_fts_map = dict(s_fts_rows)
    relevance: dict[int, float] = {}
    for rid in facts_map:
        s_val = max(
            s_fts_map.get(rid, 0.0),
            s_vec_rows.get(rid, 0.0),
        )
        if s_val > 0:
            relevance[rid] = s_val

    if not relevance:
        return []

    max_rel = max(relevance.values())
    if max_rel > 0:
        rel_threshold = 0.15 * max_rel
    else:
        rel_threshold = 0.0
    relevance = {rid: s for rid, s in relevance.items() if s >= rel_threshold}

    hash_cache: dict[str, str | None] = {}
    stale_map: dict[int, bool] = {}
    scored = []
    for rid, rel in relevance.items():
        row = facts_map[rid]
        anchor_path = row["anchor_path"]
        stale = _anchor.is_stale(anchor_path, row["anchor_hash"], cache=hash_cache)
        stale_map[rid] = stale
        fresh = 0.0 if stale else 1.0
        confidence = row["confidence"] if row["confidence"] is not None else 0.5
        final_score = rel + 0.15 * confidence + 0.15 * fresh
        if stale:
            final_score *= 0.4
        scored.append((rid, final_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    scored = scored[:limit]

    results: list[dict] = []
    ret_ids = []
    for rid, final_score in scored:
        row = facts_map[rid]
        kind_val = row["kind"]
        key_val = row["key"]
        value_val = row["value"]
        valid_from = row["valid_from"] or now
        anchor_path = row["anchor_path"]
        stale = stale_map.get(rid, False)
        text = f"[{kind_val}] {key_val}: {value_val}  (recorded {valid_from[:10]})"
        if stale:
            commit_val = row["learned_commit"]
            when = f" @{commit_val}" if commit_val else ""
            text += f"  ⚠ may be stale (code at {anchor_path} changed since learned{when})"
        results.append({
            "layer": "facts",
            "id": rid,
            "kind": kind_val,
            "key": key_val,
            "value": value_val,
            "valid_from": valid_from,
            "score": round(final_score, 6),
            "text": text,
            "anchor_path": anchor_path,
            "anchor_symbol": row["anchor_symbol"],
            "anchor_hash": row["anchor_hash"],
            "learned_commit": row["learned_commit"],
            "confidence": row["confidence"],
            "source": row["source"],
            "stale": stale,
        })
        ret_ids.append(rid)

    if ret_ids:
        ids_pl = ",".join(str(i) for i in ret_ids)
        try:
            conn.execute(
                f"UPDATE facts SET last_accessed_at = ? WHERE id IN ({ids_pl})",
                (now,),
            )
            conn.commit()
        except Exception:
            pass

    return results
