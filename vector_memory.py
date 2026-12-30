"""Long-term memory: facts in Postgres + pgvector, found again by meaning.

A fact is stored verbatim and comes back verbatim. Retrieval is hybrid:
embeddings for paraphrase, keyword for names/rare words, merged with RRF.
Tables and the search function are in schema.sql.
"""
from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger(__name__)

_EMBED_MODEL = "text-embedding-3-large"
_EMBED_DIM = 3072
_TABLE = "facts"
_RPC = "match_facts"

# Max cosine distance for a fact to count as relevant. Measured offline: correct
# answers landed ~0.35–0.60, noise ~0.63+. Tune it on your own logs.
_MAX_DIST = float(os.getenv("MEMORY_MAX_DIST", "0.62"))

# Candidate gate for dedup: vector NARROWS to nearby stored facts (this distance),
# then the LLM DECIDES dup/update/new by meaning. Loose on purpose — better hand the
# model a few extra neighbours than miss a reworded duplicate. Measured: duplicates
# land ≤0.22, distinct facts ≥0.47, so 0.5 catches paraphrases without flooding.
_DEDUP_DIST = float(os.getenv("MEMORY_DEDUP_DIST", "0.5"))


def _url() -> str:
    return os.getenv("SUPABASE_URL", "").rstrip("/")


def _headers() -> dict:
    key = os.getenv("SUPABASE_KEY", "")
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


async def _embed(texts: list[str]) -> list[list[float]]:
    """Embed in one call. [] on any failure — memory must never break the chat."""
    if not texts:
        return []
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        r = await client.embeddings.create(model=_EMBED_MODEL, input=texts)
        return [d.embedding for d in r.data]
    except Exception as exc:
        log.warning("MEMORY embed failed (%d texts): %s", len(texts), exc)
        return []


import re as _re

# Service noise that carries no meaning into the embedding: leading timestamps
# "[19:07] " and a quoted-reply marker "[Replying to: \"...\"]". Match them to your own.
_TS = _re.compile(r"\[\d{1,2}:\d{2}\]\s*")
_REPLY = _re.compile(r'\[Replying to[^\]]*\]\s*')


def build_query(history: list[dict], n: int = 3) -> str:
    """Search query: the last n messages, newest first, cleaned of service markers.

    Kept separate from the reply prompt, so the reply is untouched no matter what this does.
    """
    msgs = [(m.get("content") or "") for m in history[-n:]]
    joined = " ".join(reversed(msgs))
    joined = _TS.sub("", joined)
    joined = _REPLY.sub("", joined)
    return joined.strip()[:399]


def _split_comma(blob: str) -> list[str]:
    """Fallback: naive comma split. A fact with an inner comma fragments."""
    return [p.strip() for p in (blob or "").split(",") if len(p.strip()) > 2]


_MODEL = "gpt-4o-mini"


async def _call_json(prompt: str) -> dict:
    """One gpt-4o-mini JSON call. Raises on failure so the caller can fall back."""
    from openai import AsyncOpenAI
    import json
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
    r = await client.chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(r.choices[0].message.content)


async def _split_to_facts(user: str, agent: str) -> tuple[list[str], list[str]]:
    """Turn the raw delta into whole, self-contained facts as {user:[...], agent:[...]}.

    Reassembles fragments the extractor left broken ('studying to be' + 'an architect'
    → one fact), drops meaningless stubs it can't complete ('works'). On failure
    falls back to a plain comma split, so the path always produces something.
    """
    if not (user or agent):
        return [], []
    prompt = (
        "Split the fragment into separate facts. Each fact is one complete thought or topic.\n"
        "- Keep connected pieces of one topic (one trip, story or plan) TOGETHER in one fact, "
        "don't break them into small scraps. When the topic changes, start a new fact.\n"
        "- Don't translate, don't invent, don't add anything of your own. Don't lose details.\n"
        "- user is about the user, agent is about the agent. Don't mix them up.\n"
        'Return strictly JSON: {"user": [...], "agent": [...]}.\n\n'
        f"Fragment:\n  user: {user or '∅'}\n  agent: {agent or '∅'}"
    )
    try:
        data = await _call_json(prompt)
        h = [str(x).strip() for x in data.get("user", []) if str(x).strip()]
        e = [str(x).strip() for x in data.get("agent", []) if str(x).strip()]
        return h, e
    except Exception as exc:
        log.warning("MEMORY split failed, falling back to comma: %s", exc)
        return _split_comma(user), _split_comma(agent)


async def _nearby_stored(client: httpx.AsyncClient, session_id: str, vec: list[float]) -> list[dict]:
    """VECTOR step: up to 5 already-stored facts within _DEDUP_DIST of this one — the
    only plausible duplicates. Narrows the field so the LLM judges a handful, not the
    whole table. Returns [{subject, fact}]."""
    try:
        r = await client.post(
            f"{_url()}/rest/v1/rpc/{_RPC}",
            headers=_headers(),
            json={"p_chat_id": int(session_id), "p_query": "",
                  "p_embedding": vec, "p_max_dist": _DEDUP_DIST, "p_limit": 5},
        )
        if r.status_code >= 300:
            return []
        rows = r.json()
        return [{"subject": x.get("subject"), "fact": x.get("fact")}
                for x in rows if isinstance(x, dict) and x.get("fact")] if isinstance(rows, list) else []
    except Exception:
        return []


async def _dedup_decide(new_user: list[str], new_agent: list[str],
                        near: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """AI step: given the new facts and the nearby stored facts (vector-narrowed),
    decide what to actually write. Returns (keep_user, keep_agent, replaced), where
    `replaced` = exact texts of stored facts the new ones make obsolete (to delete).

    Catches BOTH duplicates against the table (near facts given) AND within the same
    batch (all new facts judged together). Supersede, not pile up: a fuller version
    replaces the old text instead of adding a near-copy. On failure keeps all new,
    supersedes nothing — a stray dup beats a lost fact."""
    if not (new_user or new_agent):
        return [], [], []
    # Skip the LLM only when there's genuinely nothing to compare: no neighbours AND
    # a single new fact. With 2+ new facts we still run it to catch in-batch dups.
    if not near and (len(new_user) + len(new_agent)) <= 1:
        return new_user, new_agent, []
    near_user = [c["fact"] for c in near if c.get("subject") == "user"]
    near_agent = [c["fact"] for c in near if c.get("subject") == "agent"]
    prompt = (
        "There are NEW facts (candidates to store) and SIMILAR facts that are already stored. "
        "Decide what should actually be stored. Rules:\n"
        "- If a new fact just repeats a stored one (the same information, even "
        "in other words), do NOT include it.\n"
        "- If a new fact is a fuller or updated version of a stored one, include "
        "the NEW fact and add the exact text of the outdated stored one to \"replaced\".\n"
        "- If a new fact has information that the stored ones don't, include it as is.\n"
        "- Remove repeats among the new facts too, keep the fullest one.\n"
        "- Don't rewrite anything, return the texts word for word as given.\n"
        "- user is about the user, agent is about the agent.\n"
        'Return strictly JSON: {"user": [...], "agent": [...], "replaced": [...]}.\n\n'
        f"NEW:\n  user: {new_user}\n  agent: {new_agent}\n\n"
        f"SIMILAR, already stored:\n  user: {near_user or '∅'}\n  agent: {near_agent or '∅'}"
    )
    try:
        data = await _call_json(prompt)
        h = [str(x).strip() for x in data.get("user", []) if str(x).strip()]
        e = [str(x).strip() for x in data.get("agent", []) if str(x).strip()]
        rep = [str(x).strip() for x in data.get("replaced", []) if str(x).strip()]
        return h, e, rep
    except Exception as exc:
        log.warning("MEMORY dedup decide failed (keeping all new): %s", exc)
        return new_user, new_agent, []


async def _existing_fact_texts(client: httpx.AsyncClient, session_id: str) -> set:
    """All fact texts already stored for this user — for the deterministic exact-dup
    check. Cheap single GET; catches byte-identical repeats before any embed/LLM."""
    try:
        r = await client.get(
            f"{_url()}/rest/v1/{_TABLE}",
            headers=_headers(),
            params={"chat_id": f"eq.{session_id}", "select": "fact", "limit": "1000"},
        )
        if r.status_code >= 300:
            return set()
        rows = r.json()
        return {x["fact"] for x in rows if isinstance(x, dict) and x.get("fact")} if isinstance(rows, list) else set()
    except Exception:
        return set()


async def push_facts_to_graph(session_id: str, facts: str, agent_facts: str) -> None:
    """Store new facts: split delta → clean facts → VECTOR narrows nearby stored →
    AI decides dup/update/new → supersede old + insert new. Logs the raw delta, parsed
    facts, dedup decision, and the REAL insert status.
    """
    if not _url():
        return
    log.info("MEMORY push %s\n  RAW user: %s\n  RAW agent: %s",
             session_id, (facts or "∅")[:400], (agent_facts or "∅")[:400])
    if not (facts or agent_facts):
        return
    try:
        user, agent = await _split_to_facts(facts, agent_facts)   # delta → clean facts array
        log.info("MEMORY facts for %s → user %s | agent %s", session_id, user, agent)

        items = [("user", f) for f in user] + [("agent", f) for f in agent]
        if not items:
            log.info("MEMORY push %s: no facts", session_id)
            return

        async with httpx.AsyncClient(timeout=20) as client:
            # ── BYTE-CHECK: drop facts already stored verbatim for THIS user (no embed/LLM) ──
            existing = await _existing_fact_texts(client, session_id)
            _before = len(items)
            items = [(s, f) for (s, f) in items if f not in existing]
            if len(items) < _before:
                log.info("MEMORY byte-dedup %s: %d → %d (exact copies dropped)", session_id, _before, len(items))
            if not items:
                log.info("MEMORY push %s: everything already stored, nothing new", session_id)
                return

            vectors = await _embed([f for _, f in items])
            if not vectors:
                log.warning("MEMORY push %s: embed failed, nothing stored", session_id)
                return
            vec_by_text = {f: v for (_, f), v in zip(items, vectors)}

            # ── VECTOR: gather nearby stored facts for the whole batch ──
            near, seen = [], set()
            for (_subj, fact), vec in zip(items, vectors):
                for c in await _nearby_stored(client, session_id, vec):
                    key = (c["subject"], c["fact"])
                    if key not in seen:
                        seen.add(key)
                        near.append(c)

            # ── AI: decide keep / dup / supersede — on the BYTE-FILTERED facts, not the
            # originals (else a byte-dropped exact dup sneaks back in via the keep path) ──
            user_f = [f for (s, f) in items if s == "user"]
            agent_f = [f for (s, f) in items if s == "agent"]
            keep_user, keep_agent, replaced = await _dedup_decide(user_f, agent_f, near)
            log.info("MEMORY dedup for %s → keep user %s | agent %s | replaced %s",
                     session_id, keep_user, keep_agent, replaced or "—")

            keep = [("user", f) for f in keep_user] + [("agent", f) for f in keep_agent]
            if not keep and not replaced:
                log.info("MEMORY push %s: all duplicates, nothing stored", session_id)
                return

            # supersede: drop the stored facts the new ones make obsolete
            for old in replaced:
                await client.delete(
                    f"{_url()}/rest/v1/{_TABLE}", headers=_headers(),
                    params={"chat_id": f"eq.{session_id}", "fact": f"eq.{old}"},
                )

            if not keep:
                log.info("MEMORY push %s: superseded %d, nothing new to add", session_id, len(replaced))
                return

            # embed any kept fact whose vector we don't already have (LLM reworded it)
            missing = [f for _, f in keep if f not in vec_by_text]
            if missing:
                for f, v in zip(missing, await _embed(missing)):
                    vec_by_text[f] = v

            rows = [{"chat_id": int(session_id), "subject": s, "fact": f, "embedding": vec_by_text[f]}
                    for s, f in keep if f in vec_by_text]
            if not rows:
                return
            resp = await client.post(f"{_url()}/rest/v1/{_TABLE}", headers=_headers(), json=rows)
            if resp.status_code >= 300:
                log.warning("MEMORY insert FAILED for %s: HTTP %s — %s",
                            session_id, resp.status_code, resp.text[:400])
                return
        log.info("MEMORY stored %d for %s (HTTP %s, superseded %d): %s",
                 len(rows), session_id, resp.status_code, len(replaced), [r["fact"] for r in rows])
    except Exception as exc:
        log.warning("MEMORY push failed for %s: %s", session_id, exc)


async def get_memory(session_id: str, query: str = "", live: bool = False) -> str:
    """Retrieval. ALWAYS logs the trace (query + each fact with its cosine distance).
    Returns the formatted facts only when live=True; otherwise "" (log only), so you
    can watch what it would find before letting it into the prompt.
    Identical facts are collapsed, so the model never sees the same thing twice even
    if duplicate rows still sit in the table.
    """
    if not query or not _url():
        return ""
    try:
        vectors = await _embed([query])
        if not vectors:
            return ""
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.post(
                f"{_url()}/rest/v1/rpc/{_RPC}",
                headers=_headers(),
                json={"p_chat_id": int(session_id), "p_query": query,
                      "p_embedding": vectors[0], "p_max_dist": _MAX_DIST, "p_limit": 12},
            )
            if r.status_code >= 300:
                log.warning("MEMORY query FAILED for %s: HTTP %s — %s",
                            session_id, r.status_code, r.text[:200])
                return ""
            rows = r.json()
        if not isinstance(rows, list) or not rows:
            log.info("MEMORY query for %s: %r → 0 facts", session_id, query[:120])
            return ""
        # collapse identical facts (defends against dup rows still in the table)
        seen, uniq = set(), []
        for x in rows:
            f = (x.get("fact") or "").strip()
            k = " ".join(f.split()).lower()
            if f and k not in seen:
                seen.add(k)
                uniq.append(x)
        lines = []
        for x in uniq:
            d = x.get("distance")
            tag = f"{d:.3f}" if isinstance(d, (int, float)) else "kw"   # kw = keyword-only hit
            lines.append(f"   [{tag}] ({x.get('subject')}) {x.get('fact')}")
        log.info("MEMORY query for %s: %r → %d facts (%d unique)\n%s",
                 session_id, query[:120], len(rows), len(uniq), "\n".join(lines))
        if not live:
            return ""   # log only, not fed to the model
        return "\n".join(f"- {x.get('fact')}" for x in uniq)
    except Exception as exc:
        log.warning("MEMORY get failed for %s: %s", session_id, exc)
        return ""


async def delete_session(session_id: str) -> None:
    """Delete all stored facts of this chat."""
    if not _url():
        return
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            await client.delete(
                f"{_url()}/rest/v1/{_TABLE}",
                headers=_headers(),
                params={"chat_id": f"eq.{session_id}"},
            )
        log.info("MEMORY deleted for %s", session_id)
    except Exception as exc:
        log.warning("MEMORY delete failed for %s: %s", session_id, exc)
