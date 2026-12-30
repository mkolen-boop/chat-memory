"""Supabase storage: the message log and one profile row per user."""
from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger(__name__)


def _url() -> str:
    return os.getenv("SUPABASE_URL", "").rstrip("/")


def _headers() -> dict:
    key = os.getenv("SUPABASE_KEY", "")
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


_PROFILE_SELECT = "total_exchanges,conversation_summary"


async def load_profile(chat_id: int) -> dict:
    """Return the profile row, or {} if there is none."""
    base = _url()
    if not base:
        return {}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                f"{base}/rest/v1/user_profiles",
                headers=_headers(),
                params={"chat_id": f"eq.{chat_id}", "select": _PROFILE_SELECT},
            )
            data = r.json()
            if isinstance(data, list) and data:
                return data[0]
    except Exception as exc:
        log.warning("load_profile failed: %s", exc)
    return {}


async def delete_profile(chat_id: int) -> None:
    """Delete the user_profiles row for this user."""
    base = _url()
    if not base:
        return
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            await client.delete(
                f"{base}/rest/v1/user_profiles",
                headers=_headers(),
                params={"chat_id": f"eq.{chat_id}"},
            )
    except Exception as exc:
        log.warning("delete_profile failed: %s", exc)


async def delete_conversation(chat_id: int) -> None:
    """Delete all conversation_log rows for this user."""
    base = _url()
    if not base:
        return
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            await client.delete(
                f"{base}/rest/v1/conversation_log",
                headers=_headers(),
                params={"chat_id": f"eq.{chat_id}"},
            )
    except Exception as exc:
        log.warning("delete_conversation failed: %s", exc)


async def log_message(chat_id: int, role: str, message: str) -> None:
    """Append a message (role='user' or 'assistant') to the conversation_log table."""
    base = _url()
    if not base:
        return
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            await client.post(
                f"{base}/rest/v1/conversation_log",
                headers=_headers(),
                json={"chat_id": chat_id, "role": role, "message": message},
            )
    except Exception as exc:
        log.warning("log_message failed: %s", exc)


async def load_conversation(chat_id: int, limit: int = 80, since: str | None = None) -> list[dict]:
    """Return the last N messages (both sides) in chronological order.

    If `since` (ISO timestamp) is given, returns messages with created_at >= since
    (used to summarize a whole stretch of conversation at once).
    """
    base = _url()
    if not base:
        return []
    try:
        params = {
            "chat_id": f"eq.{chat_id}",
            "select": "role,message,created_at",
            "order": "created_at.desc",
            "limit": str(limit),
        }
        if since:
            params["created_at"] = f"gte.{since}"
            params["limit"] = "500"  # a manual pause can span many messages
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                f"{base}/rest/v1/conversation_log",
                headers=_headers(),
                params=params,
            )
            data = r.json()
            if isinstance(data, list):
                return [{"role": row["role"], "message": row["message"], "created_at": row.get("created_at")} for row in reversed(data)]
    except Exception as exc:
        log.warning("load_conversation failed: %s", exc)
    return []


async def save_profile(
    chat_id: int,
    total_exchanges: int | None = None,
    username: str | None = None,
    conversation_summary: str | None = None,
) -> None:
    """Upsert the exchange count and conversation summary."""
    base = _url()
    if not base:
        return
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            payload: dict = {"chat_id": chat_id}
            if total_exchanges is not None:
                payload["total_exchanges"] = total_exchanges
            if username is not None:
                payload["username"] = username
            if conversation_summary is not None:
                payload["conversation_summary"] = conversation_summary
            r = await client.post(
                f"{base}/rest/v1/user_profiles",
                headers={**_headers(), "Prefer": "resolution=merge-duplicates"},
                json=payload,
            )
            if r.status_code >= 400:
                log.warning("save_profile Supabase error %s: %s | payload keys: %s", r.status_code, r.text, list(payload.keys()))
    except Exception as exc:
        log.warning("save_profile failed: %s", exc)
