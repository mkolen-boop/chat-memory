"""When each memory is written and read. Two calls: recall() before the reply, remember() after."""
from __future__ import annotations

import asyncio
import json
import logging

import vector_memory
from store import load_conversation, save_profile
from summary_memory import SummaryMemory

log = logging.getLogger(__name__)


async def recall(agent: SummaryMemory, chat_id: int, history: list[dict], current_summary: str | None) -> str:
    """Memory block for the system prompt. history: [{"role", "content"}], newest last."""
    facts_context = await vector_memory.get_memory(
        str(chat_id), query=vector_memory.build_query(history, n=3), live=True)
    return agent._build_memory_block(current_summary or "", facts_context)


async def remember(
    agent: SummaryMemory,
    chat_id: int,
    current_summary: str | None,
    new_total_exchanges: int,
) -> None:
    """Call after every exchange, in the background. Both sides must already be in the message log."""
    try:
        new_summary: str | None = None

        # ── Summary update every 3 exchanges ──
        if new_total_exchanges % 3 == 0:
            recent_conv = await load_conversation(chat_id, limit=9)
            if recent_conv:
                new_summary, *_ = await agent.generate_conversation_summary(recent_conv, current_summary)
                log.info("Conversation summary updated for %s (%d chars)", chat_id, len(new_summary))

        # ── Every 9 exchanges: push delta to vector memory, compact, save new baseline ──
        if new_total_exchanges % 9 == 0 and new_summary:
            try:
                _sd = json.loads(new_summary)
                _cur_facts = _sd.get("facts") or ""
                _cur_agent = _sd.get("agent") or ""
                _base_facts = _sd.get("_rag_facts") or ""
                _base_agent = _sd.get("_rag_agent") or ""

                def _delta(current: str, baseline: str) -> str:
                    if not current:
                        return ""
                    if not baseline:
                        return current
                    base_set = {f.strip() for f in baseline.split(",") if f.strip()}
                    out, seen = [], set()
                    for f in current.split(","):
                        f = f.strip()
                        if f and f not in base_set and f not in seen:
                            seen.add(f)
                            out.append(f)
                    return ", ".join(out)

                _d_facts = _delta(_cur_facts, _base_facts)
                _d_agent = _delta(_cur_agent, _base_agent)
                log.info("Memory delta for %s | facts_delta=%r | agent_delta=%r", chat_id, _d_facts[:120] if _d_facts else "", _d_agent[:120] if _d_agent else "")
                if _d_facts or _d_agent:
                    asyncio.create_task(vector_memory.push_facts_to_graph(str(chat_id), _d_facts, _d_agent))
                else:
                    log.info("Memory delta empty — nothing to push for %s", chat_id)
            except Exception:
                log.warning("push_facts_to_graph prep failed for %s", chat_id)

            new_summary = await agent.compact_summary(new_summary)
            log.info("Compact summary done for %s (%d chars)", chat_id, len(new_summary))

            try:
                _sd_after = json.loads(new_summary)
                _sd_after["_rag_facts"] = _sd_after.get("facts") or ""
                _sd_after["_rag_agent"] = _sd_after.get("agent") or ""
                new_summary = json.dumps(_sd_after, ensure_ascii=False)
            except Exception:
                pass

        await save_profile(
            chat_id, new_total_exchanges, conversation_summary=new_summary,
        )
    except Exception:
        log.exception("remember failed for %s", chat_id)
