"""Working memory: one JSON summary per chat, plus the prompts that maintain it.

{"facts": "...", "agent": "...", "2026-01-31": {"user_plans": "...", "agent_plans": "..."}}
"""
from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import re
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

_TZ = ZoneInfo(os.getenv("MEMORY_TZ", "UTC"))


class SummaryMemory:
    def __init__(self, llm=None):
        """llm: optional async fn(prompt, model) -> str. Default is the `claude` CLI."""
        self._llm = llm

    @staticmethod
    def _format_summary(summary: str) -> str:
        """Format date-keyed JSON summary into human-readable context for the prompt."""
        try:
            data = json.loads(summary)
            if not isinstance(data, dict):
                return summary
        except (json.JSONDecodeError, ValueError):
            return summary

        today = datetime.date.today()
        labels = {
            today.isoformat(): "Today",
            (today - datetime.timedelta(days=1)).isoformat(): "Yesterday",
            (today - datetime.timedelta(days=2)).isoformat(): "2 days ago",
            (today - datetime.timedelta(days=3)).isoformat(): "3 days ago",
        }
        _SKIP_KEYS = {"facts", "agent", "_rag_facts", "_rag_agent", "_bridge_facts", "_bridge_agent"}
        lines = []
        _user_facts = data.get("facts") or ""
        _agent_facts = data.get("agent") or ""
        if _user_facts:
            lines.append(f"What the user has already told you about themselves: {_user_facts}. This is a short portrait. You already know all of it, including details on each topic that are not shown here. Keep it as background, just understand who they are. Don't draw attention to it and don't ask about it.")
        if _agent_facts:
            lines.append(f"What you have already told the user about yourself: {_agent_facts}. This is what they already know about you (a short portrait). Don't repeat these facts as if for the first time. They don't know anything else about you.")
        else:
            lines.append("The user knows nothing about you yet. Don't talk about yourself as if you had already told them.")

        _cutoff = (today - datetime.timedelta(days=2)).isoformat()  # today + the two days before
        date_keys = sorted((k for k in data if k not in _SKIP_KEYS and k >= _cutoff), reverse=True)
        if date_keys:
            lines.append("Short-term plans and events, only for understanding the context. Compare the time of each plan with the current time: it has passed, is happening now or is still ahead. Don't bring them up as a topic and don't ask about them again.")
        for date_key in date_keys:
            label = labels.get(date_key, date_key)
            day_val = data[date_key]
            if isinstance(day_val, dict):
                parts = []
                if day_val.get("agent_plans"):
                    parts.append(f"You (you already mentioned this, don't repeat it as if for the first time): {day_val['agent_plans']}")
                if day_val.get("user_plans"):
                    parts.append(f"User (they already mentioned this, don't ask again, just know it): {day_val['user_plans']}")
                if parts:
                    lines.append(f"{label} — {' | '.join(parts)}")
            else:
                lines.append(f"{label}: {day_val}")

        return "\n".join(lines) if lines else summary

    def _build_memory_block(self, summary: str = "", facts_context: str = "") -> str:
        """Unified MEMORY block: summary facts + retrieved facts + usage rules."""
        parts = []
        if summary:
            formatted = self._format_summary(summary)
            if formatted:
                parts.append(formatted)
        if facts_context:
            parts.append(f"Stored facts related to the current topic:\n{facts_context}")
        if not parts:
            return ""
        arrows = (
            "→ If a fact fits what is being discussed, use it naturally. "
            "If it is about you, don't tell it as if for the first time. "
            "If it is about the user, don't ask about it, you already know it.\n"
            "→ If it doesn't fit, leave it out. If you need a new topic, pick one you haven't covered yet."
        )
        return "━━━ YOUR MEMORY OF THIS CONVERSATION ━━━\n" + "\n\n".join(parts) + "\n" + arrows

    async def _claude_p_text(self, prompt: str, model: str, timeout: int = 360) -> str:
        """Run `claude -p` subprocess and return raw stdout text. Uses /tmp as cwd to avoid CLAUDE.md auto-load."""
        if self._llm:
            return await self._llm(prompt, model)
        _env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        _env["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] = "1"
        proc = await asyncio.create_subprocess_exec(
            "claude", "--system-prompt", "", "--model", model, "--tools", "", "--strict-mcp-config", "-p", prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd="/tmp",
            env=_env,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        _stderr_text = stderr.decode()
        if proc.returncode != 0:
            log.warning("claude -p exited %d: %s", proc.returncode, _stderr_text[:200])
        _result = stdout.decode().strip()
        return _result

    async def generate_conversation_summary(
        self,
        recent_messages: list[dict],
        existing_summary: str | None = None,
    ) -> tuple[str, dict]:
        """Build a date-keyed summary dict: {date: today_events, ..., 'facts': permanent_facts}.

        Keeps 3 days + permanent facts. Each day is 1-2 sentences including temporary context.
        """
        # Parse existing — old plain string becomes facts for backward compat
        existing_dict: dict = {}
        if existing_summary:
            try:
                parsed = json.loads(existing_summary)
                if isinstance(parsed, dict):
                    existing_dict = parsed
                else:
                    existing_dict = {"facts": existing_summary}
            except (json.JSONDecodeError, ValueError):
                existing_dict = {"facts": existing_summary}

        today = datetime.date.today().isoformat()

        # Drop entries older than 3 days; bridge expires after one summary cycle (3 exchanges)
        cutoff = (datetime.date.today() - datetime.timedelta(days=3)).isoformat()
        _PERMANENT_KEYS = ("facts", "agent", "_rag_facts", "_rag_agent")
        existing_dict = {k: v for k, v in existing_dict.items() if k in _PERMANENT_KEYS or k >= cutoff}
        existing_dict.pop("_bridge_facts", None)
        existing_dict.pop("_bridge_agent", None)

        _facts_raw = existing_dict.get("facts")
        existing_facts = _facts_raw if isinstance(_facts_raw, str) else ""
        _agent_raw = existing_dict.get("agent")
        existing_agent = _agent_raw if isinstance(_agent_raw, str) else ""
        def _time_label(created_at: str | None) -> str:
            if not created_at:
                return ""
            try:
                dt = datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00")).astimezone(_TZ)
                h = dt.hour
                time_str = dt.strftime("%H:%M")
                if 6 <= h < 10:
                    period = "morning"
                elif 10 <= h < 19:
                    period = "daytime"
                elif 19 <= h < 24:
                    period = "evening"
                else:
                    period = "night"
                return f"[{period} {time_str}] "
            except Exception:
                return ""

        messages_block = "\n".join(
            f"{_time_label(m.get('created_at'))}AGENT WROTE: {m['message']}" if m['role'] == 'assistant'
            else f"{_time_label(m.get('created_at'))}USER WROTE: {m['message']}"
            for m in recent_messages
        )

        prompt = (
            "You build long-term memory for an AI chat agent. Another AI will read what you write to know what has already been discussed. Write down what matters for understanding and continuing the conversation.\n"
            "Important: there are two participants, the Agent and the User. Don't mix up who said what. Interpret facts through the context of the dialogue.\n"
            "Write the values in the language of the messages. Keep the JSON keys in English.\n\n"
            f"Latest messages:\n{messages_block}\n\n"
            "Return JSON:\n"
            '{"facts": "from the \'USER WROTE:\' lines: all facts about the user, comma-separated. If there is context, include it. Don\'t miss anything that fits. Do NOT record temporary or situational data: where they are right now or today (on the way somewhere, at home, etc.), mood, short-lived states, behavioural or emotional actions, or actions for today or the next few days (those go to user_plans). Don\'t put media content ([video]/[photo]/[gif]) here, it goes to user_plans. If there is nothing, null", '
            '"agent": "from the \'AGENT WROTE:\' lines: all facts about the agent, comma-separated. If there is context, include it. Don\'t miss anything that fits. Do NOT record temporary or situational data: where they are right now or today (at home, outside, etc.), weather, mood, short-lived states, behavioural or emotional actions, or actions for today or the next few days (those go to agent_plans). If there is nothing, null", '
            '"agent_plans": "only from the \'AGENT WROTE:\' lines: the agent\'s specific actions and plans for yesterday/today/tomorrow. Only if they explicitly said it happens yesterday/today/tomorrow, otherwise leave it out. Comma-separated. If there is context, include it. For each one write \'HH:MM - the plan\', where HH:MM is the time it was said in the chat. If they said when they will do it, add that time too. Do NOT write lasting facts about them. If there is nothing, null", '
            '"user_plans": "only from the \'USER WROTE:\' lines: the user\'s specific actions and plans for yesterday/today/tomorrow. Only if they explicitly said it happens yesterday/today/tomorrow, otherwise leave it out. Comma-separated. If there is context, include it. For each one write \'HH:MM - the plan\', where HH:MM is the time it was said in the chat. If they said when they will do it, add that time too. Do NOT write lasting facts about them. Also record media content ([video]/[photo]/[gif]) here as \'HH:MM - sent [media type]: the main thing in it\', in the language of the messages. If there is nothing, null"'
            "}\n"
            "JSON only, no explanations."
        )
        try:
            text = await self._claude_p_text(prompt, model="claude-sonnet-4-6")
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                raise ValueError("no JSON in summary response")
            data = json.loads(match.group())
            agent_plans = data.get("agent_plans")
            if isinstance(agent_plans, list):
                agent_plans = ", ".join(str(x) for x in agent_plans)
            user_plans = data.get("user_plans")
            if isinstance(user_plans, list):
                user_plans = ", ".join(str(x) for x in user_plans)
            log.info("Summary: facts=%r agent=%r plans=%r/%r", (data.get("facts") or "")[:80], (data.get("agent") or "")[:80], agent_plans, user_plans)
            _prev_today = existing_dict.get(today, {})
            today_entry: dict = dict(_prev_today) if isinstance(_prev_today, dict) else {}
            if agent_plans and str(agent_plans).lower() != "null":
                _old = today_entry.get("agent_plans") or ""
                if isinstance(_old, list):
                    _old = ", ".join(str(x) for x in _old)
                today_entry["agent_plans"] = (_old + ", " + agent_plans) if _old else agent_plans
            if user_plans and str(user_plans).lower() != "null":
                _old = today_entry.get("user_plans") or ""
                if isinstance(_old, list):
                    _old = ", ".join(str(x) for x in _old)
                today_entry["user_plans"] = (_old + ", " + user_plans) if _old else user_plans
            if today_entry:
                existing_dict[today] = today_entry
            new_facts = data.get("facts")
            if isinstance(new_facts, list):
                new_facts = ", ".join(str(x) for x in new_facts)
            if new_facts and str(new_facts).lower() != "null":
                existing_dict["facts"] = (existing_facts + ", " + new_facts) if existing_facts else new_facts
            new_agent = data.get("agent")
            if isinstance(new_agent, list):
                new_agent = ", ".join(str(x) for x in new_agent)
            if new_agent and str(new_agent).lower() != "null":
                existing_dict["agent"] = (existing_agent + ", " + new_agent) if existing_agent else new_agent
            _delta_facts = new_facts if new_facts and str(new_facts).lower() != "null" else ""
            _delta_agent = new_agent if new_agent and str(new_agent).lower() != "null" else ""
            return json.dumps(existing_dict, ensure_ascii=False), _delta_facts, _delta_agent
        except Exception as exc:
            log.warning("generate_conversation_summary failed: %s", exc)
        return existing_summary or "", "", ""

    async def compact_summary(self, existing_summary: str) -> str:
        """Consolidate facts/agent fields — remove duplicates, mark contradictions. Runs every 9 exchanges."""
        try:
            data = json.loads(existing_summary)
            if not isinstance(data, dict):
                return existing_summary
        except (json.JSONDecodeError, ValueError):
            return existing_summary

        facts = data.get("facts") or ""
        agent = data.get("agent") or ""
        if not facts and not agent:
            return existing_summary

        prompt = (
            "Task: compress raw facts about a person into short entities.\n\n"
            "An entity is a meaningful fact about the person, expressed as one short, natural phrase.\n\n"
            "If several facts belong to the same area, merge them: keep the main fact, drop the minor details.\n\n"
            "Remove completely: character traits and descriptions, psychological states.\n\n"
            "Example:\n"
            "  Input: 'music teacher at a school, 3 groups, 40 students, recruited them himself, had long wanted to teach, pleasant to talk to, not a fan of getting up early unless he has to, wants to visit Norway'\n"
            "  Output: 'music teacher, dislikes getting up early, wants to visit Norway'\n\n"
            "Keep the language of the facts, don't translate. List the facts separated by commas. Reply with JSON only: no explanations, no text before or after, no ```.\n\n"
            f"facts (who the user is): {facts}\n"
            f"agent (who the agent is): {agent}\n\n"
            '{"facts": "...", "agent": "..."}'
        )
        raw_original = ""
        try:
            raw = await self._claude_p_text(prompt, model="claude-sonnet-4-6")
            raw_original = raw
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            result = json.loads(raw)
            if result.get("facts"):
                data["facts"] = result["facts"]
            if result.get("agent"):
                data["agent"] = result["agent"]
        except Exception as exc:
            log.warning("compact facts/agent failed: %s: %s | raw=%r", type(exc).__name__, exc, raw_original[:300])

        # Short pause between the facts/agent call and the plans calls
        await asyncio.sleep(1.5)

        made_call = False
        for dk in [k for k in data if k not in ("facts", "agent")]:
            entry = data[dk]
            if not isinstance(entry, dict):
                continue
            lp = entry.get("agent_plans") or ""
            hp = entry.get("user_plans") or ""
            if not lp and not hp:
                continue
            # Pause between iterations so the calls don't pile up
            if made_call:
                await asyncio.sleep(1.0)
            made_call = True
            praw_original = ""
            try:
                plans_prompt = (
                    "Task: tidy up events and plans: remove duplicates and everything that doesn't belong to the nearest days (yesterday/today/tomorrow).\n"
                    "Keep all events and plans that fit, both those that already happened and those still planned. Media that was sent ([video]/[photo]/[gif]) counts as an event, keep it.\n\n"
                    "Remove: mood, questions, long-term plans or dreams.\n"
                    "If there are duplicates, keep one (the most specific) and delete the rest. If a duplicate has important context, keep that context.\n"
                    "Start each item with the time it was said in the chat: 'HH:MM - what was said'. The time is required, don't remove it.\n\n"
                    "Keep the language of the items, don't translate. List them separated by commas. Don't skip anything that should stay. Reply with JSON only: no explanations, no text before or after, no ```.\n\n"
                    f"agent_plans: {lp}\n"
                    f"user_plans: {hp}\n\n"
                    '{"agent_plans": "...", "user_plans": "..."}'
                )
                praw = await self._claude_p_text(plans_prompt, model="claude-sonnet-4-6")
                praw_original = praw
                praw = re.sub(r"^```(?:json)?\s*|\s*```$", "", praw, flags=re.DOTALL).strip()
                presult = json.loads(praw)
                _lp = presult.get("agent_plans")
                if isinstance(_lp, list):
                    _lp = ", ".join(str(x) for x in _lp)
                if _lp:
                    entry["agent_plans"] = _lp
                _hp = presult.get("user_plans")
                if isinstance(_hp, list):
                    _hp = ", ".join(str(x) for x in _hp)
                if _hp:
                    entry["user_plans"] = _hp
            except Exception as exc:
                log.warning("compact plans failed for %s: %s: %s | raw=%r", dk, type(exc).__name__, exc, praw_original[:300])

        log.info("compact_summary done: facts=%d chars, agent=%d chars", len(data.get("facts") or ""), len(data.get("agent") or ""))
        return json.dumps(data, ensure_ascii=False)
