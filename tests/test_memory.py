"""Full write/read cycle against an in-memory Supabase. No keys or network needed."""
import asyncio
import json
import math
import os
import re
import sys
import unittest
from unittest import mock

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import memory_cycle  # noqa: E402
import store  # noqa: E402
import vector_memory  # noqa: E402
from summary_memory import SummaryMemory  # noqa: E402

_Client = httpx.AsyncClient


class FakeSupabase:
    def __init__(self):
        self.tables = {"facts": [], "user_profiles": [], "conversation_log": []}

    def __call__(self, req):
        name, q = req.url.path.split("/rest/v1/")[1], dict(req.url.params)
        body = json.loads(req.content) if req.content else None
        if name == "rpc/match_facts":
            hits = []
            for r in self.tables["facts"]:
                d = 1 - sum(a * b for a, b in zip(r["embedding"], body["p_embedding"]))
                if r["chat_id"] == body["p_chat_id"] and d < body["p_max_dist"]:
                    hits.append({"fact": r["fact"], "subject": r["subject"], "distance": d})
            return httpx.Response(200, json=sorted(hits, key=lambda h: h["distance"])[: body["p_limit"]])
        rows = self.tables[name]
        match = [r for r in rows if all(str(r.get(k)) == v[3:] for k, v in q.items() if v.startswith("eq."))]
        if req.method == "GET":
            if q.get("order") == "created_at.desc":
                match = match[::-1]
            return httpx.Response(200, json=match[: int(q.get("limit", 1000))])
        if req.method == "DELETE":
            self.tables[name] = [r for r in rows if r not in match]
            return httpx.Response(204)
        if name == "user_profiles":
            old = [r for r in rows if r["chat_id"] == body["chat_id"]]
            old[0].update(body) if old else rows.append(body)
        else:
            rows.extend(body if isinstance(body, list) else [body])
        return httpx.Response(201)


async def fake_embed(texts):
    """Bag of words: shared words = close."""
    out = []
    for t in texts:
        v = [0.0] * 512
        for w in re.findall(r"\w+", t.lower()):
            v[sum(ord(c) * (i + 1) for i, c in enumerate(w)) % 512] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1
        out.append([x / n for x in v])
    return out


class MemoryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = FakeSupabase()
        self.summaries, self.replaced = [], []

        async def llm(prompt, model):
            if prompt.startswith("You build long-term memory"):
                return self.summaries.pop(0)
            if prompt.startswith("Task: compress"):
                m = re.search(r"facts \(who the user is\): (.*)\nagent \(who the agent is\): (.*)\n", prompt)
                return json.dumps({"facts": m[1], "agent": m[2]})
            return "{}"

        async def call_json(prompt):
            if prompt.startswith("Split the fragment"):
                m = re.search(r"  user: (.*)\n  agent: (.*)$", prompt)
                return {k: [] if v == "∅" else v.split(", ") for k, v in (("user", m[1]), ("agent", m[2]))}
            new = prompt.split("NEW:\n")[1]
            user, agent = re.search(r"  user: (\[.*\])\n  agent: (\[.*\])\n", new).groups()
            return {"user": eval(user), "agent": eval(agent), "replaced": self.replaced}

        real_sleep = asyncio.sleep
        self.sleep = real_sleep
        self.agent = SummaryMemory(llm=llm)
        for p in (
            mock.patch.dict(os.environ, {"SUPABASE_URL": "https://db.test", "SUPABASE_KEY": "k"}),
            mock.patch("httpx.AsyncClient", lambda **k: _Client(transport=httpx.MockTransport(self.db))),
            mock.patch.object(vector_memory, "_embed", fake_embed),
            mock.patch.object(vector_memory, "_call_json", call_json),
            mock.patch("asyncio.sleep", lambda s: real_sleep(0)),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def talk(self, first, last, chat=1):
        for n in range(first, last + 1):
            await store.log_message(chat, "user", f"message {n}")
            await store.log_message(chat, "assistant", f"reply {n}")
            summary = (await store.load_profile(chat)).get("conversation_summary")
            await memory_cycle.remember(self.agent, chat, summary, n)
        for _ in range(200):
            await self.sleep(0)

    def facts(self):
        return [r["fact"] for r in self.db.tables["facts"]]

    async def test_cycle_and_delta(self):
        self.summaries = ['{"facts": "has a dog Rex", "agent": null}',
                          '{"facts": "plays chess", "agent": "likes tea"}',
                          '{"facts": null, "agent": null}']
        await self.talk(1, 8)
        self.assertEqual(self.facts(), [])
        await self.talk(9, 9)
        self.assertEqual(self.facts(), ["has a dog Rex", "plays chess", "likes tea"])
        profile = await store.load_profile(1)
        self.assertEqual(profile["total_exchanges"], 9)
        self.assertEqual(json.loads(profile["conversation_summary"])["_rag_facts"], "has a dog Rex, plays chess")

        self.summaries = ['{"facts": "moved to Lyon"}', "{}", "{}"]
        with mock.patch.object(vector_memory, "push_facts_to_graph", mock.AsyncMock()) as push:
            await self.talk(10, 18)
        push.assert_awaited_once_with("1", "moved to Lyon", "")

    async def test_exact_repeat_is_skipped_and_update_replaces(self):
        await vector_memory.push_facts_to_graph("1", "has a dog Rex", "")
        await vector_memory.push_facts_to_graph("1", "has a dog Rex", "")
        self.assertEqual(self.facts(), ["has a dog Rex"])
        self.replaced = ["has a dog Rex"]
        await vector_memory.push_facts_to_graph("1", "has a dog Rex and a cat", "")
        self.assertEqual(self.facts(), ["has a dog Rex and a cat"])

    async def test_recall_finds_only_this_chat(self):
        await vector_memory.push_facts_to_graph("1", "has a dog Rex", "")
        await vector_memory.push_facts_to_graph("2", "has a dog Bella", "")
        block = await memory_cycle.recall(
            self.agent, 1, [{"role": "user", "content": "[19:07] my dog Rex is ill"}], '{"facts": "vet student"}')
        self.assertIn("- has a dog Rex", block)
        self.assertIn("vet student", block)
        self.assertNotIn("Bella", block)

    async def test_bad_model_answer_keeps_old_summary(self):
        self.summaries = ["Sorry, usage limit reached"]
        old = '{"facts": "has a dog Rex"}'
        self.assertEqual((await self.agent.generate_conversation_summary(
            [{"role": "user", "message": "hi"}], old))[0], old)


if __name__ == "__main__":
    unittest.main()
