# chat-memory

Long-term memory for AI chat agents: a short summary of the conversation plus a vector store of facts.

![A chat on the left. On the right, short notes appear in the summary and detailed facts appear in the RAG store. Three weeks later the bot uses both to answer](assets/demo.gif)

<sub>Simplified animation. In the code the summary is updated every 3 exchanges and facts are stored every 9.</sub>

The logic comes from a working chat bot. The prompts are in English and keep facts in the language of the conversation. Python 3.10+, Supabase, OpenAI and Claude.

## Three layers

| Layer | What it holds | Where |
|---|---|---|
| Message log | every message | `conversation_log` |
| Summary | who the person is, what the agent said about itself, plans for the last days | one JSON per chat in `user_profiles` |
| Facts | every lasting fact in full detail, with an embedding | `facts` (pgvector) |

The summary is always in the prompt, so it has to stay short. Details live in the facts table and come back only when they fit the conversation.

## How it works

```mermaid
flowchart TD
    M[Message log] -->|every 3 exchanges| S[Summary: facts + plans]
    S -->|every 9 exchanges: new facts only| D[Split into facts]
    S -->|then| C[Compact the summary]
    D --> N[Vector search: similar stored facts]
    N --> L[Model decides: new, duplicate or update]
    L --> F[(facts)]
    F -->|search by the last 3 messages| P[Prompt]
    C --> P
```

- **Only new facts are sent.** The summary remembers what was already stored and pushes the difference.
- **Duplicates are caught in three steps:** exact text, then vector search for neighbours, then a model that decides by meaning.
- **Updates replace.** A fuller version of a fact deletes the old one.
- **Search is hybrid.** Embeddings find paraphrases, keywords find names, and the two lists are merged with RRF. Facts further than 0.62 are dropped before merging.
- **The agent's own words are remembered too,** so it doesn't introduce itself twice.

## Prompts

They are in English and tell the model to keep the language of the conversation, so facts are stored as people wrote them.

| Prompt | Where |
|---|---|
| Extract facts and plans from messages | `generate_conversation_summary` in `summary_memory.py` |
| Shorten facts, clean up plans | `compact_summary` in `summary_memory.py` |
| How the agent should use its memory | `_format_summary`, `_build_memory_block` in `summary_memory.py` |
| Split text into facts | `_split_to_facts` in `vector_memory.py` |
| New, duplicate or update | `_dedup_decide` in `vector_memory.py` |

If your bot adds its own markers to messages (time, quoted reply, `[photo]`), match them in `_TS` and `_REPLY` in `vector_memory.py` and in the summary prompt. `chat_id` is any integer.

## Setup

1. Run `schema.sql` in the Supabase SQL editor.
2. `pip install -r requirements.txt`
3. Set the variables from `.env.example`. The code reads the environment and does not load `.env` itself.

Summaries run through the `claude` command. To use something else, pass your own function: `SummaryMemory(llm=my_fn)`, where `my_fn` is `async (prompt, model) -> str`.

## Use

```python
agent = SummaryMemory()

await store.log_message(chat_id, "user", text)
profile = await store.load_profile(chat_id)
summary = profile.get("conversation_summary")

memory = await memory_cycle.recall(agent, chat_id, history, summary)   # add to your system prompt
reply = ...                                                            # your model call

await store.log_message(chat_id, "assistant", reply)
asyncio.create_task(memory_cycle.remember(agent, chat_id, summary, profile.get("total_exchanges", 0) + 1))
```

`history` is a list of `{"role", "content"}` that ends with the current message.

To erase a person: `store.delete_conversation`, `store.delete_profile` and `vector_memory.delete_session`.

## Good to know

- The summary reads the last 9 messages every 3 exchanges. If your users send many short messages in a row, raise `limit=9` in `memory_cycle.py`.
- Most of the search work is done by embeddings over the last 3 messages. Keywords only add exact matches.
- `get_memory` returns text only with `live=True`, otherwise it just logs what it would find. `recall` already passes it.

It stores personal data about real people. Tell them, and delete it when they ask.

## Tests

```bash
python3 -m unittest discover tests
```

MIT license.
