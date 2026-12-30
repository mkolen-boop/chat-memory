-- Run once in the Supabase SQL editor.

create extension if not exists vector;

create table facts (
    id          bigserial primary key,
    chat_id bigint      not null,
    subject     text        not null,          -- 'user' | 'agent'
    fact        text        not null,
    embedding   vector(3072),                  -- text-embedding-3-large
    created_at  timestamptz not null default now()
);
create index on facts (chat_id);
-- 'simple' works for any language. Use 'english' etc. for word-form matching (3 places).
create index on facts using gin (to_tsvector('simple', fact));

-- Hybrid search. Distance cutoff is applied to the RAW cosine distance BEFORE
-- fusion — RRF scores encode rank, not similarity, so a threshold on the fused
-- score cannot tell "great match" from "nothing close, here's the least bad".
create or replace function match_facts(
    p_chat_id bigint,
    p_query       text,
    p_embedding   vector(3072),
    p_max_dist    float default 0.62,
    p_limit       int   default 12
)
returns table (fact text, subject text, distance float, score float) as $$
with semantic as (
    select f.id, f.fact, f.subject, (f.embedding <=> p_embedding) as dist,
           row_number() over (order by f.embedding <=> p_embedding) as rank
    from facts f
    where f.chat_id = p_chat_id
      and (f.embedding <=> p_embedding) < p_max_dist      -- cutoff on real distance
    order by f.embedding <=> p_embedding
    limit 50
),
keyword as (
    select f.id, f.fact, f.subject, null::float as dist,
           row_number() over (
               order by ts_rank(to_tsvector('simple', f.fact),
                                plainto_tsquery('simple', p_query)) desc
           ) as rank
    from facts f
    where f.chat_id = p_chat_id
      and p_query <> ''
      and to_tsvector('simple', f.fact) @@ plainto_tsquery('simple', p_query)
    limit 50
)
select coalesce(s.fact, k.fact),
       coalesce(s.subject, k.subject),
       s.dist,
       coalesce(1.0/(60+s.rank), 0) + coalesce(1.0/(60+k.rank), 0)
from semantic s
full outer join keyword k on s.id = k.id
order by 4 desc
limit p_limit;
$$ language sql stable;

-- Added for this repo: the two tables behind store.py.
create table user_profiles (
    chat_id          bigint primary key,
    username             text,
    total_exchanges      int not null default 0,
    conversation_summary text
);

create table conversation_log (
    id          bigserial primary key,
    chat_id bigint      not null,
    role        text        not null,          -- 'user' | 'assistant'
    message     text        not null,
    created_at  timestamptz not null default now()
);
create index on conversation_log (chat_id, created_at desc);

-- Without this, anyone with the public anon key could read every chat.
-- The service_role key used by the bot is not affected.
alter table facts            enable row level security;
alter table user_profiles    enable row level security;
alter table conversation_log enable row level security;
