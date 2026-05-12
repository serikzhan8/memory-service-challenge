# memory-service

A memory service for an AI agent. Ingests conversation turns, extracts structured
knowledge with a Claude-driven pipeline, and answers recall queries that decide
what context the agent sees on the next turn.

Conforms to the seven-endpoint HTTP contract in the challenge spec.

## TL;DR

```bash
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
# eval points at http://localhost:8080
```

One required env var (`ANTHROPIC_API_KEY`). Everything else — Postgres,
embeddings, reranker — is bundled. State persists across `docker compose
down && up` via a named volume.

## Architecture

```mermaid
flowchart LR
    Client[Eval harness / agent] -->|HTTP| API[FastAPI app :8080]

    subgraph svc[memory-service container]
        API --> Extract[Extraction service]
        API --> Recall[Recall service]
        API --> Admin[Admin / delete]
        Extract -->|atomic facts| Reconcile[Reconciler]
        Recall -->|query rewrite| QU[Query understanding]
        Recall --> Multi[Multi-strategy retrieval]
        Multi --> RRF[Reciprocal Rank Fusion]
        RRF --> Rerank[Cross-encoder reranker]
        Rerank --> Assemble[Tiered context assembly]
        Extract -.embed.-> Embed[fastembed BGE-large]
        Recall -.embed.-> Embed
        Rerank -.score.-> CE[fastembed bge-reranker-base]
        Extract -.LLM.-> Anthropic[Anthropic API]
        Reconcile -.LLM.-> Anthropic
        QU -.LLM.-> Anthropic
    end

    Extract --> PG[(Postgres 16 + pgvector)]
    Reconcile --> PG
    Multi --> PG
    Admin --> PG

    PG -.- Vol[(named docker volume)]
```

Single FastAPI process, single Postgres. No queues, no cache layer, no
background workers. Synchronous `/turns` because the spec demands
read-after-write within the request — and atomic supersession of conflicting
facts requires a single transaction across the relational + vector layers,
which a single-store design gives me cleanly.

Embeddings and reranking happen in-process via [fastembed](https://github.com/qdrant/fastembed)
(ONNX runtime, no PyTorch dependency). Models are pre-downloaded at image
build time, so the container is cold-ready and the first request is not
penalized.

## Backing store: Postgres 16 + pgvector

A single store that handles relational data (supersession chains, source
provenance, user/session scoping), full-text search (`tsvector` + GIN), and
vector search (`pgvector` IVFFlat).

**Why one store, not two**: supersession must be atomic. When a new fact
("works at Notion") replaces an old one ("works at Stripe"), we need to flip
`active` on the old row, set its `superseded_by`, insert the new row pointing
back at it, and update embeddings — all in one transaction. Splitting into a
relational DB plus a vector DB means a window where `/recall` can return both
the old and new fact, or neither. That's exactly the failure the eval scores
against.

**Why not the alternatives**:
- **SQLite + sqlite-vec**: simpler, but `tsvector` + GIN are more mature than
  SQLite FTS5 for the lexical half of hybrid retrieval, and the operational
  overhead of running Postgres in a container is near zero.
- **Qdrant / Redis-vector**: vector-only. Would need a second store for
  relational data, reintroducing the cross-store transaction problem.
- **Mongo**: weak FTS, no first-class vector primitives I'd trust in 2026.

## Data model

```sql
turns (
  id           uuid PRIMARY KEY,
  session_id   text NOT NULL,
  user_id      text,
  timestamp    timestamptz NOT NULL,
  messages     jsonb NOT NULL,         -- original message array
  raw_text     text NOT NULL,          -- flattened for FTS
  embedding    vector(1024),
  metadata     jsonb
);

memories (
  id              uuid PRIMARY KEY,
  user_id         text NOT NULL,
  type            text NOT NULL,       -- fact|preference|opinion|event|relationship
  key             text NOT NULL,       -- canonical: "employment", "location.current", "pet.name"
  value           text NOT NULL,       -- "Notion (PM)", "Berlin", "Biscuit"
  polarity        text NOT NULL,       -- positive|negative|uncertain
  confidence      real NOT NULL,
  embedding       vector(1024),
  source_session  text,
  source_turn     uuid REFERENCES turns(id) ON DELETE CASCADE,
  supersedes      uuid REFERENCES memories(id),
  superseded_by   uuid REFERENCES memories(id),
  active          boolean NOT NULL DEFAULT true,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  metadata        jsonb                -- includes stance_chain_id for opinion arcs
);

CREATE INDEX ON memories USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX ON turns    USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX ON memories USING GIN (to_tsvector('english', value));
CREATE INDEX ON turns    USING GIN (to_tsvector('english', raw_text));
CREATE INDEX ON memories (user_id, key, active);
CREATE INDEX ON memories (user_id, active);
CREATE INDEX ON turns    (session_id, timestamp DESC);
```

Supersession is a linked list per `(user_id, key)`. The latest active node is
current truth. The history endpoint walks the chain. Deleting a user cascades
through `source_turn` FKs and a direct `WHERE user_id = ?` on memories.

## Extraction pipeline

Two passes against Claude. The difference between this and a "raw messages
in, vector DB out" approach is that we derive structured, typed knowledge
*from* the conversation, not just store the conversation text.

### Pass 1 — Atomic fact extraction (Claude Sonnet 4.6)

Given a turn, Claude returns a list of memory candidates as structured JSON:

```json
[
  {
    "type": "fact",
    "key": "location.current",
    "value": "Berlin",
    "polarity": "positive",
    "confidence": 0.92,
    "evidence_span": "I just moved to Berlin from NYC last month",
    "implicit": false
  },
  {
    "type": "event",
    "key": "location.previous",
    "value": "NYC",
    "polarity": "positive",
    "confidence": 0.85,
    "evidence_span": "from NYC last month",
    "implicit": false
  }
]
```

The prompt explicitly enumerates what to extract and includes few-shot
examples for each:

- **Stable personal facts** — employment, location, family, pets, allergies.
- **Preferences and opinions** — "loves TypeScript", "prefers concise answers".
- **Implicit facts** — `"walking Biscuit this morning"` ⇒ `pet.name=Biscuit`.
  This is the one that separates real extraction from glorified named-entity
  recognition.
- **Negations** — `"I don't drink coffee"` ⇒ preference with
  `polarity=negative`. Storing this as a positive fact would later "recall"
  the opposite of the truth.
- **Corrections within a turn** — `"actually, I meant Tuesday not Thursday"`.
  Resolved before the candidate list is even returned, so we never write the
  wrong fact.

### Pass 2 — Reconciliation against existing memories

For each candidate, look up active memories with the same `(user_id, key)`.
If none, insert. If one exists, a Claude Haiku call gets a verdict:

- **`supersede`** — new replaces old (employment change). Old:
  `active=false`, `superseded_by=new.id`. New: `supersedes=old.id`. History
  preserved.
- **`refine`** — merge values (e.g. `"Berlin"` + `"Berlin (Kreuzberg)"` →
  keep the more specific one).
- **`coexist`** — both stay active (e.g. `likes_language=Python` and
  `likes_language=Go` are not mutually exclusive).
- **`reject`** — new is lower confidence and contradicts a high-confidence
  prior. Skip silently.

Only superseded if `new.confidence ≥ 0.6` to avoid noise from speculative
mentions.

### Opinion arcs

Opinions evolve gradually rather than flip:

> *"I love TypeScript"* → *"TypeScript generics are getting annoying"* →
> *"TypeScript is fine for big projects but I'd use Python for scripts"*

Stored as a chain (`type=opinion`, `metadata.stance_chain_id` = root memory's
id). Latest is `active=true`; predecessors stay queryable for history. By
default `/recall` surfaces the current stance only; if budget allows, it
prepends `(was: <previous stance>)` to signal the evolution. Full arc
summarization across many points is a v6+ feature — partial in v1.

### Fallback path

If the Anthropic call fails (network, 5xx, rate limit), the turn is still
persisted with `raw_text` indexed for FTS. `/recall` continues to work
degraded — it just won't have structured memories for that turn. The failure
is logged with the turn id for later reprocessing. This keeps the service up
under transient API issues during the eval.

## Recall pipeline

Vanilla cosine top-k loses on this benchmark. The categories the eval
explicitly grades — multi-hop, keyword-heavy queries, fact evolution — each
break a different naive assumption. The pipeline is staged accordingly.

### Stage 1 — Query understanding (Claude Haiku, structured output)

```json
{
  "intent": "fact_lookup",
  "target_keys": ["location.current"],
  "entities": ["Biscuit"],
  "hyde_answer": "User likely lives in Berlin."
}
```

The prompt includes a short table mapping common query patterns to canonical
keys (`"where do they live"` → `location.current`). The HyDE answer is a
hypothetical ideal response, used to enrich the embedding query — this is the
small detail that lifts retrieval on questions phrased as natural language
rather than keywords.

### Stage 2 — Parallel multi-strategy retrieval

Four strategies, each contributing a ranked list:

1. **Direct key lookup** — if `target_keys` resolved, fetch active memory by
   `(user_id, key)`. Highest precision tier; near-zero latency.
2. **Embedding search** — cosine over `memories.embedding` using
   `(embed(query) + embed(hyde_answer)) / 2`. Catches semantic matches.
3. **Lexical FTS** — `tsvector` over `memories.value` + `turns.raw_text`.
   Catches keyword-heavy queries (`"what's their dog's name?"` is the
   canonical case where embeddings underperform).
4. **Entity expansion** — for each entity in the query, find memories whose
   value contains it, then expand to other memories on the same user from
   the same time window. This is the cheap-and-effective version of
   multi-hop. Within a single user, the harder multi-hop cases collapse to
   "find all relevant memories for this user", because user_id is given.

### Stage 3 — Reciprocal Rank Fusion

`score(d) = Σ 1 / (k + rank_i(d))` across the four ranked lists, with k=60
(standard). Parameter-free and robust against score-scale differences across
strategies. Saves me from tuning weighted-score normalization, which is
notoriously fragile.

### Stage 4 — Cross-encoder rerank

Top 20 candidates → `bge-reranker-base` (ONNX, ~150ms on CPU) ranked against
the *original* query (not the rewrite). Reranking earns its keep on this kind
of task: the fused list often has the right answer in the top 5 but not at
position 1, which is exactly what the eval will probe.

### Stage 5 — Tiered context assembly under `max_tokens`

```
## Known facts about this user            ← Tier 1: stable identity (cap ~200 tok)
- Works at Notion as a PM (since 2025-03; previously Stripe engineer)
- Allergic to shellfish
- Has a dog named Biscuit
- Prefers concise, direct answers

## Relevant from prior conversations       ← Tier 2: top reranked memories
- [2025-03-10] User was debugging a React re-render issue in a dashboard component
- [2025-03-14] User mentioned preparing for a system design interview

## Recent context                          ← Tier 3: last N turns this session, if budget remains
- ...
```

Token counting is approximate (tiktoken cl100k_base proxy); target 90% of
budget, leave 10% as headroom for the format scaffolding.

#### Priority logic when budget is tight

The order is **identity facts → query-relevant memories → recent
in-session context**, and that order is deliberate.

- **Identity facts** are load-bearing for *any* agent response, even ones
  unrelated to the immediate query. If we evict "allergic to shellfish" to
  fit one more debugging memory, the agent looks amnesiac on the next turn
  about restaurant recommendations. Cap at ~200 tokens so this tier can't
  monopolize the budget.
- **Query-relevant** is bulk because that's literally what was asked for.
- **Recent in-session context** is last because the calling agent already
  has it in its own message history. We are the *cross-session* memory, not
  the within-session scrollback. Including session context at all is a hedge
  for callers that don't pass it; on tight budgets, it's the first thing
  evicted.

This is a defensible choice but not the only one. The main alternative —
"query-relevant first always" — wins on benchmarks dominated by direct fact
lookups but loses on conversational coherence. Reasonable people disagree.

## /search vs /recall

Same retrieval pipeline up through reranking. `/search` returns the
structured list as JSON (no token budget, no prose assembly). `/recall`
continues into Stage 5 and returns formatted prose plus citations. They share
≥80% of the code path.

## Cross-session scoping

- **Memories are scoped by `user_id`** and cross sessions for the same user.
  This is the entire point of memory — a fact stated in session 1 should be
  recallable in session 2.
- **Recent-context tier** filters by `session_id` so cross-session chatter
  doesn't pollute Tier 3.
- **Different users**: hard partition via `WHERE user_id = ?` on every query.
  No shared memory across users, ever.

When `user_id` is null (anonymous), memories are scoped by `session_id` only
and not promoted to a user store. They die with the session.

## Synchronous correctness

`/turns` runs the full extraction → reconcile → persist flow inside one
Postgres transaction before returning 201. No background workers, no message
queue, no eventual consistency. After 201 returns, every memory derived from
that turn is queryable from `/recall` and `/users/{user_id}/memories`. The
spec's 60-second timeout is plenty for the ~3 Claude calls + embedding +
insert involved.

## Failure modes

| Scenario | Behavior |
|---|---|
| `ANTHROPIC_API_KEY` missing | Service refuses to boot. `/health` would never return 200, so the eval fails fast and visibly rather than silently degrading. Documented in `.env.example`. |
| Anthropic timeout / 5xx during `/turns` | Turn persisted with `raw_text`. Extraction skipped for that turn, logged with `turn_id` for later reprocessing. Service stays up. |
| Anthropic timeout / 5xx during `/recall` query understanding | Skip Stage 1; fall through to embedding + FTS retrieval directly using the raw query. Reduced quality, no failure. |
| Malformed JSON or missing fields | `422 Unprocessable Entity` via Pydantic. No crash. |
| Oversized payload (>10MB) | `413 Payload Too Large` via FastAPI body limit. |
| Cold session, no data found | `200 {"context": "", "citations": []}`. Never errors on absence of memories. |
| Postgres unreachable | `/health` returns 503. App stays up; `/turns` and `/recall` return 503 until DB recovers. |
| Restart mid-write | Postgres transactions roll back. No partial extractions persisted. |
| Unicode oddities, emoji, RTL text | All text is UTF-8 end-to-end; the FTS config uses `'english'` analyzer which tolerates non-Latin tokens (they pass through as-is). |

## Tradeoffs

**What I optimized for**:

- **Synchronous correctness** over throughput. The spec rules out eventual
  consistency, so I built without queues. A higher-throughput design would
  use a write-behind extraction worker and a memory of "facts pending"; I
  chose simpler.
- **Single backing store** over best-of-breed per concern. A specialized
  vector DB would beat pgvector at scale; pgvector is plenty for this
  scenario and gives me transactionality I'd otherwise have to invent.
- **Local embeddings + reranker** over hosted APIs. Removes a dependency
  axis from the eval (no extra keys), bakes models into the image so cold
  start is cheap, and BGE-large is competitive with hosted offerings.
- **Defensible recall ranking** over the absolute fastest path. RRF + rerank
  costs ~200ms vs ~50ms for cosine-only, and earns it back on the
  multi-hop / keyword-heavy categories the eval explicitly grades.

**What I gave up**:

- **Horizontal scalability**. One Postgres, one app. The single-process
  design is intentional; the spec rules out multi-tenant production
  hardening anyway.
- **Real-time updates across multiple writers**. Synchronous extraction in
  the request path caps `/turns` throughput at ~5–10 req/s assuming Claude
  latency. Acceptable for the eval, not for production.
- **Stance-arc summarization for opinions**. v1 returns current stance plus
  a `(was: ...)` parenthetical; producing a clean summary across 5+
  evolution points is left as a v6 enhancement.
- **Reranker quality ceiling**. `bge-reranker-base` is the small variant; a
  large variant or Cohere Rerank would be measurably better. Trade is
  deployment simplicity and zero extra API keys.

## Testing

```bash
# unit + contract tests
docker compose run --rm app pytest tests/

# recall-quality fixture (the iteration loop)
docker compose run --rm app pytest tests/test_recall_quality.py -v
```

`tests/` covers:

- **Contract roundtrip** — write a turn, recall it, verify response shape.
- **Restart persistence** — write turns, restart the container, recall;
  expect data survives.
- **Concurrent sessions** — two sessions for two users don't bleed.
- **Malformed input** — bad JSON, missing fields, unicode oddities, empty
  messages array → 4xx, never 5xx, never crash.
- **Empty / cold-session** — `/recall` against a session/user with no data
  returns 200 with empty context.

`fixtures/recall_quality.yaml` is the self-eval. ~5 scripted multi-turn
conversations, ~25 probe queries, each tagged with the fact(s) we expect to
appear in `/recall` context. Categories:

1. Stable identity recall (location, employment, allergies).
2. **Fact evolution** (Stripe → Notion across sessions; probes both current
   fact and history).
3. **Multi-hop** (`"city of user with dog Biscuit"` requires joining
   `pet.name=Biscuit` and `location.current`).
4. **Implicit extraction** (`"walking Biscuit"` → probe `"do they have a
   pet?"`).
5. **Noise resistance** (probe a topic never mentioned → expect empty
   context, not a hallucination).
6. **Within-turn corrections** (`"actually, I meant Tuesday not Thursday"`
   → probe should not surface Thursday).

Score is `expected_facts_present / total_expected`. Reported per category.
Run after every change. Numbers go in `CHANGELOG.md`.

## Project layout

```
memory-service/
├── README.md              # this file
├── CHANGELOG.md           # iteration history with metrics per version
├── docker-compose.yml     # app + postgres, named volume
├── Dockerfile             # python image, models pre-downloaded
├── .env.example           # ANTHROPIC_API_KEY documented
├── pyproject.toml         # deps locked
├── src/
│   └── memory_service/
│       ├── api/           # FastAPI routers, request/response schemas
│       ├── extraction/    # Claude prompts, candidate parsing, reconciler
│       ├── recall/        # query rewrite, retrieval strategies, RRF, rerank, assembly
│       ├── storage/       # SQLAlchemy models, migrations, repository
│       ├── llm/           # Anthropic client wrapper with retries + structured output
│       ├── embed/         # fastembed wrappers (embedder, reranker)
│       └── config.py      # pydantic-settings env loading
├── tests/
│   ├── test_contract.py
│   ├── test_persistence.py
│   ├── test_concurrent_sessions.py
│   ├── test_malformed_input.py
│   └── test_recall_quality.py
└── fixtures/
    └── recall_quality.yaml
```

## Models & dependencies

| Component | Choice | Rationale |
|---|---|---|
| API framework | FastAPI | Pydantic-native, good async story, ecosystem |
| DB | Postgres 16 + pgvector 0.7 | Single store, transactional supersession, mature FTS |
| Migrations | Alembic | Standard SQLAlchemy companion |
| Embedder | `BAAI/bge-large-en-v1.5` via fastembed | Strong retrieval quality, ONNX (no torch), 1024-dim |
| Reranker | `BAAI/bge-reranker-base` via fastembed | Cross-encoder, ~150ms for 20 pairs CPU |
| Token estimator | tiktoken (cl100k_base) | Approximate; close enough for budget enforcement |
| Extraction LLM | `claude-sonnet-4-6` | Best structured-output reliability for atomic-fact extraction |
| Reconcile/query LLM | `claude-haiku-4-5` | Cheap, fast, sufficient for routing-style decisions |

All model selections are env-overridable via `MEMORY_*` variables; defaults
are documented in `.env.example`.

## Limitations & next steps

- **Opinion-arc summarization** is partial. Returning a clean narrative
  across many evolution points needs a dedicated synthesis pass.
- **Reconcile is per-candidate sequential**. A turn that yields N
  conflicts costs N Haiku calls. Batching into one verdict call is a
  straightforward v6 win.
- **Reranker is the small variant**. Switching to `bge-reranker-large` or
  Cohere Rerank would lift recall quality measurably; trade is image size
  or an extra API key.
- **Cross-user knowledge is intentionally absent**. If a single org has
  many users with shared facts (e.g. "the company is called X"), this
  service will not surface that. Out of scope for the spec.
- **`/metrics` admin endpoint** (added in v6) exposes extraction
  counters, reconcile verdict breakdown, per-stage recall latency
  (p50/p95), and rerank top-score distribution. Auth-gated; returns a
  plain-JSON snapshot suitable for `jq` inspection. Not part of the
  contract — added for operator and reviewer ergonomics.

## Iteration history

See [CHANGELOG.md](./CHANGELOG.md). Each version records what changed, why,
and the self-eval metric delta.
