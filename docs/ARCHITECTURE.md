# Architecture

![Architecture](../app/static/img/architecture.png)

RevAware works in three stages: **read** (ingest and extract), **understand** (graphs and impact signals) and **act** (policy, execution, audit).

## 1. Read

| Component | Role |
|---|---|
| Ingestion (`revaware/ingestion`) | Splits each document version into chunks with stable ids (`faq#0`), diffs the versions into added, modified and deleted chunks and maps old chunks to new ones. |
| Extraction (`revaware/extraction`) | Turns prose into **facts** (entity, relation, number, unit, source sentence) and **rules** (a target defined as the sum or minimum of other values). Levels: `robust` (regex lexicon), `llm` (model proposes, code verifies), `hybrid` (the model is asked only about sentences the regex did not cover). |

Seven relations are supported, each with one unit: capacity (requests per second), timeout (seconds), memory (megabytes), cost (dollars per month), waiting period (days), claim limit (dollars) and deductible (dollars).

### The verification layer ("the model proposes, code verifies")

![Verification](../app/static/img/verify.png)

For each chunk the model returns JSON of facts and rules, each with the sentence that states it. Code accepts a fact only if its relation is in the lexicon, the unit matches, the quoted sentence is real text and a single sentence, the entity is inside it, the value is a number next to the relation's unit, and any scope occurs in the text. Case, spacing and unit spelling are repaired; everything else is rejected and counted by reason. The model's confidence is ignored.

## 2. Understand

* **Dependency graphs.** Nodes are facts, edges run from each operand to the derived value; one graph per version. Edges whose evidence cannot be verified are marked *uncertain*.
* **Closure.** `A(a) = {k_a} ∪ ancestors_old(k_a) ∪ ancestors_new(k_a)`: the answer's key and everything it depends on in either graph.
* **Impact signals** (`revaware/impact`): *hard* (changed fact, changed rule, deleted evidence) and *warnings* (uncertain edge, edited cited chunk, unexplained change near the topic, coverage gap, unparsed question).

![Dependency graph example](../app/static/img/depgraph.png)

## 3. Act

![Decision flow](../app/static/img/flowchart.png)

1. A hard signal leads to **recompute**.
2. A warning leads to **revalidate**: compare the stored value with the new fact index; keep it if it agrees, otherwise recompute.
3. No signal leads to **retain**, with no model call.
4. If a recomputation meets sources that disagree and cannot be resolved, the answer goes to the **review queue**.

The absence of a path in the graph is never taken as proof that an answer is safe.

Retrieval is BM25 by default (LSA, hybrid and reranking retrievers are available). The reader is a deterministic symbolic reader or, in live mode, a language model. Every model call is charged in tokens, recorded as *measured* (provider usage) or *estimated* (1.3 × word count).

## Application layer

| Part | Detail |
|---|---|
| `app/server.py` | Flask routes, session handling, SQLite persistence (WAL), JSON access log |
| `app/auth.py` | Sign-in with an access key, signed HttpOnly SameSite=Lax session cookie, per-address rate limit, whitelisted redirects, cross-site write refusal |
| `app/static/` | `landing.html` (public project page), `login.html`, `index.html` (the application), `genai.html` (live-model mode) |
| State | Sessions are kept in memory per worker and persisted to SQLite; a request that reaches another worker, or a restart, rebuilds the session deterministically from its inputs |

## Request flow

```
Browser  GET /            landing page (public)
         GET /login       sign-in page (public)
         POST /auth/login access key -> session cookie
         GET /app         application (needs the cookie)
         /api/...         JSON API (cookie, or X-API-Key / Bearer for programs)
```
