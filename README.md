# RevAware

**Keep stored AI answers correct when documents change.**

RevAware is a dependency-guided, uncertainty-aware maintenance engine for retrieval-augmented generation (RAG). Systems that store the answers they generate must decide, after a source document is revised, which answers to keep and which to regenerate. RevAware extracts facts and derivation rules from the old and new versions, follows what each answer depends on, and chooses one action per answer, with a recorded reason:

| Action | Meaning |
|---|---|
| **Retain** | Every dependency was checked and is unchanged. No model call. |
| **Revalidate** | Something is unclear; check the stored value against the new facts, recompute if it fails. |
| **Recompute** | A fact, rule or evidence the answer depends on changed. |
| **Review** | Sources conflict and cannot be resolved; a person decides. |

![RevAware after a revision](app/static/img/ui-revised.webp)

## Why it matters

* **Safer than document-level invalidation.** On 89 development scenarios the method retained 0 stale answers, against 42 to 141 for re-implementations of four related invalidation strategies.
* **Cheaper than a full refresh.** On the frozen test set it matched full-refresh correctness (0.810) with about 23% fewer estimated tokens; the saving is a regime from about 59% (1% of facts revised) to near zero (70%).
* **Verified generative AI.** The language model *proposes* facts and ordinary code *verifies* them: every accepted fact is quoted from the document with its entity, value and unit. On an external clinic set it reached fact recall 0.923 at precision 1.000 (regex baseline: 0.615 and 0.762).
* **Auditable.** Every decision stores its signals, reasons and dependency path; uncertain answers go to a review queue.

> **Scope.** RevAware is a research prototype from a university project (M S Ramaiah Institute of Technology). It was evaluated on small datasets whose labels were drafted by an AI assistant; independent human annotation is planned. Read the results within that scope.

## Quick start

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-prod.txt
python app/server.py                                         # http://127.0.0.1:8000
```

Open http://127.0.0.1:8000: the project page opens first; **Try now** leads to the sign-in page and then to the application. With no access key configured (local mode) the sign-in page offers a link straight into the application. To require a key:

```bash
export REVAWARE_API_KEYS="choose-an-access-key"              # Windows PowerShell: $env:REVAWARE_API_KEYS="..."
python app/server.py
```

## Run in production

```bash
gunicorn -c gunicorn.conf.py                                 # honours PORT, WEB_CONCURRENCY, REVAWARE_API_KEYS ...
docker compose up --build -d                                 # needs a .env copied from .env.example
```

Deploying on Render, HTTPS with Caddy and the configuration reference are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). After any deployment run:

```bash
python scripts/smoke_test.py --url https://your-host --key YOUR_ACCESS_KEY
```

## Using the application

1. **Load** a scenario (or paste your own old and new text with the questions to store).
2. **Apply the revision.** Changed text is highlighted and every answer shows its impact class, the action taken and why.
3. Inspect the tabs: **Impact and cost** (actions, tokens against a full refresh), **Dependency graph**, **Review queue**, **Audit log**, **Whole-set evaluation**, **Evidence and limits**.

## How it works

```
document v1, v2 -> chunk + diff -> extraction (regex + LLM proposes, code verifies)
                -> fact index + old/new dependency graphs -> impact signals
                -> uncertainty policy -> retain | revalidate | recompute | review
                -> execution (BM25 retrieval + reader) -> store + audit log (SQLite)
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). HTTP interface: [docs/API.md](docs/API.md).

## Repository layout

| Path | Contents |
|---|---|
| `revaware/` | The library: ingestion, extraction, dependency graph, impact analysis, policy, retrieval, reading, cost accounting, update engine |
| `app/` | Flask application, authentication, landing page, sign-in page, single-page interface |
| `data/` | Scenario sets used by the interface (documents, queries, gold labels) |
| `scripts/` | `smoke_test.py` post-deployment check |
| `tests/` | Automated tests (`pytest -q`) |
| `Dockerfile`, `docker-compose.yml`, `render.yaml`, `gunicorn.conf.py`, `deploy/` | Production setup |
| `docs/` | Architecture, API and deployment guides |

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `REVAWARE_API_KEYS` | Comma-separated access keys for the sign-in page and the API; empty disables sign-in | empty |
| `REVAWARE_SECRET` | Secret that signs the session cookie | derived from the keys |
| `REVAWARE_COOKIE_SECURE` | `1` when served over HTTPS | `0` |
| `REVAWARE_DB` | SQLite state file | `outputs/state/sessions.sqlite3` |
| `REVAWARE_LLM`, `GROQ_API_KEY` | Optional live language-model mode | offline pipeline |
| `PORT`, `WEB_CONCURRENCY` | gunicorn port and workers | `8000`, `2` |

## Tests

```bash
pip install -r requirements.txt gunicorn
pytest -q
```

## Team

Lavanya Bingi, Rajuri Likhitha, Sanjay J and Shashwat Kumar, Department of Computer Science and Engineering, M S Ramaiah Institute of Technology, Bangalore (course CSL74: Skill Enhancement Laboratory), under the guidance of Dr Sangeetha V.
