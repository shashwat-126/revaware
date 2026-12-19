# HTTP API

Base URL: the site root. All bodies are JSON.

## Authentication

If `REVAWARE_API_KEYS` is empty, every route is open. Otherwise:

* **Browsers** sign in once with `POST /auth/login`; the signed session cookie then authorises pages and `/api/` routes. Cookie-authenticated writes must come from the same site (a foreign `Origin` header is refused with `403`).
* **Programs** send the key in the `X-API-Key` header or as `Authorization: Bearer <key>`.
* Public routes: `/`, `/login`, `/auth/*`, `/api/health`, static assets. Unauthenticated page requests are redirected to `/login?next=...`; unauthenticated `/api/` requests get `401`.

| Route | Method | Purpose |
|---|---|---|
| `/auth/login` | POST | Body `{ "key": "...", "name": "optional", "next": "/app" }`. `200 {ok, user, next}`; `401` bad key; `429` after 8 failures in 5 minutes |
| `/auth/logout` | POST | Clears the session |
| `/auth/status` | GET | `{auth_required, authenticated, user}` |

## Pages

| Route | Auth | Content |
|---|---|---|
| `/` | public | Project page ("Try now" leads to `/login`) |
| `/login` | public | Sign-in page |
| `/app` | required | The application |
| `/genai` | required | Live language-model mode |

## Application API

| Route | Method | Purpose |
|---|---|---|
| `/api/health` | GET | `{ok, auth_enabled, journal_mode, sessions_in_memory, sessions_persisted}` |
| `/api/mode` | GET | Whether the offline pipeline or a live model is active |
| `/api/scenarios` | GET | `[ { set, label, scenarios: [ {id, label, ...} ] } ]` |
| `/api/session` | POST | Create a session. Either `{ "set": "natural", "scenario_id": "nat_faq_01" }` or custom text (old and new documents with the questions to store). Returns `{ sid, ... }` with the stored answers |
| `/api/session/<sid>/ask` | POST | Store an answer for a new question |
| `/api/session/<sid>/revise` | POST | Apply the revision. Body `{}` uses the scenario's version 2, or send edited `new_docs`. Returns `rows`, `counts`, `metrics`, `graph`, `diff`, `review`, `errors`, ... |
| `/api/session/<sid>/resolve` | POST | Resolve a review-queue item (accept or override a value) |
| `/api/session/<sid>/audit` | GET | One audit record per answer: planned and taken action, reasons, dependency paths, attempts |
| `/api/evalset` | GET | Whole-set evaluation across a scenario set |
| `/api/claims` | GET | Text shown in the "Evidence and limits" tab |
| `/api/genai/status`, `/api/genai/presets`, `/api/genai/session`, `/api/genai/session/<sid>/revise` | GET/POST | Live-model mode |

### Example

```bash
BASE=https://your-host; KEY=your-access-key
SID=$(curl -s -X POST $BASE/api/session -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
      -d '{"set":"natural","scenario_id":"nat_faq_01"}' | python -c "import sys,json;print(json.load(sys.stdin)['sid'])")
curl -s -X POST $BASE/api/session/$SID/revise -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{}' \
  | python -c "import sys,json;[print(r['query'],'->',r['action_taken'],r['final_status']) for r in json.load(sys.stdin)['rows']]"
```

Each row of `rows` carries `query`, `old`, `new`, `action_planned`, `action_taken`, `reasons`, `final_status` and the comparison with no update and with full refresh.
