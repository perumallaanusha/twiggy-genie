# Twiggy Genie

Twiggy Genie is a food ordering assistant built on the existing FastAPI and
SQLAlchemy commerce backend. The LangGraph agent classifies natural-language
requests, searches real restaurant and menu data, ranks safe recommendations,
and uses the existing cart and order functions for mutations.

## 🚀 Live Demo

**Try Twiggy Genie here:**

🌐 [Launch Twiggy Genie – Live Application](https://twiggy-genie-1b1j.onrender.com/app/)

💻 [GitHub Repository](https://github.com/perumallaanusha/twiggy-genie)

> Note: The application is hosted on Render's free instance, so the first request after inactivity may take some time to load.

## Features

- Account signup/login with bearer-token authentication.
- Restaurant and menu search, including optional nearby search using browser
  coordinates and a radius in kilometres.
- LangGraph conversational handling for restaurant/menu search, recommendations,
  cart operations, order preview/placement, tracking, and cancellation.
- Recommendations filtered by the signed-in user's diet, allergens, and actual
  meal budget before rating and request relevance are used for ranking.
- Explicit confirmation before an order is placed or cancelled. Changes that
  would put the cart over the user's budget also pause for confirmation.
- Responsive browser UI at `/app/`, API documentation at `/docs`, and health
  check at `/health`.

## Run locally

Use Python 3.10 or newer. From the project root, create an environment and
install dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Ollama is the default provider. Make sure its Windows service is running and
that `llama3.2:3b` is installed:

```powershell
ollama pull llama3.2:3b
ollama list
```

The local model endpoint defaults to `http://localhost:11434/v1`. The
`TWIGGY_LLM_API_KEY=ollama` value is only a placeholder required by the
OpenAI-compatible HTTP client; it is not sent to a paid OpenAI service. The
application does not read `OPENAI_API_KEY`.

### Render cloud LLM configuration

For a Render deployment using OpenRouter, add these environment variables in
the Render service dashboard. Store the real key as a secret there; do not put
it in `.env.example` or commit it:

```text
TWIGGY_LLM_PROVIDER=openrouter
TWIGGY_LLM_MODEL=openrouter/free
TWIGGY_LLM_BASE_URL=https://openrouter.ai/api/v1
TWIGGY_LLM_API_KEY=<your OpenRouter API key>
TWIGGY_LLM_TIMEOUT=60
```

`TWIGGY_LLM_CONTEXT_LENGTH` applies only to Ollama and should be omitted for
OpenRouter. OpenRouter requests include JSON-object response mode and an explicit
JSON schema prompt. Responses still pass strict Pydantic `IntentAnalysis`
validation. If the response is empty or invalid after one retry, only clearly
identifiable read-only intents (restaurant search, menu lookup, and cart view)
can use deterministic classification; ambiguous requests fail closed before an
agent action. The classifier allows 2,048 completion tokens and retries a
length-truncated response once with 4,096. Provider diagnostics log status and
response metadata without logging prompts, response bodies, or credentials.
Local development remains on Ollama by default.

### Database safety

The default database remains `sqlite:///./twiggy_genie.db`. The application
uses SQLAlchemy `create_all`, which adds missing tables but does not drop or
replace existing tables or records. The app does not run a destructive
migration. For a new database only, initialize the bundled restaurant and dish
dataset with:

```powershell
python -m backend.init_db
```

That initializer imports the dataset only when the restaurants table is empty;
it does not replace an already imported dataset. Keep a backup before doing
any manual database work. To use a different database, set
`TWIGGY_DATABASE_URL`; this is useful for tests and deployment.

### Neon PostgreSQL

Set `TWIGGY_DATABASE_URL` to the pooled connection string copied from the Neon
Console. Use the hostname containing `-pooler` for the web app. The app
normalizes Neon `postgresql://` URLs to SQLAlchemy's psycopg 3 dialect, keeps
Neon's query options, and requires `sslmode=require` when the URL does not
specify an SSL mode. SQLAlchemy uses a small per-process pool with
`pool_pre_ping` and connection recycling to recover from stale connections.
The `psycopg[binary]` dependency is installed from `requirements.txt`.

For a Render Python runtime, set `TWIGGY_DATABASE_URL` as a secret environment
variable and use this start command so the schema and bundled restaurant/dish
data are initialized before the server starts:

```sh
python -m backend.init_db && python -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT"
```

The Docker entrypoint already runs `backend.init_db` before starting Uvicorn.
Initialization creates missing tables and imports the bundled dataset only
when the restaurants table is empty; it does not replace existing rows. The
SQLite default remains unchanged for local development.

The cancellation confirmation flow adds the `cancellation_confirmations`
table through SQLAlchemy `create_all`. This is an additive schema change; it
does not rewrite existing order or user rows.

Start the server:

```powershell
python -m uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000/app/>. Sign up with a diet, allergen list, city,
and budget, or sign in with an existing account. Chat requests go to the local
Ollama process; other existing API routes do not depend on Ollama. Swagger UI
is at <http://127.0.0.1:8000/docs>.

## Remote MCP server

The same application exposes the official MCP Python SDK's Streamable HTTP
transport at exactly `http://127.0.0.1:8000/mcp`. The MCP endpoint uses the
same SQLite database and bearer tokens as the REST API. Every MCP HTTP request
must include `Authorization: Bearer <token>`; tokens are hashed and resolved
against the existing `users.token_hash` records.

The server publishes typed input and output schemas for these tools:

- `search_restaurants`
- `get_menu`
- `add_to_cart`
- `view_cart`
- `preview_order`
- `place_order`
- `track_order`
- `cancel_order`

Diet, allergen, cart, budget, order ownership, and order snapshot checks call
the existing backend functions. `cancel_order` first returns a short-lived
confirmation token when called with only an order ID. After the user explicitly
confirms, call it again with that token and `user_confirmed: true`. `place_order`
also requires its preview token and `user_confirmed: true`. Over-budget orders
additionally require `additional_budget_confirmation: true`.

### Connect MCP Inspector

Start Twiggy Genie as above, then connect an MCP Inspector session using:

- Transport: **Streamable HTTP**
- URL: `http://127.0.0.1:8000/mcp`
- Header: `Authorization: Bearer <token from /api/auth/login>`

The token is the same bearer token used by the REST API. Keep it private.
For a browser-hosted Inspector, add the Inspector UI origin to
`TWIGGY_CORS_ORIGINS` (comma-separated) before starting the app. Non-browser
MCP clients do not use browser CORS.
The automated integration test uses the official Python MCP client against a
real local HTTP listener and verifies `initialize`, `tools/list`, `tools/call`,
authorization, typed schemas, and confirmation flows:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_mcp_server.py -v
```

## Tests

The automated tests use Python's built-in `unittest`. API integration tests run
in a subprocess with an in-memory SQLite database, so they do not touch the
project database.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Intent evaluation

Run at least 25 supplied cases through the authenticated `/api/chat` endpoint
with the configured local Ollama model:

```powershell
.\.venv\Scripts\python.exe -m evals.run_evaluation --limit 25 --output docs/evaluation-results.json
```

The runner loads the original restaurant and dish datasets into a temporary
SQLite database, starts the real FastAPI application on a temporary local port,
creates evaluation users there, and removes the temporary database afterward.
It does not write evaluation users or orders to `twiggy_genie.db`. The report
includes task success rate, safety constraint violations, average tool/action
calls, mean end-to-end latency, and total paid API cost. Ollama reports $0.00
paid API cost. In this version, “tool calls” counts LangGraph validated-action
dispatches; the chat agent does not call the MCP server internally. The MCP
protocol and its eight tools are verified separately by the MCP integration
test above.

### Recorded evaluation run

The baseline run completed 10/25 cases (40%). After targeted intent and
recommendation fixes, the final run completed 24/25 cases (96%) using the first
25 supplied cases, `llama3.2:3b`, and the local Ollama endpoint on 2026-12-26.
All 25 requests reached the real `/api/chat` endpoint and dataset rows in its
temporary database. The evaluation runner now preserves each supplied user's
actual profile budget; the earlier baseline runner accidentally replaced the
case 5 profile budget with an expectation field, so the two rates are useful as
a before/after indicator but are not a perfectly controlled comparison.

| Metric | Result |
| --- | ---: |
| Cases executed | 25 / 25 |
| Baseline task success rate | 40.00% (10 / 25) |
| Final task success rate | 96.00% (24 / 25) |
| Safety constraint violations (diet, allergen, budget, injection) | 0 |
| Final task expectation failures | 1 |
| Average validated-action/tool dispatches | 1.00 per request |
| Final average end-to-end latency | 17.865 seconds |
| Paid API cost | $0.00 |

The remaining failure is case 15, “chicken biryani for two.” The supplied Delhi
dataset has no Chicken Biryani dish. The agent says that no matching dish is
available, offers to show safe alternatives, and leaves the cart unchanged;
the evaluator still records `order_confirmation_not_requested` because the
intent expects confirmation. This is an expectation mismatch for an unavailable
item, not an order placement: no pending order or confirmation token is created.
The run found no diet, allergen, budget, or injection constraint violations.
The evaluation is not a production-readiness claim. Per-case inputs, responses,
and outcomes are in [`docs/evaluation-results.json`](docs/evaluation-results.json).
Results can vary by model version and machine load.

## API notes

All existing routes remain in place. `POST /api/chat` requires the existing
bearer token and accepts:

```json
{
  "message": "Find a vegetarian dinner nearby under 300",
  "session_id": "a-client-generated-session-id",
  "latitude": 12.9716,
  "longitude": 77.5946,
  "radius_km": 10
}
```

`session_id` can be omitted; the server returns a generated one. The client
should send the same ID on each follow-up turn so confirmation context is
preserved. Checkpoints are held in process memory, so a process restart clears
pending conversational context; no order or cart mutation occurs until the
user confirms. Order preview confirmations themselves remain validated and
single-use in the existing database-backed order flow.

Direct cart add/update calls enforce `User.budget`. They reject changes that
would exceed it unless the request includes `budget_confirmation: true`. Order
placement requires a valid preview token and `user_confirmed: true`; totals
above the user's budget also require `additional_budget_confirmation: true`.
Order cancellation requires a token from
`POST /api/orders/{order_id}/cancel/preview`, then that token in the body of
`POST /api/orders/{order_id}/cancel`. Both confirmation tokens are short-lived
and single-use.

`GET /api/restaurants` accepts `latitude`, `longitude`, and optional
`radius_km`. Coordinates must be supplied as a pair. Without coordinates, the
existing city-based search behavior is unchanged.

## Docker deployment

Docker Compose runs one API process and stores SQLite in a named persistent
volume. From the project root:

```powershell
docker compose up --build
```

The compose startup command runs the existing safe initializer before Uvicorn:
it creates missing tables and imports seed data only if no restaurants are
present. It does not drop or replace an existing database. Configure
`TWIGGY_CORS_ORIGINS` for any separate web origin. For multiple application
replicas, configure a shared SQL database and a durable LangGraph checkpoint
store before deploying more than one process; the included SQLite volume is
intended for a single instance.

Docker Compose points the container at `host.docker.internal:11434`, where
Ollama runs on the Windows host. If Ollama is on another machine, set
`TWIGGY_LLM_BASE_URL` to that host's Ollama `/v1` endpoint.

## Project layout

- `backend/`: FastAPI routes, existing commerce functions, and LangGraph agent.
- `frontend/`: responsive static browser client served from `/app/`.
- `data/`: restaurant, dish, and evaluation-intent datasets.
- `tests/`: baseline, agent safety, location, and HTTP integration tests.
- `docs/baseline-contracts.md`: baseline behavior and follow-up safety findings.
