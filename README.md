# Meet Insights — PoC

Turn raw Google Meet artifacts into a searchable, citated knowledge base with:

* **n8n** for ingestion & normalization (two organiser folders).
* **Postgres + pgvector + FTS** for hybrid search.
* **FastAPI** for `/ingest`, `/ask`, and `/chat`.
* **Streamlit** one-page UI for asking questions with citations.

---

## 0) Architecture (one screen)

```
Google Drive (A,B folders) ── n8n (GDrive Watch → Download → Extract → Code → HTTP)
                                          │
                                          ▼
                             FastAPI (/ingest -> Postgres)
                                          │
                                          ▼
                          Postgres 16 + pgvector + FTS
                                          ▲
                                          │
                     Streamlit UI -> FastAPI (/ask, /chat)
```

**Highlights**

* Vector + Full-Text hybrid retrieval with citations.
* Safe batching + chunking to avoid embedding token limits.
* Idempotent ingestion (per file/revision) to prevent dupes.

---

## 1) Prerequisites

* **Docker** (Docker Desktop on Windows/macOS; Docker Engine on Linux).
* **Python 3.11+** (recommended: venv).
* **Node not required** if you use **n8n Cloud**; otherwise self-host n8n (optional).
* An **OpenAI API key** for embeddings + answers.

---

## 2) Quick Start

### 2.1 Clone & env

```bash
git clone https://github.com/Jesuwin25/Plexus-Automation-PoC.git
cd meet-insights
cp .env.example .env
# then open .env and fill values
```

`.env.example` (make this file):

```env
# Database
DB_URL=postgresql+psycopg://app:app@localhost:15432/meetrepo

# API
INGEST_TOKEN=ingest-secret-123
OPENAI_API_KEY=xx-xxxxxxx
EMBED_MODEL=text-embedding-3-small

# Embedding safety knobs (optional)
EMBED_ITEM_TOKEN_CEILING=6000
EMBED_REQ_TOKEN_BUDGET=200000
EMBED_MAX_ITEMS_PER_REQ=96
```

> On Windows PowerShell, use `setx` if you prefer user-level env vars.

---

### 2.2 Database up (Docker)

`docker-compose.yml` (put this at repo root):

```yaml
version: "3.8"
services:
  db:
    image: postgres:16
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: app
      POSTGRES_DB: meetrepo
    ports: ["15432:5432"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app -d meetrepo"]
      interval: 5s
      timeout: 3s
      retries: 20
```

Bring it up:

```bash
docker compose up -d
```

Install extensions & schema (one-time):

```bash
docker exec -it $(docker ps -qf name=db) psql -U app -d meetrepo -c "CREATE EXTENSION IF NOT EXISTS vector;"
docker exec -it $(docker ps -qf name=db) psql -U app -d meetrepo -c "CREATE EXTENSION IF NOT EXISTS pg_trgm;"
docker exec -it $(docker ps -qf name=db) psql -U app -d meetrepo -c "CREATE EXTENSION IF NOT EXISTS unaccent;"
```

Schema (run as one block):

```sql
-- transcripts
CREATE TABLE IF NOT EXISTS meet_transcript (
  id            BIGSERIAL PRIMARY KEY,
  title         TEXT NOT NULL,
  meeting_date  TIMESTAMP WITH TIME ZONE NOT NULL,
  account_email TEXT NOT NULL,
  source_url    TEXT,
  text          TEXT NOT NULL,
  fulltext_tsv  tsvector
);

-- chunks
-- Adjust vector(1536/3072) to match your embedding model dimension if needed
CREATE TABLE IF NOT EXISTS meet_chunk (
  id             BIGSERIAL PRIMARY KEY,
  transcript_id  BIGINT NOT NULL REFERENCES meet_transcript(id) ON DELETE CASCADE,
  start_ts       INTERVAL,
  end_ts         INTERVAL,
  speakers       JSONB,
  chunk_text     TEXT NOT NULL,
  embedding      vector(1536)
);

-- FTS & vector indexes
CREATE INDEX IF NOT EXISTS idx_transcript_tsv ON meet_transcript USING GIN(fulltext_tsv);
CREATE INDEX IF NOT EXISTS idx_chunk_fts ON meet_chunk USING GIN (to_tsvector('simple', chunk_text));
CREATE INDEX IF NOT EXISTS idx_chunk_vec ON meet_chunk USING ivfflat (embedding vector_cosine_ops) WITH (lists=100);

-- Keep transcript FTS up to date
CREATE OR REPLACE FUNCTION meet_transcript_tsv_trigger() RETURNS trigger AS $$
BEGIN
  NEW.fulltext_tsv := to_tsvector('simple', unaccent(coalesce(NEW.title,'') || ' ' || coalesce(NEW.text,'')));
  RETURN NEW;
END
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_transcript_tsv ON meet_transcript;
CREATE TRIGGER trg_transcript_tsv
BEFORE INSERT OR UPDATE ON meet_transcript
FOR EACH ROW EXECUTE FUNCTION meet_transcript_tsv_trigger();
```

---

### 2.3 Python environment (backend + UI)

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -U pip
pip install fastapi uvicorn sqlalchemy psycopg[binary] pgvector openai python-dotenv requests streamlit
```

> If you see build errors on Windows, install Visual C++ Build Tools or use WSL.

---

### 2.4 Run the API

`app.py` is already wired for:

* `/ingest` (n8n posts here)
* `/ask` (summary style)
* `/chat` (chatty answer + citations)

Start it:

```bash
uvicorn app:app --reload --port 8000
```

---

### 2.5 Run the UI (Streamlit)

`app_ui.py` (ask/answer page) or `app_chat_ui.py` (chat flavor). Example:

```bash
streamlit run app_chat_ui.py
```

By default it hits `http://localhost:8000`.

---

## 3) n8n (ingestion automation)

You can use **n8n Cloud** or self-host. The workflow is:

**Per organiser path (two copies):**

1. **Google Drive Trigger** → *File in Folder* (set the organiser's folder ID).
2. **Edit Fields** → add a field `account_email` with that organiser's email.
3. **Download File** (from trigger).
4. **Extract from Text File** (Destination field: `data`) — gives you `items[0].json.data` as a big string.
5. **Code** (Function) — normalize/clean and chunk (paste the code you used last).
6. **HTTP Request** → POST `http://<your-api>:8000/ingest`

   * **Auth:** Header `Authorization: Bearer <INGEST_TOKEN>`
   * **Body:** JSON from Code node.

**Code node (final version you used)**
*(Shortened header; keep your working body. It handles JSON/JSONL/raw + soft chunking + dedupe + drive ids.)*

```js
/**
 * Robust transcript normaliser for 2 Drive triggers.
 * Reads account_email from the upstream Edit Fields node and webViewLink from the trigger.
 * Outputs: { title, meeting_date, account_email, source_url, raw_text, chunks, drive_file_id, drive_revision }
 */

// paste your working code here (the version that outputs clean 'raw_text' and chunked 'chunks')
```

**Deduping**
The Code node dedupes per `(drive_file_id, drive_revision)` using workflow static data. If a file is edited in Drive, the revision changes and it re-ingests.

**Two triggers**
Duplicate the trigger/Edit/Download/Extract/Code/HTTP path for organiser B, and set the **Edit Fields → account\_email** appropriately.

---

## 4) Testing

### 4.1 Manual seed (curl)

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer ingest-secret-123" \
  -H "Content-Type: application/json" \
  -d '{
    "title":"Demo Meeting",
    "meeting_date":"2025-08-10T10:00:00Z",
    "account_email":"organiser_a@example.com",
    "source_url":"",
    "raw_text":"Hello world. This is a demo transcript.",
    "chunks":[{"chunk_text":"Hello world. This is a demo transcript."}]
  }'
```

### 4.2 Sanity SQL

```sql
SELECT id, title, meeting_date, account_email FROM meet_transcript ORDER BY id DESC LIMIT 5;
SELECT count(*) AS chunks, sum((embedding IS NOT NULL)::int) AS with_vector
FROM meet_chunk WHERE transcript_id = (SELECT max(id) FROM meet_transcript);
```

### 4.3 UI queries

Try questions like:

* "Who asked to dim the lights so people can see better?"
* "What controls were proposed for the remote (menu, mute, arrows, volume) and the pros/cons?"
* "Summarize the team's discussion about color options for the remote."
* "Top three product constraints mentioned by project manager."
* "Any mentions of training or agenda in the first meeting?"

You should see an answer + citations like `[1] [3]` and the list of sources under it.

---

## 5) How it works (internals)

* **Chunking**: paragraph/speaker-aware soft chunks (\~3000 chars) to keep individual embedding items under \~6K tokens (adjustable).
* **Embedding batching**: respects per-request token budgets to avoid 300k/request errors; batched with safeguards.
* **Hybrid retrieve**:

  * `vec`: cosine similarity on `embedding`.
  * `fts`: Postgres FTS ranking on `chunk_text`.
  * Results are merged and re-ranked by score.
* **Answers**: prompt-engineered to cite snippet IDs (`[1]`, `[2]`) that map to transcript titles/dates.

---

## 6) Troubleshooting

**A) JSONDecodeError in Streamlit**
This is usually the UI trying to parse a 500 HTML response. Check your FastAPI console for the real exception.

**B) `operator does not exist: vector <=> double precision[]`**
Use an explicit cast in SQL when passing Python lists:

```sql
embedding <=> CAST(:qvec AS vector)
```

Or register pgvector with psycopg:

```python
from sqlalchemy import event
from pgvector.psycopg import register_vector

@event.listens_for(engine, "connect")
def _on_connect(dbapi_conn, _):
    try: register_vector(dbapi_conn)
    except: pass
```

**C) `TypeError: cannot convert dictionary update sequence...`**
In SQLAlchemy 2.x convert rows via `.mappings()`:

```python
res = conn.execute(sql, params)
rows = [dict(r) for r in res.mappings()]
```

**D) OpenAI embedding 400s (token limits)**
Tune caps via env:

```
EMBED_ITEM_TOKEN_CEILING=6000
EMBED_REQ_TOKEN_BUDGET=200000
EMBED_MAX_ITEMS_PER_REQ=96
```

**E) n8n "readOnly/global" errors**
Use:

```js
let store;
try {
  store = (typeof getWorkflowStaticData === 'function')
    ? getWorkflowStaticData('global')
    : (globalThis.__meet_seen = globalThis.__meet_seen || {});
} catch { store = (globalThis.__meet_seen = globalThis.__meet_seen || {}); }
```

**F) Wrong organiser in DB**
Double-check **Edit Fields → account\_email** in each branch and use the Code node's `pick($json.account_email, root.account_email, ...)`.

---

## 7) Project layout

```
.
├─ app.py                 # FastAPI service (/ingest, /ask, /chat)
├─ app_ui.py              # Streamlit "Ask" page
├─ app_chat_ui.py         # Streamlit chat-style page
├─ docker-compose.yml     # Postgres
├─ README.md
├─ .env / .env.example
└─ n8n/                   # (optional) export of the workflow JSON
```

---

## 8) Security / guardrails

* `/ingest` protected with `Authorization: Bearer <INGEST_TOKEN>`.
* Keep lists of allowed organiser emails (optional validation step in `/ingest`).
* All raw data stays in your DB; only embeddings + answers call OpenAI.

---

## 9) Teardown

```bash
# Stop UI/API
# (In the terminal tabs where they run) Ctrl+C

# Deactivate venv
deactivate  # Windows: deactivate

# Stop & remove DB + volume
docker compose down -v
```

---

## 10) Next steps (nice-to-haves)

* Attach Drive `webViewLink` to citations in UI.
* Add per-organiser filters in UI (`account_email`).
* Swap to local embeddings (e.g., `bge-small`) if you want offline mode.
* Auth for the UI (Streamlit secrets / SSO).
* Export answers + citations to a Slack channel.

---

That's it. With this README you can bring up the DB, run the API + UI, connect n8n for two organiser folders, and test end-to-end.
