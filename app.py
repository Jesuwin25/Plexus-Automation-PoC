# app.py
import os, json, datetime
from functools import lru_cache
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from openai import OpenAI

# ------------------------- Config -------------------------
DB_URL = os.getenv("DB_URL", "postgresql+psycopg://app:app@localhost:15432/meetrepo")
INGEST_TOKEN = os.getenv("INGEST_TOKEN", "ingest-secret-123")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Embeddings model (≈8k token window per *item*)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

# Soft ceilings to avoid 400s:
# ~4 chars ≈ 1 token (fast, conservative heuristic)
CHARS_PER_TOKEN = 4
ITEM_TOKENS_SOFT_CAP = int(os.getenv("EMBED_ITEM_TOKEN_CEILING", "6000"))      # per item
ITEM_CHARS_SOFT_CAP = ITEM_TOKENS_SOFT_CAP * CHARS_PER_TOKEN

# Per-request limits (OpenAI has ~300k tokens/request)
REQ_TOKENS_SOFT_CAP = int(os.getenv("EMBED_REQ_TOKEN_BUDGET", "200000"))
MAX_ITEMS_PER_REQUEST = int(os.getenv("EMBED_MAX_ITEMS_PER_REQ", "96"))

client = OpenAI(api_key=OPENAI_API_KEY)
engine = create_engine(DB_URL, future=True, pool_pre_ping=True)
app = FastAPI()


# ------------------------- Models -------------------------
class Chunk(BaseModel):
    chunk_text: str
    speakers: Optional[Dict[str, Any]] = None
    start_ts: Optional[str] = None
    end_ts: Optional[str] = None

class IngestPayload(BaseModel):
    title: str
    meeting_date: datetime.datetime | str
    account_email: str
    source_url: Optional[str] = None
    raw_text: str
    chunks: List[Chunk]
    # Optional de-dupe hints from n8n (Google Drive)
    drive_file_id: Optional[str] = None
    drive_revision: Optional[str] = None

class AskPayload(BaseModel):
    question: str
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    account_email: Optional[str] = None
    k: int = 12


# ------------------------- Helpers -------------------------
def _approx_tokens(s: str) -> int:
    return max(1, len(s) // CHARS_PER_TOKEN)

def _truncate_to_tokens(s: str, max_tokens: int) -> str:
    max_chars = max_tokens * CHARS_PER_TOKEN
    return s if len(s) <= max_chars else s[:max_chars]

def _split_by_paragraphs(s: str, max_chars: int) -> List[str]:
    """Split by paragraphs first; if a piece is still long, hard-cut."""
    if len(s) <= max_chars:
        return [s]
    parts: List[str] = []
    buf: List[str] = []
    cur = 0
    for p in s.split("\n\n"):
        L = len(p) + 2
        if cur + L > max_chars:
            if buf:
                parts.append("\n\n".join(buf))
            buf = [p]
            cur = len(p)
        else:
            buf.append(p)
            cur += L
    if buf:
        parts.append("\n\n".join(buf))
    out: List[str] = []
    for piece in parts:
        if len(piece) <= max_chars:
            out.append(piece)
        else:
            for i in range(0, len(piece), max_chars):
                out.append(piece[i:i + max_chars])
    return out

def _prepare_texts_for_embedding(texts: List[str]) -> List[str]:
    safe: List[str] = []
    for t in texts:
        if not t:
            continue
        if len(t) <= ITEM_CHARS_SOFT_CAP:
            safe.append(t)
        else:
            safe.extend(_split_by_paragraphs(t, ITEM_CHARS_SOFT_CAP))
    return safe

def _make_batches(texts: List[str]) -> List[List[str]]:
    """
    Make batches that respect both per-item soft cap and per-request token budget.
    """
    batches: List[List[str]] = []
    cur: List[str] = []
    cur_tokens = 0

    for t in texts:
        # Clamp each item first
        t = _truncate_to_tokens(t, ITEM_TOKENS_SOFT_CAP)
        t_tokens = _approx_tokens(t)

        # If adding this item would break budget or size, flush the batch
        if cur and (cur_tokens + t_tokens > REQ_TOKENS_SOFT_CAP or len(cur) >= MAX_ITEMS_PER_REQUEST):
            batches.append(cur)
            cur, cur_tokens = [], 0

        # Pathological case: if a single (already clamped) item still exceeds budget, slice it
        if t_tokens > REQ_TOKENS_SOFT_CAP:
            slice_chars = (REQ_TOKENS_SOFT_CAP // 2) * CHARS_PER_TOKEN
            for i in range(0, len(t), slice_chars):
                batches.append([t[i:i + slice_chars]])
            continue

        cur.append(t)
        cur_tokens += t_tokens

    if cur:
        batches.append(cur)
    return batches

def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed texts while staying under safe limits. Returns vectors in input order.
    """
    if not texts:
        return []
    vectors: List[List[float]] = []
    for batch in _make_batches(texts):
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend([d.embedding for d in resp.data])
    return vectors

@lru_cache(maxsize=1)
def _has_drive_columns() -> bool:
    """
    Detect if meet_transcript has (drive_file_id, drive_revision) columns.
    Lets this file run even if you haven't added the columns yet.
    """
    try:
        with engine.begin() as conn:
            row = conn.execute(text("""
                SELECT COUNT(*) = 2 AS ok
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name   = 'meet_transcript'
                  AND column_name IN ('drive_file_id', 'drive_revision')
            """)).scalar_one()
            return bool(row)
    except SQLAlchemyError:
        return False


# ------------------------- Routes -------------------------
@app.post("/ingest")
def ingest(p: IngestPayload, authorization: str = Header(None)):
    if authorization != f"Bearer {INGEST_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")

    with engine.begin() as conn:
        # 0) Optional server-side idempotency (only if drive_* columns exist AND values provided)
        if _has_drive_columns() and p.drive_file_id and p.drive_revision:
            existing = conn.execute(
                text("""
                    SELECT id FROM meet_transcript
                    WHERE account_email = :e
                      AND drive_file_id  = :fid
                      AND drive_revision = :rev
                    ORDER BY id DESC LIMIT 1
                """),
                {"e": p.account_email, "fid": p.drive_file_id, "rev": p.drive_revision}
            ).scalar_one_or_none()
            if existing is not None:
                # Duplicate of same file revision → skip chunk insert entirely
                return {"ok": True, "duplicate": True, "transcript_id": existing}

        # 1) Insert transcript row (with or without drive_* columns)
        if _has_drive_columns():
            tid = conn.execute(
                text("""
                    INSERT INTO meet_transcript
                      (title, meeting_date, account_email, source_url, text, drive_file_id, drive_revision)
                    VALUES
                      (:t, :d, :e, :s, :x, :fid, :rev)
                    RETURNING id
                """),
                {
                    "t": p.title, "d": p.meeting_date, "e": p.account_email,
                    "s": p.source_url, "x": p.raw_text,
                    "fid": p.drive_file_id, "rev": p.drive_revision
                }
            ).scalar_one()
        else:
            tid = conn.execute(
                text("""
                    INSERT INTO meet_transcript
                      (title, meeting_date, account_email, source_url, text)
                    VALUES
                      (:t, :d, :e, :s, :x)
                    RETURNING id
                """),
                {"t": p.title, "d": p.meeting_date, "e": p.account_email, "s": p.source_url, "x": p.raw_text}
            ).scalar_one()

        # 2) Fan-out overly long chunk_texts → safe pieces
        expanded_texts: List[str] = []
        piece_counts: List[int] = []
        for ch in p.chunks:
            pieces = _prepare_texts_for_embedding([ch.chunk_text])
            if not pieces and ch.chunk_text:
                pieces = [_truncate_to_tokens(ch.chunk_text, ITEM_TOKENS_SOFT_CAP)]
            expanded_texts.extend(pieces)
            piece_counts.append(len(pieces))

        # 3) Embed all safe pieces (batched)
        vecs = embed_texts(expanded_texts)

        # 4) Write back one DB row per *original* chunk (mean pool if it fanned out)
        idx = 0
        for ch, n_pieces in zip(p.chunks, piece_counts):
            if n_pieces == 0:
                continue
            these_vecs = vecs[idx: idx + n_pieces]
            first_piece_index = idx
            idx += n_pieces

            if len(these_vecs) == 1:
                final_vec = these_vecs[0]
                final_text = expanded_texts[first_piece_index]
            else:
                dim = len(these_vecs[0])
                sums = [0.0] * dim
                for v in these_vecs:
                    for j in range(dim):
                        sums[j] += v[j]
                final_vec = [s / len(these_vecs) for s in sums]
                final_text = expanded_texts[first_piece_index]  # keep first piece's text

            speakers_json = json.dumps(ch.speakers) if ch.speakers else None

            conn.execute(
                text("""
                    INSERT INTO meet_chunk
                      (transcript_id, start_ts, end_ts, speakers, chunk_text, embedding)
                    VALUES
                      (:tid, :st, :et, CAST(:spk AS JSONB), :txt, :emb)
                """),
                {
                    "tid": tid,
                    "st": ch.start_ts,
                    "et": ch.end_ts,
                    "spk": speakers_json,
                    "txt": final_text,
                    "emb": final_vec,
                }
            )

    return {"ok": True}

def _vec_literal(vec):
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"

def search_chunks(conn, q: str, k: int, date_from=None, date_to=None, account_email=None):
    # Embed query
    qvec_list = embed_texts([q])[0]
    qvec = _vec_literal(qvec_list)  # we’ll CAST this on the Postgres side

    # Optional filters
    filters = []
    if date_from:     filters.append("t.meeting_date >= :df")
    if date_to:       filters.append("t.meeting_date < :dt")
    if account_email: filters.append("t.account_email = :ae")
    where = " AND ".join(filters) or "TRUE"

    sql = text(f"""
        WITH vec AS (
            SELECT id, transcript_id, chunk_text,
                   1 - (embedding <=> CAST(:qvec AS vector)) AS score_vec
            FROM meet_chunk
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :k
        ),
        fts AS (
            SELECT c.id, c.transcript_id, c.chunk_text,
                   ts_rank_cd(
                     to_tsvector('simple', c.chunk_text),
                     plainto_tsquery('simple', :q)
                   ) AS score_fts
            FROM meet_chunk c
            WHERE to_tsvector('simple', c.chunk_text) @@ plainto_tsquery('simple', :q)
            ORDER BY score_fts DESC
            LIMIT :k
        ),
        unioned AS (
            SELECT id, transcript_id, chunk_text, score_vec AS score, 'vec' AS src FROM vec
            UNION
            SELECT id, transcript_id, chunk_text, score_fts AS score, 'fts' AS src FROM fts
        )
        SELECT u.id, u.transcript_id, u.chunk_text, u.src, u.score,
               t.title, t.meeting_date, t.account_email, t.source_url
        FROM unioned u
        JOIN meet_transcript t ON t.id = u.transcript_id
        WHERE {where}
        ORDER BY score DESC
        LIMIT :k
    """)
    params = {"qvec": _vec_literal(qvec_list), "q": q, "k": k, "df": date_from, "dt": date_to, "ae": account_email}
    res = conn.execute(sql, params)
    return [dict(row) for row in res.mappings()]

# --- add near your other pydantic models ---
class ChatTurn(BaseModel):
    role: str  # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    # full chat so far; append the newest user message on the client
    messages: List[ChatTurn]
    # optional filters for retrieval
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    account_email: Optional[str] = None
    k: int = 12  # how many chunks to retrieve

class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    used_chunks: List[Dict[str, Any]]  # raw snippets in case the UI wants to show them

def _latest_user_question(messages: List[Dict[str, str]]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"].strip()
    return ""

def _build_context_snippets(hits: List[Dict[str, Any]]) -> str:
    # cap snippet length so the prompt stays small
    def clip(s: str, n=700): return s if len(s) <= n else s[:n] + "…"
    return "\n\n".join(
        f"[{i+1}] {h['title']} ({h['meeting_date']}): {clip(h['chunk_text'])}"
        for i, h in enumerate(hits)
    )

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Multi-turn RAG:
    - We retrieve on the latest user message only
    - We pass a compact chat history to help resolve pronouns/follow-ups
    - The model must answer strictly from snippets and cite [1], [2]...
    """
    # 1) pull the latest user question
    question = _latest_user_question([m.dict() if isinstance(m, ChatTurn) else m for m in req.messages])
    if not question:
        raise HTTPException(status_code=400, detail="No user message found.")

    # 2) retrieve relevant chunks for the latest question
    with engine.begin() as conn:
        hits = search_chunks(
            conn,
            q=question,
            k=req.k,
            date_from=req.date_from,
            date_to=req.date_to,
            account_email=req.account_email,
        )

    # 3) build RAG prompt
    context = _build_context_snippets(hits) if hits else "No matching snippets."
    # include a skinny chat history (last 4 turns) to aid follow-ups
    history_tail = req.messages[-4:]

    sys = (
        "You are a meeting insights analyst.\n"
        "Answer ONLY using the snippets provided.\n"
        "If you cannot find an answer in the snippets, say so briefly.\n"
        "Cite sources like [1], [3] referencing the snippet indices below.\n"
        "Keep answers crisp; include 3–7 bullet points when the question asks for a summary."
    )

    # assemble messages for the LLM
    llm_messages = [{"role": "system", "content": sys}]
    llm_messages.extend([{"role": m.role, "content": m.content} for m in history_tail])
    llm_messages.append({
        "role": "user",
        "content": f"Question: {question}\n\nSnippets:\n{context}"
    })

    # 4) call the model
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=llm_messages,
        temperature=0.2,
    )
    answer = completion.choices[0].message.content

    # 5) prepare citations + raw used chunks for the UI
    citations = [
        {
            "rank": i+1,
            "transcript_id": h["transcript_id"],
            "title": h["title"],
            "meeting_date": str(h["meeting_date"]),
            "source_url": h["source_url"],
        }
        for i, h in enumerate(hits)
    ]
    used_chunks = [
        {"rank": i+1, "chunk_text": h["chunk_text"], "transcript_id": h["transcript_id"]}
        for i, h in enumerate(hits)
    ]

    return ChatResponse(answer=answer, citations=citations, used_chunks=used_chunks)


@app.post("/ask")
def ask(p: AskPayload):
    with engine.begin() as conn:
        hits = search_chunks(conn, p.question, p.k, p.date_from, p.date_to, p.account_email)

    context = "\n\n".join(
        f"[{i+1}] {h['title']} ({h['meeting_date']}): {h['chunk_text'][:700]}"
        for i, h in enumerate(hits)
    )

    prompt = f"""You are an analyst. Answer the question using ONLY the snippets.
Return: brief answer + 3–7 bullets + citations like [1], [3].
Question: {p.question}

Snippets:
{context}
"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    answer = completion.choices[0].message.content

    citations = [
        {"rank": i+1, "transcript_id": h["transcript_id"], "title": h["title"],
         "meeting_date": str(h["meeting_date"]), "source_url": h["source_url"]}
        for i, h in enumerate(hits)
    ]
    return {"answer": answer, "citations": citations}
