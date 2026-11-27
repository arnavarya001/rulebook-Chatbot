#!/usr/bin/env python3.11
"""Rulebook RAG Chatbot using pypdf, ChromaDB, and Google Gemini."""

import argparse
import os
import re
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-4-hydrogen"
COLLECTION_NAME = "rulebook"
SYSTEM_PROMPT = (
    "You are a helpful rulebook assistant. Answer the user's question strictly "
    "using the provided rulebook excerpts and prior conversation context from those "
    "excerpts. Cite page numbers like [Page X] for your claims. If the rulebook "
    "excerpts do not contain the answer, clearly state that it is not covered in "
    "the retrieved sections."
)


def chunk_text(text: str, chunk_size: int = 1600, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, preferring natural whitespace boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            split_at = max(text.rfind("\n", start + chunk_size // 2, end), text.rfind(" ", start + chunk_size // 2, end))
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_pdf_chunks(pdf_path: Path, chunk_size: int = 1600, overlap: int = 200) -> list[dict]:
    """Extract and chunk text page-by-page from a PDF."""
    reader = PdfReader(str(pdf_path))
    items: list[dict] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
        if not cleaned:
            continue
        for idx, chunk in enumerate(chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)):
            items.append({"id": f"p{page_num}_c{idx}", "text": chunk, "page": page_num})
    if not items:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return items


class RulebookChatbot:
    def __init__(self, pdf_path: Path, db_dir: Path | None = None, top_k: int = 6):
        load_dotenv()
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or .env file.")
        self.pdf_path = pdf_path.resolve()
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        self.top_k = top_k
        self.client = genai.Client(http_options=types.HttpOptions(timeout=30000))
        db_path = db_dir or (self.pdf_path.parent / ".chroma_rulebook")
        self.chroma = chromadb.PersistentClient(path=str(db_path))
        self.collection = self._ensure_indexed()
        self.chat = self.client.chats.create(
            model=CHAT_MODEL,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )

    def _pdf_fingerprint(self) -> str:
        stat = self.pdf_path.stat()
        return f"{self.pdf_path.name}:{stat.st_size}:{int(stat.st_mtime)}"

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        # Batch requests to stay safely under per-request batch limits, retrying on 429 rate limits.
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]
            for attempt in range(4):
                try:
                    resp = self.client.models.embed_content(
                        model=EMBED_MODEL,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    vectors.extend(emb.values for emb in resp.embeddings)
                    break
                except Exception as exc:
                    if "429" not in str(exc) or attempt == 3:
                        raise
                    match = re.search(r"retryDelay[^0-9]*(\d+)", str(exc))
                    wait_s = int(match.group(1)) + 2 if match else 62
                    print(f"Embedding rate limit hit; waiting {wait_s}s before retrying...")
                    time.sleep(wait_s)
        return vectors

    def _ensure_indexed(self):
        fp = self._pdf_fingerprint()
        existing = [c.name for c in self.chroma.list_collections()]
        if COLLECTION_NAME in existing:
            col = self.chroma.get_collection(COLLECTION_NAME)
            if (col.metadata or {}).get("fingerprint") == fp and col.count() > 0:
                return col
            self.chroma.delete_collection(COLLECTION_NAME)

        chunks = load_pdf_chunks(self.pdf_path)
        print(f"Indexing {len(chunks)} chunks from {self.pdf_path.name}...")
        col = self.chroma.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "fingerprint": fp},
        )
        embeddings = self._embed([c["text"] for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        col.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"page": c["page"]} for c in chunks],
            embeddings=embeddings,
        )
        return col

    def reset_chat(self) -> None:
        self.chat = self.client.chats.create(
            model=CHAT_MODEL,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )

    def retrieve_docs(self, question: str) -> list[dict]:
        q_vec = self._embed([question], task_type="RETRIEVAL_QUERY")[0]
        n = min(self.top_k, self.collection.count())
        res = self.collection.query(query_embeddings=[q_vec], n_results=n)
        return [
            {"id": doc_id, "page": int(meta["page"]), "text": doc}
            for doc_id, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
        ]

    def retrieve(self, question: str) -> list[tuple[int, str]]:
        return [(d["page"], d["text"]) for d in self.retrieve_docs(question)]

    def ask_with_docs(self, question: str, reset: bool = False) -> tuple[str, list[dict]]:
        if reset:
            self.reset_chat()
        hits = self.retrieve_docs(question)
        context = "\n\n".join(f"[Page {d['page']}]\n{d['text']}" for d in hits)
        prompt = f"Rulebook excerpts:\n{context}\n\nQuestion: {question}"
        resp = None
        for attempt in range(3):
            try:
                resp = self.chat.send_message(prompt)
                break
            except Exception as exc:
                msg = str(exc)
                transient = any(k in msg for k in ("503", "429", "UNAVAILABLE", "Timeout", "timed out"))
                if not transient and not isinstance(exc, TimeoutError):
                    raise
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                else:
                    self.chat = self.client.chats.create(
                        model=FALLBACK_MODEL,
                        history=self.chat.get_history(),
                        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
                    )
                    resp = self.chat.send_message(prompt)
        return (resp.text or "").strip(), hits

    def ask(self, question: str) -> tuple[str, list[int]]:
        answer, hits = self.ask_with_docs(question)
        return answer, sorted({d["page"] for d in hits})


def default_pdf(base_dir: Path) -> Path:
    pdfs = sorted(base_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {base_dir}. Pass a PDF path as an argument.")
    return pdfs[0]


def main() -> None:
    from evaluate import display_results, evaluate_question, run_evaluation

    parser = argparse.ArgumentParser(description="Chat with a PDF rulebook using RAG.")
    parser.add_argument("pdf", nargs="?", type=Path, help="Path to rulebook PDF (defaults to first *.pdf in folder)")
    parser.add_argument("--eval", action="store_true", help="Run benchmark RAG evaluation suite and exit")
    args = parser.parse_args()

    pdf_path = args.pdf or default_pdf(Path(__file__).resolve().parent)
    if args.eval:
        run_evaluation(pdf_path)
        return

    bot = RulebookChatbot(pdf_path)
    print(f"Ready! Loaded '{pdf_path.name}' ({bot.collection.count()} chunks). Type 'exit' to quit.")
    eval_results: list[dict] = []

    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        t0 = time.perf_counter()
        answer, docs = bot.ask_with_docs(q)
        delay = round(time.perf_counter() - t0, 3)
        pages = sorted({d["page"] for d in docs})
        ev = evaluate_question(
            question=q,
            retrieved_docs=docs,
            answer=answer,
            relevant_doc_ids=None,
            delay=delay,
            genai_client=bot.client,
        )
        eval_results.append(ev)
        print(f"\nBot: {answer}")
        print(f"[Retrieved pages: {', '.join(map(str, pages))}]")
        print(
            f"[0/1 -> Answered: {ev['answered']} | HitRate: {ev['hit_rate_at_k']} | "
            f"Grounded: {ev['groundedness']} | Refusal: {ev['refusal']} | Delay: {delay}s]"
        )

    if eval_results:
        display_results(eval_results)


if __name__ == "__main__":
    main()
