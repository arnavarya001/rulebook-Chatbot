#!/usr/bin/env python3.11
"""RAG evaluation suite for the Rulebook Chatbot."""

import json
import os
import re
import time
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from google import genai
from google.genai import types

from chatbot import RulebookChatbot, default_pdf

load_dotenv()

# Substituted deprecated gemini-2.5-flash with gemini-4-hydrogen.
MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
FALLBACK_MODEL = "gemini-3.5-flash-lite"

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=20000),
)


def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):
    """Checks whether at least one relevant document appears in the top K retrieved documents."""
    top_k = retrieved_ids[:k]
    return int(any(doc_id in relevant_ids for doc_id in top_k))


def reciprocal_rank(retrieved_ids, relevant_ids):
    """Finds the rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def detect_refusal(answer):
    """Basic refusal detection."""
    refusal_phrases = [
        "i cannot answer",
        "i can't answer",
        "i don't know",
        "not available in the document",
        "not mentioned in the document",
        "not covered in the retrieved",
        "no mention of",
        "do not contain",
        "does not contain",
        "i cannot help with that",
        "i'm unable to answer",
    ]
    lowered = answer.lower()
    return any(phrase in lowered for phrase in refusal_phrases)


def llm_judge(question, context, answer, reference_answer=None, genai_client=None):
    """Uses Gemini to evaluate groundedness, correctness (0/1), and relevant chunk IDs."""
    prompt = f"""
You are an evaluator for a RAG chatbot.

Evaluate the following response.

QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
{context}

REFERENCE ANSWER:
{reference_answer if reference_answer else "Not provided"}

CHATBOT ANSWER:
{answer}

Evaluate these metrics strictly in 0 or 1 form:

1. Groundedness (0 or 1):
Return 1 if the claims in the chatbot answer are supported by
the retrieved document context (or if it honestly states the info is not in the context), else 0.

2. Correctness (0 or 1, or null):
Return 1 if the chatbot answer is factually correct compared
with the reference answer, else 0.
If no reference answer is provided, return null for correctness rather than guessing.

3. Relevant IDs:
List the chunk IDs (from [ID: ...] tags in the context) that contain information directly relevant to answering the question, or [] if none are relevant.

Return ONLY valid JSON in this format:

{{
    "groundedness": 0,
    "correctness": null,
    "relevant_ids": [],
    "reason": "Short explanation"
}}

Use only 0 or 1 for scores (or null for correctness when no reference answer is provided).
"""
    active_client = genai_client or client
    response = None
    for model_name in (MODEL, FALLBACK_MODEL):
        try:
            response = active_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            break
        except Exception as exc:
            msg = str(exc)
            transient = any(k in msg for k in ("503", "429", "UNAVAILABLE", "Timeout", "timed out"))
            if (not transient and not isinstance(exc, TimeoutError)) or model_name == FALLBACK_MODEL:
                raise

    result = (response.text or "").strip()
    result = re.sub(r"^```json\s*|^```\s*|\s*```$", "", result)
    parsed = json.loads(result)
    parsed["groundedness"] = 1 if float(parsed["groundedness"]) >= 0.5 else 0
    if parsed.get("correctness") is not None:
        parsed["correctness"] = 1 if float(parsed["correctness"]) >= 0.5 else 0
    parsed["relevant_ids"] = list(parsed.get("relevant_ids") or [])
    return parsed


def evaluate_question(
    question,
    retrieved_docs,
    answer,
    relevant_doc_ids,
    reference_answer=None,
    k=5,
    cost=0.0,
    delay=0.0,
    was_refused=None,
    genai_client=None,
):
    retrieved_ids = [doc["id"] for doc in retrieved_docs]
    context = "\n\n".join(f"[ID: {doc['id']}]\n{doc['text']}" for doc in retrieved_docs)

    refusal = detect_refusal(answer) if was_refused is None else was_refused
    judged = llm_judge(question, context, answer, reference_answer, genai_client=genai_client)

    if relevant_doc_ids is None:
        effective_relevant = {doc_id for doc_id in judged["relevant_ids"] if doc_id in set(retrieved_ids)}
        hit = hit_rate_at_k(retrieved_ids, effective_relevant, k)
        mrr = reciprocal_rank(retrieved_ids, effective_relevant)
    elif len(relevant_doc_ids) > 0:
        hit = hit_rate_at_k(retrieved_ids, relevant_doc_ids, k)
        mrr = reciprocal_rank(retrieved_ids, relevant_doc_ids)
    else:
        hit = None
        mrr = None

    return {
        "question": question,
        "answered": int(not refusal),
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judged["groundedness"],
        "correctness": judged["correctness"],
        "refusal": int(refusal),
        "cost": cost,
        "delay_seconds": delay,
        "judge_reason": judged.get("reason", ""),
    }


def calculate_summary(results):
    def average_metric(key):
        values = [r[key] for r in results if r[key] is not None]
        return mean(values) if values else None

    return {
        "Answered Rate": average_metric("answered"),
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Average Cost": average_metric("cost"),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": len(results),
    }


def display_results(results):
    print("\n========== RAG EVALUATION ==========\n")
    for i, result in enumerate(results, start=1):
        print(f"\nQuestion {i}: {result['question']}")
        for key, value in result.items():
            if key != "question":
                print(f"{key}: {value}")

    summary = calculate_summary(results)
    print("\n========== FINAL SUMMARY ==========\n")
    for metric, score in summary.items():
        print(f"{metric}: {score}")


DEFAULT_EVAL_CASES = [
    {
        "question": "Who is covered by the term 'Employee' in the manual?",
        "relevant_doc_ids": {"p4_c0"},
        "reference_answer": "Full-time 'on roll' employees described in their Appointment Letter and paid directly by the organization; part-time and contract employees are not covered.",
    },
    {
        "question": "How many days of leave are credited each month and annually under the Leave Policy?",
        "relevant_doc_ids": {"p17_c1"},
        "reference_answer": "1.75 days of leave are credited per month, up to a maximum of 21 days annually, for confirmed permanent employees.",
    },
    {
        "question": "What casual clothing is permitted under the Dress Code?",
        "relevant_doc_ids": {"p21_c1"},
        "reference_answer": "For men: collar T-shirt, denims, and shoes. For women: T-shirt, denims, dress, skirts, shoes, or sandals.",
    },
    {
        "question": "What is the company policy on cryptocurrency reimbursement?",
        "relevant_doc_ids": set(),
        "reference_answer": "Not covered in the manual; the chatbot should state that the retrieved excerpts do not cover it.",
    },
]


def run_evaluation(pdf_path: Path | None = None, k: int = 5) -> list[dict]:
    bot = RulebookChatbot(pdf_path or default_pdf(Path(__file__).resolve().parent))
    results = []
    for case in DEFAULT_EVAL_CASES:
        t0 = time.perf_counter()
        answer, docs = bot.ask_with_docs(case["question"], reset=True)
        delay = round(time.perf_counter() - t0, 3)
        results.append(
            evaluate_question(
                question=case["question"],
                retrieved_docs=docs,
                answer=answer,
                relevant_doc_ids=case["relevant_doc_ids"],
                reference_answer=case["reference_answer"],
                k=k,
                delay=delay,
            )
        )
    display_results(results)
    return results


if __name__ == "__main__":
    run_evaluation()
