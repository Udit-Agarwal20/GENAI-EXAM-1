"""Execute the five mandatory assessment questions with live progress and timing."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rag import answer_with_details, warm_up_resources

ASSESSMENT_QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]


def run_evaluation(output_path: str | Path = "assessment_results.json") -> list[dict]:
    eval_start = time.perf_counter()

    print("Warming up ChromaDB and embedding model...", flush=True)
    warm_start = time.perf_counter()
    warm_up_resources()
    print(f"Resources ready in {time.perf_counter() - warm_start:.2f}s\n", flush=True)

    results = []
    for idx, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
        print(f"[Q{idx}/{len(ASSESSMENT_QUESTIONS)}] Processing: {question}", flush=True)
        q_start = time.perf_counter()
        details = answer_with_details(question)
        q_elapsed = time.perf_counter() - q_start

        timings = details.get("timings", {})
        retrieved_count = len(details.get("retrieved_chunks", []))

        entry = {
            "id": f"Q{idx}",
            "question": question,
            "answer": details["answer"],
            "sources": details["sources"],
        }
        results.append(entry)

        print(f"  Retrieved Chunks : {retrieved_count}", flush=True)
        print(f"  Answer           : {entry['answer']}", flush=True)
        print(f"  Sources          : {entry['sources']}", flush=True)
        print(
            f"  Time Taken       : {q_elapsed:.2f}s "
            f"(retrieval={timings.get('retrieval_s', 0):.2f}s, "
            f"llm={timings.get('llm_s', 0):.2f}s, "
            f"validation={timings.get('validation_s', 0):.4f}s)\n",
            flush=True,
        )

    total_elapsed = time.perf_counter() - eval_start
    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Total Evaluation Time: {total_elapsed:.2f}s", flush=True)
    print(f"Saved assessment results to {output_path}", flush=True)
    return results


if __name__ == "__main__":
    run_evaluation()
