import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_pipeline import RagPipeline

QUESTIONS_PATH = os.path.join(os.path.dirname(__file__), "test_questions.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "eval_results.txt")

FALLBACK_PHRASE = "cannot find the answer"


def run():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    pipeline = RagPipeline()
    print("Initializing pipeline and ingesting documents...")
    pipeline.initialize()
    pipeline.ingest_documents()

    lines = []

    for case in test_cases:
        question = case["question"]
        answerable = case["answerable"]

        if not question.strip():
            line = "[SKIPPED] Empty question (edge case handled by input loop, not sent to pipeline)."
            print(line)
            lines.append(line)
            continue

        start = time.time()
        answer, matches = pipeline.answer_query(question)
        elapsed = time.time() - start

        sources = sorted({source for _, _, source in matches})
        said_no_answer = FALLBACK_PHRASE in answer.lower()

        # answerable=True should NOT trigger the fallback; answerable=False SHOULD trigger it
        passed = (said_no_answer != answerable)

        result = "PASS" if passed else "FAIL"

        block = (
            f"[{result}] ({elapsed:.2f}s) Q: {question}\n"
            f"  Expected answerable: {answerable}\n"
            f"  Retrieved sources:   {sources}\n"
            f"  Answer:              {answer}\n"
        )
        print(block)
        lines.append(block)

    pipeline.close()

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    run()
