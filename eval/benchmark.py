import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agent.graph import build_graph
from database.db_utils import get_engine
from eval.metrics import exact_match, execution_accuracy


def run_eval():
    graph = build_graph()
    engine = get_engine()

    with open("eval/questions.json", "r", encoding="utf-8") as file:
        questions = json.load(file)

    em_scores = []
    exec_scores = []

    for question in questions:
        result = graph.invoke(
            {
                "question": question["question"],
                "messages": [],
                "attempts": 0,
                "is_relevant": False,
                "force_relevant": True,
                "schema_context": "",
                "sql_query": "",
                "query_result": "",
                "final_answer": "",
                "error": "",
            }
        )
        predicted_sql = result.get("sql_query", "")
        if not predicted_sql:
            predicted_sql = "SELECT 1 WHERE 1 = 0"

        em = exact_match(predicted_sql, question["expected_sql"])
        exe = execution_accuracy(predicted_sql, question["expected_sql"], engine)
        em_scores.append(em)
        exec_scores.append(exe)
        print(f"[{'PASS' if exe else 'FAIL'}] Q{question['id']}: {question['question'][:60]}")
        if not exe:
            print(f"  Expected: {question['expected_sql']}")
            print(f"  Got:      {predicted_sql}")
            print()

    total = len(questions)
    print(
        f"\nExact Match Accuracy:     {sum(em_scores)}/{total}  "
        f"({100 * sum(em_scores) / total:.1f}%)"
    )
    print(
        f"Execution Accuracy:       {sum(exec_scores)}/{total}  "
        f"({100 * sum(exec_scores) / total:.1f}%)"
    )


if __name__ == "__main__":
    run_eval()
