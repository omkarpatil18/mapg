"""One task description for every method (MAPG, its single-CoT ablation, GraphEQA).

MAPG_TASK_NOTE (environment, default empty) is appended to every benchmark question as the systems see it, so no
method gets a convention (for example a frame of reference for left/right) that the others do not. Empty by default:
the benchmark then measures how each system resolves an unqualified relation on its own.
"""
import os


def with_task_note(question: str) -> str:
    note = os.environ.get("MAPG_TASK_NOTE", "").strip()
    return f"{question} ({note})" if note else question


def apply(rows):
    for r in rows:
        if "msp_question" in r:
            r["msp_question"] = with_task_note(r["msp_question"])
    return rows
