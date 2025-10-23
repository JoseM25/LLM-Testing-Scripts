import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter
from typing import Dict, Any
from mxeval.evaluation import evaluate_functional_correctness as eval_fc
from mxeval.data import stream_jsonl

# Configuration
MODEL = "gpt-5"
PROGRAMMING_LANGUAGE = "scala"
NATURAL_LANGUAGE = "Spanish"
SAMPLES_FILE = (
    f"results/samples/{MODEL}_{PROGRAMMING_LANGUAGE}_{NATURAL_LANGUAGE}_samples.jsonl"
)
PROBLEM_FILE = f"data/{PROGRAMMING_LANGUAGE}/{NATURAL_LANGUAGE}.jsonl"
K = 1
TIMEOUT_SEC = 15
N_WORKERS = 8
CSV_OUT = "results/results.csv"
PROBLEM_LIMIT = None  # Set to None to use all problems

# Constants
PASS_KEY = f"pass@{K}"
CSV_COLUMNS = [
    "timestamp",
    "k",
    "n",
    "natural language",
    "programming language",
    PASS_KEY,
    "model",
]


# Most common helper
def most_common(counter, default):
    return counter.most_common(1)[0][0] if counter else default


# Extract metadata from samples file
def get_samples_metadata():
    counters = {
        "natural_language": Counter(),
        "programming_language": Counter(),
        "model": Counter(),
    }
    task_counts = Counter()

    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            counters["natural_language"].update(
                [sample.get("natural_language", "Unknown")]
            )
            counters["programming_language"].update([sample.get("language", "Unknown")])
            counters["model"].update([sample.get("model", "Unknown")])
            task_counts.update([sample.get("task_id", "unknown")])

        return {
            "n": task_counts.most_common(1)[0][1] if task_counts else 0,
            "natural_language": most_common(counters["natural_language"], "Unknown"),
            "programming_language": most_common(
                counters["programming_language"], "Unknown"
            ),
            "model": most_common(counters["model"], "Unknown"),
        }


# Load a subset of problems based on limit
def load_problem_subset(limit):
    if limit == 0:
        raise ValueError("PROBLEM_LIMIT must be greater than zero when set.")
    problems: Dict[str, Any] = {}
    for idx, problem in enumerate(stream_jsonl(PROBLEM_FILE)):
        if idx >= limit:
            break
        problems[problem["task_id"]] = problem
    if not problems:
        raise ValueError(
            f"No problems loaded from {PROBLEM_FILE}; check PROBLEM_LIMIT and file contents."
        )
    return problems


# Resolve problem source based on limit
def resolve_problem_source():
    return PROBLEM_FILE if PROBLEM_LIMIT is None else load_problem_subset(PROBLEM_LIMIT)


# Calculate evaluation metrics (pass@k)
def calculate_metrics():
    samples_path = Path(SAMPLES_FILE).resolve()
    if not samples_path.exists():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

    if PROBLEM_LIMIT is not None and PROBLEM_LIMIT < 0:
        raise ValueError("PROBLEM_LIMIT must be non-negative")

    # Get metadata from samples file
    metadata = get_samples_metadata()

    problem_source = resolve_problem_source()

    metrics = (
        eval_fc(
            sample_file=str(samples_path),
            k=[K],
            n_workers=N_WORKERS,
            timeout=TIMEOUT_SEC,
            problem_file=problem_source,
        )
        or {}
    )

    return metrics, metadata


# Write results to CSV file
def write_results_to_csv(metrics, metadata):
    # Check if metric is missing (n < k case)
    value = metrics.get(PASS_KEY) or "Error: N cannot be less than K"

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "k": K,
        "n": metadata["n"],
        "natural language": metadata["natural_language"],
        "programming language": metadata["programming_language"],
        PASS_KEY: value,
        "model": metadata["model"],
    }

    write_header = not Path(CSV_OUT).exists()
    with open(CSV_OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(
        f"OK → {CSV_OUT}  {PASS_KEY}={row[PASS_KEY]} "
        f"(K={K}, N={metadata['n']}, Natural_Language={metadata['natural_language']}, "
        f"Programming_Language={metadata['programming_language']}, Model={metadata['model']})"
    )


def main():
    metrics, metadata = calculate_metrics()
    write_results_to_csv(metrics, metadata)


if __name__ == "__main__":
    main()
