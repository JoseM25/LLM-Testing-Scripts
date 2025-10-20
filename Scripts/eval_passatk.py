import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter
from mxeval.evaluation import evaluate_functional_correctness as eval_fc
from mxeval.data import stream_jsonl

# Configuration
MODEL = "deepseek-reasoner"
PROGRAMMING_LANGUAGE = "java"
NATURAL_LANGUAGE = "Spanish"
SAMPLES_FILE = (
    f"results/samples/{MODEL}_{PROGRAMMING_LANGUAGE}_{NATURAL_LANGUAGE}_samples.jsonl"
)
PROBLEM_FILE = f"data/{PROGRAMMING_LANGUAGE}/{NATURAL_LANGUAGE}.jsonl"
K = 1
TIMEOUT_SEC = 15
N_WORKERS = 8
CSV_OUT = "results/results.csv"
PROBLEM_LIMIT = 4  # Set to None to use all problems


def get_samples_metadata():
    natural_languages = []
    programming_languages = []
    models = []
    task_counts = Counter()

    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            natural_languages.append(sample.get("natural_language", "Unknown"))
            programming_languages.append(sample.get("language", "Unknown"))
            models.append(sample.get("model", "Unknown"))

            task_counts[sample.get("task_id", "unknown")] += 1

    # Get most common natural language
    natural_language = (
        Counter(natural_languages).most_common(1)[0][0]
        if natural_languages
        else "Unknown"
    )

    # Get most common programming language
    programming_language = (
        Counter(programming_languages).most_common(1)[0][0]
        if programming_languages
        else "Unknown"
    )
    # Get most common model
    model = Counter(models).most_common(1)[0][0] if models else "Unknown"
    # Get N as the count for the most common task
    n = task_counts.most_common(1)[0][1] if task_counts else 0

    return n, natural_language, programming_language, model


def load_problem_subset(limit: int):
    if limit == 0:
        raise ValueError("PROBLEM_LIMIT must be greater than zero when set.")
    problems = {}
    for idx, problem in enumerate(stream_jsonl(PROBLEM_FILE)):
        if idx >= limit:
            break
        problems[problem["task_id"]] = problem
    if not problems:
        raise ValueError(
            f"No problems loaded from {PROBLEM_FILE}; check PROBLEM_LIMIT and file contents."
        )
    return problems


def calculate_metrics():
    samples_path = Path(SAMPLES_FILE).resolve()
    if not samples_path.exists():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

    if PROBLEM_LIMIT is not None and PROBLEM_LIMIT < 0:
        raise ValueError("PROBLEM_LIMIT must be non-negative")

    # Get metadata from samples file
    n, natural_language, programming_language, model = get_samples_metadata()

    problem_source = (
        PROBLEM_FILE if PROBLEM_LIMIT is None else load_problem_subset(PROBLEM_LIMIT)
    )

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

    return metrics, n, natural_language, programming_language, model


def write_results_to_csv(metrics, n, natural_language, programming_language, model):
    key = f"pass@{K}"
    # Check if metric is missing (n < k case)
    if key not in metrics or metrics[key] is None or metrics[key] == "":
        value = "Error: N cannot be less than K"
    else:
        value = metrics[key]

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "k": K,
        "n": n,
        "natural language": natural_language,
        "programming language": programming_language,
        key: value,
        "model": model,
    }

    write_header = not Path(CSV_OUT).exists()
    with open(CSV_OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "k",
                "n",
                "natural language",
                "programming language",
                key,
                "model",
            ],
        )
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(
        f"OK → {CSV_OUT}  {key}={row[key]} "
        f"(K={K}, N={n}, Natural_Language={natural_language}, "
        f"Programming_Language={programming_language}, Model={model})"
    )


def main():
    metrics, n, natural_language, programming_language, model = calculate_metrics()
    write_results_to_csv(metrics, n, natural_language, programming_language, model)


if __name__ == "__main__":
    main()
