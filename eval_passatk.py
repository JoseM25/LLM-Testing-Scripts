import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter
from mxeval.evaluation import evaluate_functional_correctness as eval_fc

# Configuration
SAMPLES_FILE = "gemini_samples.jsonl"
PROBLEM_FILE = "data/python/Spanish.jsonl"
K = 1
TIMEOUT_SEC = 15
N_WORKERS = 8
CSV_OUT = "results.csv"


def get_samples_metadata(samples_file):
    languages = []
    models = []
    task_counts = Counter()

    with open(samples_file, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            languages.append(sample.get("natural_language", "Unknown"))
            models.append(sample.get("model", "Unknown"))
            task_counts[sample.get("task_id", "unknown")] += 1

    # Get most common language
    language = Counter(languages).most_common(1)[0][0] if languages else "Unknown"
    # Get most common model
    model = Counter(models).most_common(1)[0][0] if models else "Unknown"
    # Get N as the count for the most common task
    n = task_counts.most_common(1)[0][1] if task_counts else 0

    return n, language, model


def main():
    samples_path = Path(SAMPLES_FILE).resolve()
    if not samples_path.exists():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

    # Get metadata from samples file
    n, language, model = get_samples_metadata(str(samples_path))

    metrics = (
        eval_fc(
            sample_file=str(samples_path),
            k=[K],
            n_workers=N_WORKERS,
            timeout=TIMEOUT_SEC,
            problem_file=PROBLEM_FILE,
        )
        or {}
    )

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
        "language": language,
        "model": model,
        key: value,
    }

    write_header = not Path(CSV_OUT).exists()
    with open(CSV_OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "k", "n", "language", "model", key])
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"OK → {CSV_OUT}  {key}={row[key]} (K={K}, N={n}, Language={language}, Model={model})")


if __name__ == "__main__":
    main()
