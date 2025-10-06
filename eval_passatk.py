import csv
from pathlib import Path
from datetime import datetime
from mxeval.evaluation import evaluate_functional_correctness as eval_fc

# Configuration
SAMPLES_FILE = "python_chinese_generated_samples.jsonl"
PROBLEM_FILE = "data/python/Chinese.jsonl"
K = [1, 10, 100]
TIMEOUT_SEC = 15
N_WORKERS = 8
CSV_OUT = "results.csv"
HARNESS = "mxeval"


def main():
    samples_path = Path(SAMPLES_FILE).resolve()
    if not samples_path.exists():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

    metrics = eval_fc(
        sample_file=str(samples_path),
        k=K,
        n_workers=N_WORKERS,
        timeout=TIMEOUT_SEC,
        problem_file=PROBLEM_FILE,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "timestamp": timestamp,
        "samples_file": str(samples_path),
        "harness": HARNESS,
    }

    metric_keys = []
    for k in K:
        key = f"pass@{k}"
        row[key] = metrics.get(key, "")
        metric_keys.append(key)

    # write CSV
    fieldnames = ["timestamp", "samples_file", "harness"] + metric_keys
    write_header = not Path(CSV_OUT).exists()
    with open(CSV_OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)

    # print a compact summary
    print(f"OK → {CSV_OUT}")
    print(" ".join([f"{key}={row.get(key, '')}" for key in metric_keys]))


if __name__ == "__main__":
    main()
