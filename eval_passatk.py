import csv
from pathlib import Path
from datetime import datetime
from mxeval.evaluation import evaluate_functional_correctness as eval_fc

# Configuration
SAMPLES_FILE = "python_chinese_generated_samples.jsonl"
PROBLEM_FILE = "data/python/Chinese.jsonl"
K = 1
TIMEOUT_SEC = 15
N_WORKERS = 8
CSV_OUT = "results.csv"


def main():
    samples_path = Path(SAMPLES_FILE).resolve()
    if not samples_path.exists():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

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
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        key: metrics.get(key, ""),  # will be blank if n<k
    }

    write_header = not Path(CSV_OUT).exists()
    with open(CSV_OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", key])
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"OK → {CSV_OUT}  {key}={row[key]}")


if __name__ == "__main__":
    main()
