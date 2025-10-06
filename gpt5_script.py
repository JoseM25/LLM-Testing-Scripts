from openai import OpenAI
from datasets import load_dataset
from mxeval.data import write_jsonl

# User data (customizable)
API_KEY = "your_openai_api_key_here"
client = OpenAI(api_key=API_KEY)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 20
# Model to use
MODEL = "gpt-5"

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
dataset = load_dataset(
    "floatai/HumanEval-XL", "python", download_mode="force_redownload"
)

language_splits = [(lang_name, dataset[lang_name]) for lang_name in languages]

samples = []
for prompt_language, split in language_splits:
    for problem in split:
        prompt_id = problem["task_id"]
        prompt_text = problem["prompt"]

        for _ in range(N):
            response = client.responses.create(
                model=MODEL,
                reasoning={"effort": "medium"},
                instructions="You are a Python coding assistant. "
                "Write only code (no comments or extra text).",
                input=prompt_text,
            )

            code = response.output_text
            samples.append(
                {
                    "task_id": prompt_id,
                    "language": "python",
                    "completion": code,
                    "natural_language": prompt_language,
                }
            )

write_jsonl("gpt5_samples.jsonl", samples)
print(f"Saved {len(samples)} samples to gpt5_samples.jsonl")
