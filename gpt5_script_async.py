import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from mxeval.data import write_jsonl
import re

# User data (customizable)
API_KEY = "your_openai_api_key_here"
client = AsyncOpenAI(api_key=API_KEY)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 20
# Model to use
MODEL = "gpt-5"

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
LANG_URLS = {
    "English": "data/python/English.jsonl",
    "Spanish": "data/python/Spanish.jsonl",
}


def load_split(lang):
    # returns a Dataset with features: task_id, prompt, test, entry_point, canonical_solution, ...
    return load_dataset("json", data_files=LANG_URLS[lang], split="train")


language_splits = [(lang_name, load_split(lang_name)) for lang_name in languages]


def strip_code_fences(code):
    match = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return code.strip()


async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    print(f"Generating for {prompt_id} in {prompt_language}")

    async with semaphore:
        response = await client.responses.create(
            model=MODEL,
            reasoning={"effort": "medium"},
            instructions="You are a Python coding assistant. "
            "Write only code (no comments or extra text).",
            input=prompt_text,
        )

    code = response.output_text
    return {
        "task_id": prompt_id,
        "language": "python",
        "completion": code,
        "natural_language": prompt_language,
    }


async def main():
    # Limit concurrent requests
    semaphore = asyncio.Semaphore(8)
    tasks = []
    for prompt_language, split in language_splits:
        for problem in split:
            for _ in range(N):
                tasks.append(
                    generate_problem_samples(problem, prompt_language, semaphore)
                )
    samples = await asyncio.gather(*tasks)
    write_jsonl("gpt5_samples.jsonl", samples)
    print(f"Saved {len(samples)} samples to gpt5_samples.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
