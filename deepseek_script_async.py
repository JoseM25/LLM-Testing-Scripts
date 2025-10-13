import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from mxeval.data import write_jsonl
import re

# User data (customizable)
API_KEY = ""  
client = AsyncOpenAI(api_key=API_KEY, base_url=
    "https://api.deepseek.com/v1"  # Deepseek API endpoint
)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 1
# Model to use
MODEL = "deepseek-reasoner"

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
LANG_URLS = {
    "English": "data/python/English.jsonl",
    "Spanish": "data/python/Spanish.jsonl",
}

def load_split(lang):
    # returns a Dataset with features: task_id, prompt, test, entry_point, canonical_solution, ...
    return load_dataset("json", data_files=LANG_URLS[lang], split="train")

languages = ("English", "Spanish")
language_splits = [(lang_name, load_split(lang_name)) for lang_name in languages]

def _strip_code_fences(s: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", s, flags=re.S|re.I)
    return m.group(1).strip() if m else s.strip()

async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    print(f"Generating for {prompt_id} in {prompt_language}")

    async with semaphore:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system",
                 "content": "You are a Python coding assistant. Return ONLY valid Python code. No prose, no comments."},
                {"role": "user", "content": prompt_text},
            ],
        )

    code = response.choices[0].message.content
    code = _strip_code_fences(code)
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
        for problem in split[:4]:
            for _ in range(N):
                tasks.append(
                    generate_problem_samples(problem, prompt_language, semaphore)
                )
    samples = await asyncio.gather(*tasks)
    write_jsonl("deepseek_samples.jsonl", samples)
    print(f"Saved {len(samples)} samples to deepseek_samples.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
