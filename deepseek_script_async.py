import asyncio
import os
import re
from dotenv import load_dotenv
from openai import (
    AsyncOpenAI,
    APIError,
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from datasets import load_dataset
from tqdm.asyncio import tqdm_asyncio
from mxeval.data import write_jsonl

load_dotenv()  # Load environment variables from .env file if present

# User data (customizable)
API_KEY = os.getenv("DEEPSEEK_API_KEY")
client = AsyncOpenAI(
    api_key=API_KEY, base_url="https://api.deepseek.com/v1"  # Deepseek API endpoint
)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 20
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


# Load all language splits
language_splits = [(lang_name, load_split(lang_name)) for lang_name in languages]


# Strip Markdown-style code fences if present
def strip_code_fences(code):
    match = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return code.strip()


# Generate API calls asynchronously with retries
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    async with semaphore:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a Python coding assistant. Write only code (no comments or extra text).",
                        },
                        {"role": "user", "content": prompt_text},
                    ],
                )
                break  # If successful, exit the retry loop
            # Retryable errors
            except (APIConnectionError, APITimeoutError, RateLimitError) as e:
                print(
                    f"Error on attempt {attempt + 1}/{max_retries} for {prompt_id}: {e}"
                )
                if attempt == max_retries - 1:
                    return {
                        "task_id": prompt_id,
                        "language": "python",
                        "completion": f"# ERROR: {str(e)}",
                        "natural_language": prompt_language,
                    }
                await asyncio.sleep(2**attempt)  # Exponential backoff
            # Non-retryable error
            except APIError as e:
                print(f"API Error for {prompt_id}: {e}")
                return {
                    "task_id": prompt_id,
                    "language": "python",
                    "completion": f"# ERROR: {str(e)}",
                    "natural_language": prompt_language,
                }

    code = response.choices[0].message.content
    if not code:
        raise ValueError(f"Empty response for {prompt_id}")
    code = strip_code_fences(code)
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
    samples = await tqdm_asyncio.gather(
        *tasks, desc="Generating samples", total=len(tasks)
    )
    write_jsonl("deepseek_samples.jsonl", samples)
    print(f"Saved {len(samples)} samples to deepseek_samples.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
