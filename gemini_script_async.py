import asyncio
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors
from datasets import load_dataset
from tqdm.asyncio import tqdm_asyncio
from mxeval.data import write_jsonl


load_dotenv()  # Load environment variables from .env file if present

# User data (customizable)
API_KEY = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 20
# Model to use
MODEL = "gemini-2.5-pro"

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

    print(f"Generating for {prompt_id} in {prompt_language}")

    async with semaphore:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.aio.models.generate_content(
                    model=MODEL,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction="You are a Python coding assistant. "
                        "Write only code (no comments or extra text)."
                    ),
                )
                break  # If successful, exit the retry loop
            # Retryable errors (rate limits, network issues, server errors)
            except (errors.ClientError, errors.ServerError) as e:
                print(
                    f"Retryable error on attempt {attempt + 1}/{max_retries} for {prompt_id}: {e}"
                )
                if attempt == max_retries - 1:
                    return {
                        "task_id": prompt_id,
                        "language": "python",
                        "completion": f"# ERROR: {str(e)}",
                        "natural_language": prompt_language,
                    }
                await asyncio.sleep(2**attempt)  # Exponential backoff
            except errors.APIError as e:
                print(f"Non-retryable API error for {prompt_id}: {e}")
                return {
                    "task_id": prompt_id,
                    "language": "python",
                    "completion": f"# ERROR: {str(e)}",
                    "natural_language": prompt_language,
                }

    code = response.text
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
    write_jsonl("gemini_samples.jsonl", samples)
    print(f"Saved {len(samples)} samples to gemini_samples.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
