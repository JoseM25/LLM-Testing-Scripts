from google import genai
from google.genai import types 
import asyncio
from datasets import load_dataset
from mxeval.data import write_jsonl
import re

API_KEY = ""
languages = ("English", "Spanish")
client = genai.Client(api_key=API_KEY)
N = 1
MODEL = "gemini-2.5-pro"

LANG_URLS = {
    "English": "data/python/English.jsonl",
    "Spanish": "data/python/Spanish.jsonl",
}

def load_split(lang):
    return load_dataset("json", data_files=LANG_URLS[lang], split="train")

language_splits = [(lang_name, load_split(lang_name).select(range(4))) for lang_name in languages]



instructions = types.GenerateContentConfig(
    system_instruction="You are a Python coding assistant. Write only code (no comments or extra text).",
)

_code_fence_re = re.compile(r"```(?:python)?\s*(.*?)```", re.S | re.I)
def strip_code_fences(s: str) -> str:
    m = _code_fence_re.search(s or "")
    return (m.group(1) if m else s).strip()

async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    async with semaphore:
        response = await client.aio.models.generate_content(
            model = MODEL,
            contents = prompt_text,
            config = instructions
        )
    
    code = strip_code_fences(response.text)

    return {
        "task_id": prompt_id,
        "language": "python",
        "completion": code,
        "natural_language": prompt_language,
    }

async def main():
    semaphore = asyncio.Semaphore(8)
    tasks = []
    for prompt_language, split in language_splits:
        for problem in split:
            for _ in range(N):
                tasks.append(
                    generate_problem_samples(problem, prompt_language, semaphore)
                )
    samples = await asyncio.gather(*tasks)
    write_jsonl("gemini_samples.jsonl", samples)
    print(f"Saved {len(samples)} samples to gemini_samples.jsonl")

if __name__ == "__main__":
    asyncio.run(main())
