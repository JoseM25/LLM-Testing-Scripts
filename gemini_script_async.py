from google import genai
from google.genai import types 
import asyncio
from datasets import load_dataset
from mxeval.data import write_jsonl

API_KEY = "your_gemini_api_key_here"
languages = ("English", "Spanish")
N = 20
MODEL = "gemini-2.5-pro"

dataset = load_dataset(
    "floatai/HumanEval-XL", "python", download_mode="force_redownload"
)

language_splits = [(lang_name, dataset[lang_name]) for lang_name in languages]

instructions = types.GenerateContentConfig(
    system_instruction="You are a Python coding assistant. Write only code (no comments or extra text).",
)
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    async with semaphore:
        response = await client.generate_content(
            model = MODEL,
            content = prompt_text,
            config = instructions
        )
    
    code = response.text

    return {
        "task_id": prompt_id,
        "language": "python",
        "completion": code,
        "natural_language": prompt_language,
    }

async def main():
    async with genai.Client(api_key=API_KEY).aio as client: 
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

