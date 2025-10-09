import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from mxeval.data import write_jsonl

# User data (customizable)
API_KEY = "your_deepseek_api_key"  
client = AsyncOpenAI(api_key=API_KEY, base_url=
    "https://api.deepseek.ai/v1"  # Deepseek API endpoint
)
# Languages to Evaluate
languages = ("English", "Spanish")
# Number of samples per prompt
N = 20
# Model to use
MODEL = "deepseek-reasoner"

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
dataset = load_dataset(
    "floatai/HumanEval-XL", "python", download_mode="force_redownload"
)

language_splits = [(lang_name, dataset[lang_name]) for lang_name in languages]


async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]

    async with semaphore:
        response = await client.responses.create(
            model=MODEL,
            # reasoning={"effort": "medium"}, Test to see if works with deepseek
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
