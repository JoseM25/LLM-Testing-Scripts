import asyncio
from dotenv import load_dotenv
from openai import (
    APIError,
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from tqdm.asyncio import tqdm_asyncio

import utils

load_dotenv()  # Load environment variables from .env file if present

# User data (customizable)
API_KEY = utils.os.getenv("DEEPSEEK_API_KEY")
client = AsyncOpenAI(
    api_key=API_KEY, base_url="https://api.deepseek.com/beta"  # Deepseek API endpoint
)
PROGRAMMING_LANGUAGE = utils.get_programming_language()
# Natural Languages to Evaluate
NATURAL_LANGUAGES = utils.get_natural_languages()
# Hard-coded system prompts per natural language
SYSTEM_PROMPTS = utils.get_system_prompts(PROGRAMMING_LANGUAGE)
# Number of samples per prompt
N = 1
# Model to use
MODEL = "deepseek-reasoner"
# Number of problems to use from each natural-language split (None means all)
PROBLEM_LIMIT = None
# Number of retries for failed requests
MAX_RETRIES = 3
# Exponential backoff base
BACKOFF_BASE = 2
# Maximum concurrent requests
MAX_CONCURRENT_REQUESTS = 8
# Retryable errors
RETRYABLE_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError)


# Validate programming language
utils.validate_language(PROGRAMMING_LANGUAGE)


# Load HumanEval-XL data files
LANG_URLS = utils.get_lang_urls(PROGRAMMING_LANGUAGE, NATURAL_LANGUAGES)

# Validate system prompts
utils.system_prompt_validation(NATURAL_LANGUAGES, SYSTEM_PROMPTS)

# Determine if the programming language uses braces
USES_BRACES = utils.get_uses_braces(PROGRAMMING_LANGUAGE)

# Prepare closing instructions per language
CLOSING_INSTRUCTIONS_PER_LANGUAGE = utils.get_closing_instructions(
    NATURAL_LANGUAGES, USES_BRACES
)

# Format system prompts with programming language and closing instructions
FORMATTED_SYSTEM_PROMPTS = utils.get_formatted_system_prompts(
    NATURAL_LANGUAGES,
    SYSTEM_PROMPTS,
    PROGRAMMING_LANGUAGE,
    CLOSING_INSTRUCTIONS_PER_LANGUAGE,
)


# Generate API calls asynchronously with retries
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]
    system_prompt = FORMATTED_SYSTEM_PROMPTS[prompt_language]
    message = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "assistant",
            "content": prompt_text.rstrip() + "\n",
            "prefix": True,
        },
    ]

    async with semaphore:
        for attempt in range(MAX_RETRIES):
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=message,
                )
                break  # If successful, exit the retry loop
            # Retryable errors
            except RETRYABLE_ERRORS as error:
                print(
                    f"Error on attempt {attempt + 1}/{MAX_RETRIES} for {prompt_id}: {error}"
                )
                if attempt == MAX_RETRIES - 1:
                    return utils.build_error_result(
                        prompt_id, PROGRAMMING_LANGUAGE, error, prompt_language, MODEL
                    )
                await asyncio.sleep(BACKOFF_BASE**attempt)  # Exponential backoff
            # Non-retryable error
            except APIError as error:
                print(f"API Error for {prompt_id}: {error}")
                return utils.build_error_result(
                    prompt_id, PROGRAMMING_LANGUAGE, error, prompt_language, MODEL
                )
        else:
            raise RuntimeError(f"Exhausted retries for {prompt_id}")

    code = response.choices[0].message.content
    if not code:
        raise ValueError(f"Empty response for {prompt_id}")
    code = utils.drop_repeated_header(
        code, PROGRAMMING_LANGUAGE, problem["entry_point"]
    )
    code = utils.ensure_closing_braces(problem["prompt"], code, PROGRAMMING_LANGUAGE)
    return utils.build_result(
        prompt_id, PROGRAMMING_LANGUAGE, code, prompt_language, MODEL
    )


async def main():
    if PROBLEM_LIMIT is not None and PROBLEM_LIMIT < 0:
        raise ValueError("PROBLEM_LIMIT must be non-negative")

    # Limit concurrent requests
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    tasks = []
    problem_counts = {}

    for prompt_language in NATURAL_LANGUAGES:
        split = utils.load_split(prompt_language, LANG_URLS)
        count = 0
        for problem in split:
            if PROBLEM_LIMIT is not None and count >= PROBLEM_LIMIT:
                break
            count += 1
            for _ in range(N):
                tasks.append(
                    generate_problem_samples(problem, prompt_language, semaphore)
                )
        problem_counts[prompt_language] = count

    samples = await tqdm_asyncio.gather(
        *tasks, desc="Generating samples", total=len(tasks)
    )

    utils.generate_and_save_samples(
        samples, NATURAL_LANGUAGES, MODEL, PROGRAMMING_LANGUAGE, problem_counts
    )


if __name__ == "__main__":
    asyncio.run(main())
