import asyncio
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors
from tqdm.asyncio import tqdm_asyncio

import utils


load_dotenv()  # Load environment variables from .env file if present

# User data (customizable)
API_KEY = utils.os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY)
PROGRAMMING_LANGUAGE = utils.get_programming_language()
# Natural Languages to Evaluate
NATURAL_LANGUAGES = utils.get_natural_languages()
# Hard-coded system prompts per natural language
SYSTEM_PROMPTS = utils.get_system_prompts(PROGRAMMING_LANGUAGE)
# Number of samples per prompt
N = 1
# Model to use
MODEL = "gemini-2.5-pro"
# Number of problems to use from each natural-language split (None means all)
PROBLEM_LIMIT = None
# Number of retries for retryable errors
MAX_RETRIES = 3
# Exponential backoff base
BACKOFF_BASE = 2
# Maximum concurrent requests
MAX_CONCURRENT_REQUESTS = 8
# Retryable errors
RETRYABLE_ERRORS = (errors.ClientError, errors.ServerError)


# Validate programming language
utils.validate_language(PROGRAMMING_LANGUAGE)

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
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


# Post-process the completion to clean it up (Gemini-Only)
def postprocess_completion(problem, response):
    raw_code = utils.extract_completion_text(response)
    if not raw_code:
        raise ValueError(f"Empty response for {problem['task_id']}")
    code = utils.drop_repeated_header(
        raw_code, PROGRAMMING_LANGUAGE, problem["entry_point"]
    )
    code = utils.restore_leading_indent(code)
    return utils.ensure_closing_braces(problem["prompt"], code, PROGRAMMING_LANGUAGE)


# Generate API calls asynchronously with retries
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]
    system_prompt = FORMATTED_SYSTEM_PROMPTS[prompt_language]

    async with semaphore:
        for attempt in range(MAX_RETRIES):
            try:
                response = await client.aio.models.generate_content(
                    model=MODEL,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                    ),
                )
                break  # If successful, exit the retry loop
            # Retryable errors (rate limits, network issues, server errors)
            except RETRYABLE_ERRORS as error:
                print(
                    f"Retryable error on attempt {attempt + 1}/{MAX_RETRIES} "
                    f"for {prompt_id}: {error}"
                )
                if attempt == MAX_RETRIES - 1:
                    return utils.build_error_result(
                        prompt_id, PROGRAMMING_LANGUAGE, error, prompt_language, MODEL
                    )
                await asyncio.sleep(BACKOFF_BASE**attempt)  # Exponential backoff
            except errors.APIError as error:
                print(f"Non-retryable API error for {prompt_id}: {error}")
                return utils.build_error_result(
                    prompt_id, PROGRAMMING_LANGUAGE, error, prompt_language, MODEL
                )
        else:
            raise RuntimeError(f"Exhausted retries for {prompt_id}")

    raw_code = postprocess_completion(problem, response)
    return utils.build_result(
        prompt_id, PROGRAMMING_LANGUAGE, raw_code, prompt_language, MODEL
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

    # Close the aio client session
    await client.aio.aclose()

    utils.generate_and_save_samples(
        samples, NATURAL_LANGUAGES, MODEL, PROGRAMMING_LANGUAGE, problem_counts
    )


if __name__ == "__main__":
    asyncio.run(main())
