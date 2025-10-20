import asyncio
from openai import (
    AsyncOpenAI,
    APIError,
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv
import utils as utils

load_dotenv()

# User data (customizable)
API_KEY = utils.os.getenv("OPENAI_API_KEY")
client = AsyncOpenAI(api_key=API_KEY)
PROGRAMMING_LANGUAGE = "java"
# Languages to Evaluate
NATURAL_LANGUAGES = ("English", "Spanish")
# Hard-coded system prompts per natural language
SYSTEM_PROMPTS = {
    "English": (
        "You are a {programming_language} coding assistant. "
        "Continue the function BODY from the given prefix. "
        "{closing_instruction}"
        "Do NOT repeat the signature, imports, or add comments."
    ),
    "Spanish": (
        "Eres un asistente de codificación en {programming_language}. "
        "Continúa el CUERPO de la función desde el prefijo proporcionado. "
        "{closing_instruction}"
        "NO repitas la firma, los imports ni agregues comentarios."
    ),
}
# Number of samples per prompt
N = 1
# Model to use
MODEL = "gpt-5"
# Number of problems to use from each natural-language split (None means all)
PROBLEM_LIMIT = 4

# Validate programming language
utils.validate_language(PROGRAMMING_LANGUAGE)

# Load HumanEval-XL for Python. This returns a dict of natural-language splits
LANG_URLS = utils.get_lang_urls(PROGRAMMING_LANGUAGE, NATURAL_LANGUAGES)

# Validate system prompts
utils.system_prompt_validation(NATURAL_LANGUAGES, SYSTEM_PROMPTS)


# Generate API calls asynchronously with retries
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]
    closing_instruction = ""
    if PROGRAMMING_LANGUAGE.lower() in utils.BRACE_LANGUAGES:
        closing_instruction = utils.CLOSING_INSTRUCTIONS.get(prompt_language, "")
    system_prompt = SYSTEM_PROMPTS[prompt_language].format(
        programming_language=PROGRAMMING_LANGUAGE,
        closing_instruction=closing_instruction,
    )

    async with semaphore:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Call the OpenAI API
                response = await client.responses.create(
                    model=MODEL,
                    instructions=system_prompt,
                    input=prompt_text,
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
                        "language": PROGRAMMING_LANGUAGE,
                        "completion": f"# ERROR: {str(e)}",
                        "natural_language": prompt_language,
                        "model": MODEL,
                    }
                await asyncio.sleep(2**attempt)  # Exponential backoff
            # Non-retryable errors
            except APIError as e:
                print(f"API Error for {prompt_id}: {e}")
                return {
                    "task_id": prompt_id,
                    "language": PROGRAMMING_LANGUAGE,
                    "completion": f"# ERROR: {str(e)}",
                    "natural_language": prompt_language,
                    "model": MODEL,
                }

    code = response.output_text
    if not code:
        raise ValueError(f"Empty response for {prompt_id}")
    code = utils.drop_repeated_header(
        code, PROGRAMMING_LANGUAGE, problem["entry_point"]
    )
    code = utils.ensure_closing_braces(problem["prompt"], code, PROGRAMMING_LANGUAGE)
    return {
        "task_id": prompt_id,
        "language": PROGRAMMING_LANGUAGE,
        "completion": code,
        "natural_language": prompt_language,
        "model": MODEL,
    }


async def main():
    if PROBLEM_LIMIT is not None and PROBLEM_LIMIT < 0:
        raise ValueError("PROBLEM_LIMIT must be non-negative")

    # Limit concurrent requests
    semaphore = asyncio.Semaphore(8)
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
