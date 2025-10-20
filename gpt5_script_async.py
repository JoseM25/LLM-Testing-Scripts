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
API_KEY = os.getenv("OPENAI_API_KEY")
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

# Supported programming languages
SUPPORTED_LANGUAGES = [
    "csharp",
    "go",
    "java",
    "javascript",
    "kotlin",
    "perl",
    "php",
    "python",
    "ruby",
    "scala",
    "swift",
    "typescript",
]

BRACE_LANGUAGES = {
    "csharp",
    "go",
    "java",
    "javascript",
    "kotlin",
    "perl",
    "php",
    "scala",
    "swift",
    "typescript",
}

CLOSING_INSTRUCTIONS = {
    "English": "Finish by closing any remaining braces for the function and enclosing scopes. ",
    "Spanish": "Termina cerrando las llaves restantes de la función y de los ámbitos que la contienen. ",
}

HEADER_PATTERNS = {
    "python": r"(def\s+{name}\s*\([^)]*\):\s*\n)",
    "java": r"([^\n]*\b{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "javascript": r"((?:function\s+{name}\s*\(|{name}\s*=\s*\([^)]*\)\s*=>\s*\{))",
    "typescript": r"((?:function\s+{name}\s*\(|{name}\s*=\s*\([^)]*\)\s*=>\s*\{))",
    "csharp": r"([^\n]*\b{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "go": r"(\bfunc\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "kotlin": r"(\bfun\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "php": r"(\bfunction\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "ruby": r"(\bdef\s+{name}\b[^\n]*\n)",
    "scala": r"(\bdef\s+{name}\s*\([^)]*\)\s*=\s*\{\s*\n?)",
    "swift": r"(\bfunc\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "perl": r"(\bsub\s+{name}\b[^\n]*\n)",
}


def drop_repeated_header(raw, prog_lang, entry_point):
    code = strip_code_fences(raw)
    pat = HEADER_PATTERNS.get(prog_lang.lower())
    if pat:
        pat = pat.replace("{name}", re.escape(entry_point))
        m = re.search(pat, code, flags=re.I | re.S)
        if m:
            return code[m.end() :].lstrip()
    return code


# Validate programming language
if PROGRAMMING_LANGUAGE not in SUPPORTED_LANGUAGES:
    raise ValueError(
        f"Unsupported programming language: '{PROGRAMMING_LANGUAGE}'. "
        f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}"
    )


# Load HumanEval-XL data files
def get_lang_urls(prog_lang, natural_langs):
    return {
        nat_lang: f"data/{prog_lang}/{nat_lang}.jsonl" for nat_lang in natural_langs
    }


# Load HumanEval-XL for Python. This returns a dict of natural-language splits
LANG_URLS = get_lang_urls(PROGRAMMING_LANGUAGE, NATURAL_LANGUAGES)

for nat_lang in NATURAL_LANGUAGES:
    if nat_lang not in SYSTEM_PROMPTS:
        raise ValueError(f"Missing system prompt for natural language '{nat_lang}'")


def load_split(lang):
    # returns a Dataset with features: task_id, prompt, test, entry_point, canonical_solution, ...
    return load_dataset("json", data_files=LANG_URLS[lang], split="train")


# Strip Markdown-style code fences if present
def strip_code_fences(code):
    # Try language-specific fence first, then generic
    pattern = rf"```(?:{PROGRAMMING_LANGUAGE})?\s*(.*?)```"
    match = re.search(pattern, code, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return code.strip()


def collect_unclosed_brace_indents(source):
    stack = []
    for line in source.splitlines():
        indent = line[: len(line) - len(line.lstrip(" \t"))]
        for char in line:
            if char == "{":
                stack.append(indent)
            elif char == "}":
                if stack:
                    stack.pop()
    return stack


def ensure_closing_braces(prompt, code, prog_lang):
    if prog_lang.lower() not in BRACE_LANGUAGES:
        return code
    unclosed = collect_unclosed_brace_indents(prompt + code)
    if not unclosed:
        return code
    trimmed = code.rstrip()
    if trimmed:
        trimmed += "\n"
    for indent in reversed(unclosed):
        trimmed += f"{indent}}}\n"
    return trimmed


# Generate API calls asynchronously with retries
async def generate_problem_samples(problem, prompt_language, semaphore):
    prompt_id = problem["task_id"]
    prompt_text = problem["prompt"]
    closing_instruction = ""
    if PROGRAMMING_LANGUAGE.lower() in BRACE_LANGUAGES:
        closing_instruction = CLOSING_INSTRUCTIONS.get(prompt_language, "")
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
    code = drop_repeated_header(code, PROGRAMMING_LANGUAGE, problem["entry_point"])
    code = ensure_closing_braces(problem["prompt"], code, PROGRAMMING_LANGUAGE)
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
        split = load_split(prompt_language)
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

    os.makedirs("results/samples", exist_ok=True)
    samples_by_language = {}
    for sample in samples:
        lang = sample["natural_language"]
        samples_by_language.setdefault(lang, []).append(sample)
    for prompt_language in NATURAL_LANGUAGES:
        lang_samples = samples_by_language.get(prompt_language, [])
        output_file = (
            f"results/samples/"
            f"{MODEL}_{PROGRAMMING_LANGUAGE}_{prompt_language}_samples.jsonl"
        )
        write_jsonl(output_file, lang_samples)
        used_problems = problem_counts.get(prompt_language, 0)
        print(
            f"Saved {len(lang_samples)} samples from {used_problems} problems to {output_file}"
        )
    print(f"Total samples generated: {len(samples)}")


if __name__ == "__main__":
    asyncio.run(main())
