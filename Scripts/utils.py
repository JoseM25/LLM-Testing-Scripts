# Auxiliary and Helper Functions
import os
import re
from datasets import load_dataset
from mxeval.data import write_jsonl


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

# Languages with brace-based syntax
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

# System prompt closing instructions for brace-based languages
CLOSING_INSTRUCTIONS = {
    "English": "Finish by closing any remaining braces for the function and enclosing scopes. ",
    "Spanish": "Termina cerrando las llaves restantes de la función y de los ámbitos que la contienen. ",
}

# Regex patterns to identify function/method headers per programming language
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


# Validate programming language
def validate_language(programming_language):
    if programming_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported programming language: '{programming_language}'. "
            f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}"
        )


# Load HumanEval-XL data files
def get_lang_urls(prog_lang, natural_langs):
    return {
        nat_lang: f"data/{prog_lang}/{nat_lang}.jsonl" for nat_lang in natural_langs
    }


# Validate System Prompts
def system_prompt_validation(natural_languages, system_prompts):
    for nat_lang in natural_languages:
        if nat_lang not in system_prompts:
            raise ValueError(f"Missing system prompt for natural language '{nat_lang}'")


# returns a Dataset with features: task_id, prompt, test, entry_point, canonical_solution, ...
def load_split(lang, lang_urls):
    return load_dataset("json", data_files=lang_urls[lang], split="train")


# Strip Markdown-style code fences if present
def strip_code_fences(code, programming_language):
    # Try language-specific fence first, then generic
    pattern = rf"```(?:{programming_language})?\s*(.*?)```"
    match = re.search(pattern, code, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return code.strip()


# Remove example usage and test code from Scala completions
def clean_scala_completion(code):
    lines = code.split("\n")
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()

        # Stop if we see example usage, test code, or comments about examples
        if any(
            keyword in stripped.lower()
            for keyword in [
                "// example",
                "// test",
                "println(",
                "print(",
                "def main(",
                "// usage",
                "// sample",
            ]
        ):
            # Stop processing here - everything after is example code
            break

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# Drop repeated function header from solution if present
def drop_repeated_header(raw, programming_language, entry_point):
    code = strip_code_fences(raw, programming_language)

    # Special handling for Scala to remove example code
    if programming_language.lower() == "scala":
        code = clean_scala_completion(code)

    pat = HEADER_PATTERNS.get(programming_language.lower())
    if pat:
        pat = pat.replace("{name}", re.escape(entry_point))
        m = re.search(pat, code, flags=re.I | re.S)
        if m:
            return code[m.end() :].lstrip()
    return code


# Collect indents of unclosed braces in the source code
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


def collect_unclosed_ruby_indents(prompt, code):
    combined_lines = f"{prompt}\n{code}".splitlines()
    token_pattern = re.compile(
        r"\b(class|module|def|if|unless|case|begin|while|until|for|do|end)\b"
    )
    inline_keywords = {"if", "unless", "while", "until"}
    block_prefix_chars = {";", "=", ",", "(", "{", "["}
    stack = []
    for raw_line in combined_lines:
        sanitized_line = raw_line.split("#", 1)[0]
        if not sanitized_line.strip():
            continue
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        for match in token_pattern.finditer(sanitized_line):
            token = match.group(1)
            if token == "end":
                if stack:
                    stack.pop()
                continue
            if token in inline_keywords:
                prefix = sanitized_line[: match.start()].rstrip()
                last_char = prefix[-1:] if prefix else ""
                if prefix and last_char not in block_prefix_chars:
                    continue
            stack.append(indent)
    return stack


# Balance braces in the completion to match what's needed
def balance_braces(completion, language):
    if language.lower() not in BRACE_LANGUAGES:
        return completion

    # For Scala/Java/etc, the prompt typically ends with "def functionName(...) = {"
    # We need to close THAT brace, but not outer object/class braces

    # Count braces opened in completion body
    completion_open = completion.count("{")
    completion_close = completion.count("}")

    # Balance internal braces first
    internal_balance = completion_open - completion_close

    # Then add ONE more closing brace for the function definition
    # (the function opened in the prompt that we need to close)
    needed_close = internal_balance + 1

    if needed_close > 0:
        completion = completion.rstrip() + "\n" + ("}\n" * needed_close)
    elif needed_close < 0:
        # Too many braces, remove extras
        braces_to_remove = abs(needed_close)
        completion = completion.rstrip()
        while braces_to_remove > 0 and completion.endswith("}"):
            completion = completion[:-1].rstrip()
            braces_to_remove -= 1
        if completion:
            completion += "\n"

    return completion


# Ensure closing braces for brace-based languages
def ensure_closing_braces(prompt, code, prog_lang):
    lang = prog_lang.lower()
    if lang in BRACE_LANGUAGES:
        return balance_braces(code, lang)
    if lang == "ruby":
        unclosed = collect_unclosed_ruby_indents(prompt, code)
        if not unclosed:
            return code
        trimmed = code.rstrip()
        if trimmed:
            trimmed += "\n"
        for indent in reversed(unclosed):
            trimmed += f"{indent}end\n"
        return trimmed
    return code


# Generate and save samples to JSONL files
def generate_and_save_samples(
    samples, natural_language, model, programming_language, problem_counts
):
    os.makedirs("results/samples", exist_ok=True)
    samples_by_language = {}
    for sample in samples:
        lang = sample["natural_language"]
        samples_by_language.setdefault(lang, []).append(sample)
    for prompt_language in natural_language:
        lang_samples = samples_by_language.get(prompt_language, [])
        output_file = (
            f"results/samples/"
            f"{model}_{programming_language}_{prompt_language}_samples.jsonl"
        )
        write_jsonl(output_file, lang_samples)
        used_problems = problem_counts.get(prompt_language, 0)
        print(
            f"Saved {len(lang_samples)} samples from {used_problems} problems to {output_file}"
        )
    print(f"Total samples generated: {len(samples)}")
