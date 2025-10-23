# Auxiliary and Helper Functions
import os
import re
from collections import defaultdict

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

# Languages that use braces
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

# System prompt templates for each natural language
SYSTEM_PROMPT_TEMPLATES = {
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

# Closing instructions per natural language
CLOSING_INSTRUCTIONS = {
    "English": "Finish by closing braces you opened inside the function body,"
    " but do not close class or namespace braces. ",
    "Spanish": "Termina cerrando las llaves que abriste dentro del cuerpo de la función,"
    " pero no cierres las llaves de clases ni espacios de nombres. ",
}

# Regex patterns to identify function/method headers per programming language
HEADER_PATTERNS = {
    "python": r"(def\s+{name}\s*\([^)]*\):\s*\n)",
    "java": r"([^\n]*\b{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "javascript": r"((?:function\s+{name}\s*\(|{name}\s*=\s*\([^)]*\)\s*=>\s*\{))",
    "typescript": r"((?:function\s+{name}\s*\([^)]*\)\s*(?::\s*.*?(?=\s*\{\s*\n?))?\s*\{\s*\n?)|(?:{name}\s*=\s*\([^)]*\)\s*(?::\s*.*?(?=\s*=>\s*\{))?\s*=>\s*\{))",
    "csharp": r"([^\n]*\b{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "go": r"(\bfunc\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "kotlin": r"(\bfun\s+{name}\s*\([^)]*\)\s*(?::\s*.*?(?=\s*\{))?\s*\{\s*\n?)",
    "php": r"(\bfunction\s+{name}\s*\([^)]*\)\s*\{\s*\n?)",
    "ruby": r"(\bdef\s+{name}\b[^\n]*\n)",
    "scala": r"(\bdef\s+{name}\s*\([^)]*\)\s*(?::\s*.*?(?=\s*=\s*\{))?\s*=\s*\{\s*\n?)",
    "swift": r"(\bfunc\s+{name}\s*\([^)]*\)\s*(?:->\s*.*?(?=\s*\{))?\s*\{\s*\n?)",
    "perl": r"(\bsub\s+{name}\b[^\n]*\n)",
}

# Scala stop markers to identify the end of relevant code
SCALA_STOP_MARKERS = (
    "// example",
    "// test",
    "println(",
    "print(",
    "def main(",
    "// usage",
    "// sample",
)

# Ruby stop markers to identify the end of relevant code
RUBY_TOKEN_PATTERN = re.compile(
    r"\b(class|module|def|if|unless|case|begin|while|until|for|do|end)\b"
)
# Ruby inline keywords
RUBY_INLINE_KEYWORDS = {"if", "unless", "while", "until"}
# Ruby block prefix characters
RUBY_BLOCK_PREFIX_CHARS = {";", "=", ",", "(", "{", "["}


# Get the programming language
def get_programming_language():
    return "scala"


# Get the natural languages to evaluate
def get_natural_languages():
    return ("English", "Spanish")


# Get system prompt templates per natural language
def get_system_prompts():
    return {
        language: SYSTEM_PROMPT_TEMPLATES[language]
        for language in get_natural_languages()
    }


# Validate the programming language
def validate_language(programming_language):
    if programming_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported programming language: '{programming_language}'. "
            f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}"
        )


# Generate dataset URLs for each natural language
def get_lang_urls(prog_lang, natural_langs):
    return {
        nat_lang: f"data/{prog_lang}/{nat_lang}.jsonl" for nat_lang in natural_langs
    }


# Validate system prompts for each natural language
def system_prompt_validation(natural_languages, system_prompts):
    for nat_lang in natural_languages:
        if nat_lang not in system_prompts:
            raise ValueError(f"Missing system prompt for natural language '{nat_lang}'")


# Load dataset splits for each programming language
def load_split(lang, lang_urls):
    return load_dataset("json", data_files=lang_urls[lang], split="train")


# Determine if the programming language uses braces
def get_uses_braces(programming_language):
    return programming_language.lower() in BRACE_LANGUAGES


# Prepare closing instructions per language
def get_closing_instructions(natural_languages, uses_braces):
    closing_instructions_per_language = {
        language: CLOSING_INSTRUCTIONS.get(language, "") if uses_braces else ""
        for language in natural_languages
    }
    return closing_instructions_per_language


# Format system prompts with programming language and closing instructions
def get_formatted_system_prompts(
    natural_languages,
    system_prompts,
    programming_language,
    closing_instructions_per_language,
):
    formatted_system_prompts = {
        language: system_prompts[language].format(
            programming_language=programming_language,
            closing_instruction=closing_instructions_per_language[language],
        )
        for language in natural_languages
    }
    return formatted_system_prompts


# Build result dictionary
def build_result(prompt_id, programming_language, completion, prompt_language, model):
    return {
        "task_id": prompt_id,
        "language": programming_language,
        "completion": completion,
        "natural_language": prompt_language,
        "model": model,
    }


# Build error result dictionary
def build_error_result(prompt_id, programming_language, error, prompt_language, model):
    return build_result(
        prompt_id,
        programming_language,
        f"# ERROR: {str(error)}",
        prompt_language,
        model,
    )


# Strip Markdown code fences from the code snippet
def strip_code_fences(code, programming_language):
    patterns = (
        rf"```(?:{programming_language})?\s*\n(.*?)```",
        rf"```(?:{programming_language})?\s*(.*?)```",
    )
    for pattern in patterns:
        match = re.search(pattern, code, flags=re.S | re.I)
        if match:
            content = match.group(1)
            break
    else:
        content = code
    content = re.sub(r"^\s*(?:\r?\n)+", "", content)
    return content.rstrip()


# Clean Scala completion by removing extra content
def clean_scala_completion(code):
    lines = []
    open_depth = 1
    for line in code.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if any(marker in lower for marker in SCALA_STOP_MARKERS):
            break

        lines.append(line)
        open_depth += line.count("{") - line.count("}")
        if open_depth <= 0:
            break

    cleaned = "\n".join(lines)
    split_lines = cleaned.splitlines()
    removed_leading_brace = False
    for idx, raw_line in enumerate(split_lines):
        if raw_line.strip():
            if raw_line.strip() == "{":
                split_lines.pop(idx)
                removed_leading_brace = True
            break

    cleaned = "\n".join(split_lines)
    deficit = open_depth - (1 if removed_leading_brace else 0)
    if deficit > 0:
        cleaned = adjust_brace_balance(cleaned, deficit, allow_leading_newline=False)

    return cleaned


# Remove repeated function headers from the code snippet if present
def drop_repeated_header(raw, programming_language, entry_point):
    code = strip_code_fences(raw, programming_language)

    if programming_language.lower() == "scala":
        code = clean_scala_completion(code)

    pattern = HEADER_PATTERNS.get(programming_language.lower())
    if not pattern:
        return code

    match = re.search(
        pattern.replace("{name}", re.escape(entry_point)),
        code,
        flags=re.I | re.S,
    )
    if not match:
        return code

    body = code[match.end() :]
    body = re.sub(r"^\s*(?:\r?\n)+", "", body)
    return body


# Collect unclosed Ruby indents from code snippet if present
def collect_unclosed_ruby_indents(prompt, code):
    combined_lines = f"{prompt}\n{code}".splitlines()
    stack = []
    for raw_line in combined_lines:
        sanitized_line = raw_line.split("#", 1)[0]
        if not sanitized_line.strip():
            continue
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        for match in RUBY_TOKEN_PATTERN.finditer(sanitized_line):
            token = match.group(1)
            if token == "end":
                if stack:
                    stack.pop()
                continue
            if token in RUBY_INLINE_KEYWORDS:
                prefix = sanitized_line[: match.start()].rstrip()
                last_char = prefix[-1:] if prefix else ""
                if prefix and last_char not in RUBY_BLOCK_PREFIX_CHARS:
                    continue
            stack.append(indent)
    return stack


# Adjust brace balance in the code snippet if needed
def adjust_brace_balance(text, deficit, allow_leading_newline):
    if deficit == 0:
        return text

    trimmed = text.rstrip()

    if deficit > 0:
        if trimmed:
            if not trimmed.endswith("\n"):
                trimmed += "\n"
        elif allow_leading_newline:
            trimmed = "\n"
        return trimmed + "}\n" * deficit

    braces_to_remove = -deficit
    while braces_to_remove > 0 and trimmed.endswith("}"):
        trimmed = trimmed[:-1].rstrip()
        braces_to_remove -= 1

    if trimmed and not trimmed.endswith("\n"):
        trimmed += "\n"
    return trimmed


# Balance braces in the code snippet based on the prompt if needed
def balance_braces(prompt, completion, language):
    if language.lower() not in BRACE_LANGUAGES:
        return completion

    needed_close = (prompt.count("{") + completion.count("{")) - (
        prompt.count("}") + completion.count("}")
    )
    return adjust_brace_balance(completion, needed_close, allow_leading_newline=True)


# Ensure C# function body closure by balancing braces if needed
def ensure_csharp_body_closure(completion):
    open_braces = completion.count("{")
    close_braces = completion.count("}")
    diff = open_braces - close_braces + 1
    return adjust_brace_balance(completion, diff, allow_leading_newline=False)


# Ensure closing braces or end statements in the code snippet if needed
def ensure_closing_braces(prompt, code, prog_lang):
    lang = prog_lang.lower()
    if lang == "scala":
        return code
    if lang == "csharp":
        return ensure_csharp_body_closure(code)
    if lang in BRACE_LANGUAGES:
        return balance_braces(prompt, code, lang)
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


# Extract completion text from the response object (Gemini)
def extract_completion_text(response):
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return getattr(response, "text", "")

    content = getattr(candidates[0], "content", None)
    if not content:
        return getattr(response, "text", "")

    parts = getattr(content, "parts", None) or []
    collected = []
    for part in parts:
        text = getattr(part, "text", None)
        if text:
            collected.append(text)

    return "".join(collected) if collected else getattr(response, "text", "")


# Restore leading indentation in the code snippet if missing (Gemini - Python)
def restore_leading_indent(code, fallback_indent="    "):
    ends_with_newline = code.endswith("\n")

    lines = code.splitlines()
    indent_candidates = [
        line[: len(line) - len(line.lstrip())]
        for line in lines
        if line.strip() and line[: len(line) - len(line.lstrip())]
    ]
    indent = min(indent_candidates, key=len) if indent_candidates else fallback_indent

    for idx, line in enumerate(lines):
        if line.strip():
            if len(line) - len(line.lstrip()) == 0 and indent:
                lines[idx] = indent + line.lstrip()
            break

    rebuilt = "\n".join(lines)
    if ends_with_newline:
        rebuilt += "\n"
    return rebuilt


# Generate and save samples to JSONL files organized by model, PL, and NL
def generate_and_save_samples(
    samples, natural_language, model, programming_language, problem_counts
):
    os.makedirs("results/samples", exist_ok=True)
    samples_by_language = defaultdict(list)
    for sample in samples:
        samples_by_language[sample["natural_language"]].append(sample)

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
