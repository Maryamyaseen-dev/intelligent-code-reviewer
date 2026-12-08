"""
=============================================================================
Project 4: Intelligent Code Reviewer & Explainer (IPO Architecture Pipeline)
=============================================================================

Architecture (from DecodeLabs Project 4 Industrial Training Kit):
  Phase 1 - Input & Payload Capture : Safely stream raw code (.py, .js, .java, etc.)
            into memory while preserving whitespace/indentation and triaging
            FileNotFoundError, PermissionError, and UnicodeDecodeError.
  Phase 2 - Context Orchestration   : Lock LLM behavior via strict SYSTEM_INSTRUCTION
            (Analytical Gatekeeper) and validate exact presence of
            ## BUG_REPORT and ## REFACTORED_CODE before accepting output.
  Phase 3 - Deterministic Markdown  : Render verified Markdown with syntax-highlighted
            code blocks in the terminal using rich.markdown.Markdown.

Usage:
  python code_reviewer.py sample_buggy.py
  python code_reviewer.py sample_buggy.py --save review_report.md
  python code_reviewer.py sample_buggy.py --demo
=============================================================================
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Constants & Strict System Instructions (Phase 2: The LLM Taming Matrix)
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_RETRIES = 3
BASE_BACKOFF = 1.5

LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".c": "c",
    ".go": "go",
    ".rs": "rust",
    ".json": "json",
}

SYSTEM_INSTRUCTION = """
You are a cold, analytical Senior Code Quality Assurance Engineer.
You only output valid code blocks and direct bullet points.
Do not write friendly greetings, sign-offs, or conversational filler.

Your response MUST strictly contain these exact two Markdown headers in order:
## BUG_REPORT
## REFACTORED_CODE

Rules for ## BUG_REPORT:
- First bullet: A 1-2 sentence plain-language summary of what the code is intended to do.
- Remaining bullets: Direct, concise bullet points detailing syntax anomalies, logical vulnerabilities, edge-case failures, and performance bugs.

Rules for ## REFACTORED_CODE:
- Must contain ONLY a single, valid Markdown-fenced code block containing the corrected, compilable, and optimized code.
- Use the exact language tag matching the source file (e.g., ```python, ```javascript, ```java).
""".strip()


class IngestionError(Exception):
    """Raised when Phase 1 file ingestion fails validation or OS checks."""


class StructuredOutputError(Exception):
    """Raised when Phase 2 model output fails strict header/code-block validation."""


# ---------------------------------------------------------------------------
# Phase 1: Input & Payload Capture + Ingestion Triage
# ---------------------------------------------------------------------------
def detect_language(file_path: Path) -> str:
    """Return the Markdown fence language tag for a given file extension."""
    return LANGUAGE_MAP.get(file_path.suffix.lower(), "text")


def ingest_code_file(file_path: str | Path) -> Tuple[str, str]:
    """
    Safely read a raw source file into memory as a string while preserving
    exact whitespace, indentation, and newlines.

    Triages FileNotFoundError, PermissionError, and UnicodeDecodeError.
    Returns (raw_code, language_tag).
    """
    path = Path(file_path)

    if path.exists() and path.is_dir():
        raise IngestionError(f"Expected a file, but got a directory: '{path}'")

    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            raw_code = f.read()
    except FileNotFoundError as exc:
        raise IngestionError(
            f"FileNotFoundError: '{path}' does not point to a valid file."
        ) from exc
    except PermissionError as exc:
        raise IngestionError(
            f"PermissionError: Access denied reading '{path}'. Check file permissions."
        ) from exc
    except UnicodeDecodeError as exc:
        raw_code = _fallback_decode(path, exc)

    if not raw_code.strip():
        raise IngestionError(f"ValidationError: '{path}' is empty.")

    return raw_code, detect_language(path)


def _fallback_decode(path: Path, original_exc: UnicodeDecodeError) -> str:
    """Reject binary assets safely; fallback to cp1252 only for valid text files."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"Unable to read '{path}': {exc}") from exc

    if b"\x00" in raw_bytes:
        raise IngestionError(
            f"UnicodeDecodeError: '{path}' appears to be a binary asset, not source code."
        )

    try:
        return raw_bytes.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise IngestionError(
            f"UnicodeDecodeError: '{path}' contains unsupported byte encoding."
        ) from (exc or original_exc)


# ---------------------------------------------------------------------------
# Phase 2: Context Orchestration & Structured Output Validation
# ---------------------------------------------------------------------------
def build_user_prompt(raw_code: str, filename: str, language: str) -> str:
    """Wrap the untrusted raw code payload with file metadata for the LLM."""
    return (
        f"Analyze the following `{language}` source file (`{filename}`).\n"
        "Preserve exact semantics while fixing all bugs, edge cases, and inefficiencies.\n"
        "Return ONLY `## BUG_REPORT` and `## REFACTORED_CODE`.\n\n"
        f"```{language}\n{raw_code}\n```"
    )


def validate_structured_output(response_text: str) -> str:
    """
    Enforce the Gatekeeper contract:
    Both `## BUG_REPORT` and `## REFACTORED_CODE` must be present in order,
    `## BUG_REPORT` must have bullet points, and `## REFACTORED_CODE` must
    contain a single valid Markdown-fenced code block.
    """
    if not response_text or not response_text.strip():
        raise StructuredOutputError("Model returned an empty response.")

    bug_match = re.search(r"(?m)^##\s+BUG_REPORT\s*$", response_text)
    ref_match = re.search(r"(?m)^##\s+REFACTORED_CODE\s*$", response_text)

    if not bug_match or not ref_match:
        missing = []
        if not bug_match:
            missing.append("## BUG_REPORT")
        if not ref_match:
            missing.append("## REFACTORED_CODE")
        raise StructuredOutputError(
            f"Malformed report rejected. Missing required header(s): {', '.join(missing)}"
        )

    if bug_match.start() > ref_match.start():
        raise StructuredOutputError(
            "Malformed report rejected. ## BUG_REPORT must appear before ## REFACTORED_CODE."
        )

    bug_section = response_text[bug_match.end():ref_match.start()].strip()
    if not re.search(r"(?m)^\s*[-*]\s+\S+", bug_section):
        raise StructuredOutputError(
            "Malformed report rejected. ## BUG_REPORT must contain bullet points."
        )

    ref_section = response_text[ref_match.end():].strip()
    fenced_blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n[\s\S]*?\n```", ref_section)
    if len(fenced_blocks) != 1:
        raise StructuredOutputError(
            "Malformed report rejected. ## REFACTORED_CODE must contain exactly one Markdown-fenced code block."
        )

    return response_text.strip()


def _is_transient_error(exc: Exception) -> bool:
    """Detect temporary rate-limit or server-overload errors worth retrying."""
    msg = str(exc).lower()
    return any(code in msg for code in ("429", "503", "rate limit", "overloaded", "unavailable"))


def call_gemini(user_prompt: str, model: str = DEFAULT_GEMINI_MODEL) -> str:
    """Send the code payload to Google GenAI with strict system instructions."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Set it in your environment or run with --demo for offline preview."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.1,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
            return response.text or ""
        except Exception as exc:
            last_exc = exc
            if _is_transient_error(exc) and attempt < MAX_RETRIES:
                time.sleep(BASE_BACKOFF * (2 ** (attempt - 1)))
                continue
            if "API_KEY_INVALID" in str(exc) or "API key not valid" in str(exc):
                raise RuntimeError(
                    "Invalid GEMINI_API_KEY / GOOGLE_API_KEY. "
                    "Update it with a valid Google AI Studio key or run with --demo."
                ) from exc
            raise RuntimeError(f"Gemini API error: {exc}") from exc

    raise RuntimeError(f"Gemini request failed after {MAX_RETRIES} attempts: {last_exc}")


def generate_demo_report(raw_code: str, language: str) -> str:
    """
    Deterministic offline demo report so the full IPO pipeline and Rich rendering
    can be verified without an API key or network call.
    """
    if language == "python":
        return (
            "## BUG_REPORT\n"
            "- **Purpose:** Computes summary statistics and processes user records from input data.\n"
            "- **ZeroDivisionError Risk:** Divides by `len(numbers)` without guarding against an empty list.\n"
            "- **Mutable Default Argument:** Using `records=[]` as a default parameter shares state across calls.\n"
            "- **Bare Except / Silent Failure:** Swallows unexpected exceptions without logging or context.\n"
            "- **None Dereference:** Calls `.strip()` before verifying the input string is not `None`.\n\n"
            "## REFACTORED_CODE\n"
            "```python\n"
            "from typing import List, Optional\n\n\n"
            "def calculate_average(numbers: List[float]) -> Optional[float]:\n"
            "    \"\"\"Return the arithmetic mean of numbers, or None if the list is empty.\"\"\"\n"
            "    if not numbers:\n"
            "        return None\n"
            "    return sum(numbers) / len(numbers)\n\n\n"
            "def normalize_name(name: Optional[str]) -> Optional[str]:\n"
            "    \"\"\"Safely trim whitespace when name is provided.\"\"\"\n"
            "    if name is None:\n"
            "        return None\n"
            "    return name.strip()\n\n\n"
            "def append_record(item: str, records: Optional[List[str]] = None) -> List[str]:\n"
            "    \"\"\"Append a normalized record without sharing a mutable default list.\"\"\"\n"
            "    target = list(records) if records is not None else []\n"
            "    cleaned = normalize_name(item)\n"
            "    if cleaned:\n"
            "        target.append(cleaned)\n"
            "    return target\n"
            "```"
        )

    return (
        "## BUG_REPORT\n"
        "- **Purpose:** Offline demo analysis of the supplied source file.\n"
        f"- **Input Preserved:** Successfully ingested {len(raw_code.splitlines())} lines of `{language}` code.\n"
        "- **Demo Note:** Run without `--demo` and with `GEMINI_API_KEY` set for live AI inspection.\n\n"
        "## REFACTORED_CODE\n"
        f"```{language}\n{raw_code.rstrip()}\n```"
    )


# ---------------------------------------------------------------------------
# Phase 3: Deterministic Markdown Rendering
# ---------------------------------------------------------------------------
def render_report(markdown_text: str, title: str = "Intelligent Code Review") -> None:
    """Render validated Markdown with syntax highlighting in the terminal via Rich."""
    try:
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.panel import Panel
    except ImportError:
        print(f"=== {title} ===\n{markdown_text}")
        print(
            "\n[Tip] Install `rich` (`pip install rich`) for IDE-style syntax highlighting.",
            file=sys.stderr,
        )
        return

    console = Console()
    console.print(Panel.fit(f"[bold cyan]{title}[/bold cyan]", border_style="cyan"))
    console.print(Markdown(markdown_text, code_theme="monokai"))


def run_pipeline(
    file_path: str | Path,
    model: str = DEFAULT_GEMINI_MODEL,
    demo: bool = False,
    save_path: Optional[str | Path] = None,
) -> str:
    """Execute the full Phase 1 -> Phase 2 -> Validation -> Phase 3 IPO pipeline."""
    raw_code, language = ingest_code_file(file_path)

    if demo:
        raw_response = generate_demo_report(raw_code, language)
    else:
        prompt = build_user_prompt(raw_code, Path(file_path).name, language)
        raw_response = call_gemini(prompt, model=model)

    verified_report = validate_structured_output(raw_response)

    if save_path:
        Path(save_path).write_text(verified_report + "\n", encoding="utf-8")

    render_report(verified_report, title=f"Code Review: {Path(file_path).name} ({language})")
    return verified_report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DecodeLabs Project 4: Intelligent Code Reviewer & Explainer"
    )
    parser.add_argument("file", help="Path to the source code file (.py, .js, .java, etc.)")
    parser.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Google GenAI model name (default: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--save",
        metavar="OUTPUT_MD",
        help="Optional path to save the verified Markdown report",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline demo mode without calling the Gemini API",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        run_pipeline(
            file_path=args.file,
            model=args.model,
            demo=args.demo,
            save_path=args.save,
        )
        return 0
    except (IngestionError, StructuredOutputError, RuntimeError) as exc:
        print(f"[Gatekeeper Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
