# Task 4: Intelligent Code Reviewer & Explainer

An automated, AI-powered code gatekeeper implementing the **DecodeLabs Project 4** IPO (Input -> Process -> Output) pipeline.

## Architecture
1. **Phase 1 — Input & Payload Capture (`ingest_code_file`):**
   - Streams raw source files (`.py`, `.js`, `.ts`, `.java`, `.cpp`, `.go`, etc.) into memory while preserving exact whitespace, newlines, and indentation.
   - Handles `FileNotFoundError`, `PermissionError`, and `UnicodeDecodeError` cleanly without crashing.
2. **Phase 2 — Context Orchestration & Validation (`call_gemini`, `validate_structured_output`):**
   - Applies strict `SYSTEM_INSTRUCTION` so the model acts as an analytical QA engineer with zero conversational filler.
   - Enforces the exact presence of `## BUG_REPORT` (bullet points + plain-language explanation) and `## REFACTORED_CODE` (a single valid fenced code block).
3. **Phase 3 — Deterministic Markdown Rendering (`render_report`):**
   - Uses `rich.markdown.Markdown` to render syntax-highlighted code blocks and structured reports directly in the terminal.

## Setup & Usage
```bash
pip install -r requirements.txt

# Offline verification tests (no API key needed)
python test_offline.py

# Offline demo pipeline on the sample buggy file
python code_reviewer.py sample_buggy.py --demo

# Live AI code review (requires GEMINI_API_KEY)
set GEMINI_API_KEY=your_key_here   # or $env:GEMINI_API_KEY="your_key_here" in PowerShell
python code_reviewer.py sample_buggy.py
python code_reviewer.py sample_buggy.py --save review_report.md
```
