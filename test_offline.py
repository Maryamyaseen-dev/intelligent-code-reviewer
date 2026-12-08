"""Offline verification test suite for Project 4: Intelligent Code Reviewer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from code_reviewer import (
    IngestionError,
    StructuredOutputError,
    ingest_code_file,
    run_pipeline,
    validate_structured_output,
)


class TestIngestionTriage(unittest.TestCase):
    def test_preserves_indentation_and_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "test_indent.py"
            expected = "def hello():\r\n    return 'world'\r\n"
            sample.write_bytes(expected.encode("utf-8"))

            content, lang = ingest_code_file(sample)
            self.assertEqual(content, expected)
            self.assertEqual(lang, "python")

    def test_missing_file_raises_ingestion_error(self):
        with self.assertRaises(IngestionError) as ctx:
            ingest_code_file("nonexistent_file_xyz_123.py")
        self.assertIn("FileNotFoundError", str(ctx.exception))

    def test_permission_error_is_triaged(self):
        with patch("builtins.open", side_effect=PermissionError("Access denied")):
            with self.assertRaises(IngestionError) as ctx:
                ingest_code_file("protected.py")
        self.assertIn("PermissionError", str(ctx.exception))

    def test_binary_file_triggers_unicode_decode_triage(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary_file = Path(tmp) / "bad.py"
            binary_file.write_bytes(b"\x80\x81\x00\xffbinary_payload")

            with self.assertRaises(IngestionError) as ctx:
                ingest_code_file(binary_file)
            self.assertIn("UnicodeDecodeError", str(ctx.exception))


class TestStructuredOutputGate(unittest.TestCase):
    def test_accepts_valid_report(self):
        valid = (
            "## BUG_REPORT\n"
            "- **Purpose:** Adds two numbers.\n"
            "- **Bug:** Missing type validation.\n\n"
            "## REFACTORED_CODE\n"
            "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        )
        self.assertEqual(validate_structured_output(valid), valid)

    def test_rejects_missing_header(self):
        bad = "## BUG_REPORT\n- One bug\n```python\npass\n```"
        with self.assertRaises(StructuredOutputError) as ctx:
            validate_structured_output(bad)
        self.assertIn("## REFACTORED_CODE", str(ctx.exception))

    def test_rejects_missing_bullets(self):
        bad = (
            "## BUG_REPORT\n"
            "Everything looks fine.\n\n"
            "## REFACTORED_CODE\n"
            "```python\npass\n```"
        )
        with self.assertRaises(StructuredOutputError):
            validate_structured_output(bad)

    def test_rejects_missing_code_block(self):
        bad = (
            "## BUG_REPORT\n"
            "- Some bug.\n\n"
            "## REFACTORED_CODE\n"
            "No fenced code block here."
        )
        with self.assertRaises(StructuredOutputError):
            validate_structured_output(bad)


class TestEndToEndDemoPipeline(unittest.TestCase):
    def test_demo_pipeline_runs_and_saves_output(self):
        sample_path = Path(__file__).resolve().parent / "sample_buggy.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "report.md"
            report = run_pipeline(sample_path, demo=True, save_path=out_md)
            self.assertIn("## BUG_REPORT", report)
            self.assertIn("## REFACTORED_CODE", report)
            self.assertTrue(out_md.exists())
            self.assertIn("## BUG_REPORT", out_md.read_text(encoding="utf-8"))

    def test_live_pipeline_with_mocked_gemini_client(self):
        sample_path = Path(__file__).resolve().parent / "sample_buggy.py"
        fake_markdown = (
            "## BUG_REPORT\n"
            "- **Purpose:** Sample math and string helpers.\n"
            "- **Bug:** Unchecked division by zero.\n\n"
            "## REFACTORED_CODE\n"
            "```python\ndef ok() -> int:\n    return 1\n```"
        )

        class FakeModels:
            def generate_content(self, model, contents, config):
                return type("Resp", (), {"text": fake_markdown})()

        class FakeClient:
            def __init__(self, api_key):
                self.models = FakeModels()

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test_key_123"}):
            with patch("google.genai.Client", FakeClient):
                report = run_pipeline(sample_path, demo=False)
                self.assertIn("## BUG_REPORT", report)
                self.assertIn("## REFACTORED_CODE", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
