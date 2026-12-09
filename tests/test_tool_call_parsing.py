"""Tool-call parsing against what models actually emit.

The failure this guards against: a multi-line file body written with real
newlines inside the JSON string. It looks correct to a human, json.loads
rejects it, and the agent is told nothing useful — so it retries and eventually
gives up claiming the tool cannot write CSS.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dizel_core import tools


class ParsingTests(unittest.TestCase):
    def test_raw_newlines_inside_a_string_are_accepted(self):
        payload = (
            '<tool name="write_file">{"path": "style.css", "content": "body {\n'
            '    font-family: Arial, sans-serif;\n    background: #111;\n}"}</tool>'
        )
        call = tools.parse_calls(payload)[0]

        self.assertNotIn("error", call)
        self.assertEqual(call["args"]["path"], "style.css")
        self.assertIn("font-family: Arial", call["args"]["content"])
        self.assertIn("\n", call["args"]["content"])

    def test_json_wrapped_in_a_code_fence_is_accepted(self):
        payload = '<tool name="write_file">```json\n{"path": "a.txt", "content": "hi"}\n```</tool>'
        call = tools.parse_calls(payload)[0]

        self.assertNotIn("error", call)
        self.assertEqual(call["args"], {"path": "a.txt", "content": "hi"})

    def test_a_truncated_call_is_reported_not_dropped(self):
        payload = '<tool name="write_file">{"path": "a.css", "content": "body { color: red'
        call = tools.parse_calls(payload)[0]

        self.assertEqual(call["name"], "write_file")
        self.assertIn("cut off", call["error"])

    def test_multiple_calls_keep_their_order(self):
        payload = (
            '<tool name="read_file">{"path": "a"}</tool>'
            '<tool name="write_file">{"path": "b", "content": "x"}</tool>'
        )
        names = [call["name"] for call in tools.parse_calls(payload)]
        self.assertEqual(names, ["read_file", "write_file"])

    def test_non_object_arguments_do_not_crash(self):
        call = tools.parse_calls('<tool name="read_file">[1, 2]</tool>')[0]
        self.assertEqual(call["args"], {})


class ParsedCallExecutesTests(unittest.TestCase):
    """Parse then run, so a parser fix is proven against a real file."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name).resolve()
        self.addCleanup(self._temp.cleanup)
        patch = mock.patch.object(tools, "_project_root", return_value=self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def test_multiline_css_written_from_a_parsed_call(self):
        css = "body {\n  margin: 0;\n  font-family: Arial, sans-serif;\n}\n"
        payload = (
            '<tool name="write_file">{"path": "style.css", "content": "'
            + css
            + '"}</tool>'
        )
        call = tools.parse_calls(payload)[0]
        self.assertNotIn("error", call)

        result = tools.execute(call, approve=lambda change: True)
        self.assertNotIn("could not parse", result)
        written = (self.root / "style.css").read_text(encoding="utf-8")
        self.assertEqual(written, css)
