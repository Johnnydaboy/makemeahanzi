import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import dictionary_ai


def make_input_payload(character: str, definition: str) -> dict:
    return {
        "character": character,
        "definition": definition,
        "pinyin": [character],
        "decomposition": character,
        "etymology": None,
        "radical": character,
        "matches": [[]],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows)
        + "\n",
        encoding="utf-8",
    )


class DictionaryAIValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.root = Path(self.tempdir.name)
        self.input_path = self.root / "dictionary.txt"
        self.output_path = self.root / "dictionary_ai.txt"
        self.input_rows = [
            make_input_payload("啊", "ah"),
            make_input_payload("阿", "prefix"),
            make_input_payload("吧", "bar"),
        ]
        write_jsonl(self.input_path, self.input_rows)
        self.input_data = dictionary_ai.load_input_data(self.input_path)
        self.input_by_character = {
            row.entry.character: row.entry for row in self.input_data.rows
        }

    def make_output_row(self, character: str, ai_text: str) -> dict:
        entry = self.input_by_character[character]
        etymology = dictionary_ai.OutputIdeographicEtymology.model_validate(
            {"type": "ideographic", "hint": f"hint {character}", "ai": ai_text}
        )
        return json.loads(dictionary_ai.serialize_output_record(entry, etymology))

    def build_settings(self) -> dictionary_ai.Settings:
        return dictionary_ai.Settings(
            api_targets=(
                dictionary_ai.APITarget(
                    endpoint="http://example.invalid/v1/chat/completions",
                    model="test-model",
                    api_key=None,
                    extra_body={},
                    name="api",
                ),
            ),
            input_file=self.input_path,
            output_file=self.output_path,
            timeout_seconds=1,
            temperature=0.0,
            max_tokens=1,
            max_retries=1,
            resume=True,
            sleep_seconds=0.0,
            log_every=1,
            response_format_type=None,
            thinking_budget_tokens=None,
        )

    def test_validate_output_file_recognizes_append_safe_prefix(self) -> None:
        write_jsonl(
            self.output_path,
            [
                self.make_output_row("啊", "reuse 啊"),
                self.make_output_row("阿", "reuse 阿"),
            ],
        )

        audit = dictionary_ai.validate_output_file(self.output_path, self.input_data)

        self.assertTrue(audit.is_append_safe_prefix)
        self.assertFalse(audit.is_exact_match)
        self.assertEqual(audit.total_rows, 2)
        self.assertEqual(audit.missing_sequence_indices, (2,))
        self.assertEqual(len(audit.duplicate_rows), 0)
        self.assertEqual(len(audit.extra_rows), 0)

    def test_validate_output_file_detects_duplicate_and_missing_rows(self) -> None:
        write_jsonl(
            self.output_path,
            [
                self.make_output_row("啊", "reuse 啊"),
                self.make_output_row("啊", "duplicate 啊"),
                self.make_output_row("吧", "reuse 吧"),
            ],
        )

        audit = dictionary_ai.validate_output_file(self.output_path, self.input_data)

        self.assertFalse(audit.is_exact_match)
        self.assertFalse(audit.is_append_safe_prefix)
        self.assertEqual(audit.missing_sequence_indices, (1,))
        self.assertEqual(
            [(issue.line_number, issue.character) for issue in audit.duplicate_rows],
            [(2, "啊")],
        )
        self.assertEqual(audit.reusable_count, 2)

    def test_run_generation_repairs_duplicate_output_and_reuses_existing_rows(self) -> None:
        write_jsonl(
            self.output_path,
            [
                self.make_output_row("啊", "reuse 啊"),
                self.make_output_row("啊", "duplicate 啊"),
                self.make_output_row("吧", "reuse 吧"),
            ],
        )
        settings = self.build_settings()

        def fake_generate_output_row(
            _settings: dictionary_ai.Settings,
            _target: dictionary_ai.APITarget,
            task: dictionary_ai.GenerationTask,
        ) -> str:
            etymology = dictionary_ai.OutputIdeographicEtymology.model_validate(
                {
                    "type": "ideographic",
                    "hint": f"hint {task.entry.character}",
                    "ai": f"generated {task.entry.character}",
                }
            )
            return dictionary_ai.serialize_output_record(task.entry, etymology)

        with mock.patch.object(
            dictionary_ai,
            "generate_output_row",
            side_effect=fake_generate_output_row,
        ) as generate_mock:
            dictionary_ai.run_generation(
                settings=settings,
                start_line=1,
                limit=None,
                overwrite_output=False,
            )

        output_rows = [
            json.loads(line)
            for line in self.output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([row["character"] for row in output_rows], ["啊", "阿", "吧"])
        self.assertEqual(output_rows[0]["etymology"]["ai"], "reuse 啊")
        self.assertEqual(output_rows[1]["etymology"]["ai"], "generated 阿")
        self.assertEqual(output_rows[2]["etymology"]["ai"], "reuse 吧")
        self.assertEqual(generate_mock.call_count, 1)

        audit = dictionary_ai.validate_output_file(self.output_path, self.input_data)
        self.assertTrue(audit.is_exact_match)

    def test_system_and_user_prompts_instruct_pinyin_for_radicals(self) -> None:
        self.assertIn("讠 (yán zì páng)", dictionary_ai.SYSTEM_PROMPT)
        self.assertIn("辶 (zǒu zhī dǐ)", dictionary_ai.SYSTEM_PROMPT)
        self.assertIn("English-only parentheticals like 讠 (speech)", dictionary_ai.SYSTEM_PROMPT)

        entry = dictionary_ai.InputDictionaryEntry.model_validate(
            {
                "character": "计",
                "definition": "to calculate",
                "pinyin": ["jì"],
                "decomposition": "⿰讠十",
                "etymology": {
                    "type": "pictophonetic",
                    "phonetic": "十",
                    "semantic": "讠",
                    "hint": "speech",
                },
                "radical": "讠",
                "matches": [[0], [0], [1], [1]],
            }
        )
        prompt = dictionary_ai.build_user_prompt(
            entry,
            pinyin_by_character={"讠": ["yán"], "十": ["shí"]},
        )
        self.assertIn("讠: yán", prompt)
        self.assertIn("十: shí", prompt)


if __name__ == "__main__":
    unittest.main()
