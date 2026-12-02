import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import repair_hsk_etymology as rh


class RepairHskEtymologyTests(unittest.TestCase):
    def test_detects_stroke_mismatch_qmark_and_malformed_etymology(self) -> None:
        rows_by_char = {
            "练": {
                "character": "练",
                "definition": "to practice",
                "pinyin": ["liàn"],
                "decomposition": "⿰纟柬",
                "etymology": {
                    "type": "pictophonetic",
                    "phonetic": "柬",
                    "semantic": "纟",
                    "hint": "thread",
                    "ai": "练 combines 纟 with 柬.",
                },
                "radical": "纟",
                "matches": [[0], [0], [0], [1], [1], [1], [1], [1]],
            },
            "黑": {
                "character": "黑",
                "definition": "black",
                "pinyin": ["hēi"],
                "decomposition": "⿱？灬",
                "etymology": {
                    "type": "ideographic",
                    "hint": "soot",
                    "ai": "黑 shows soot.",
                },
                "radical": "黑",
                "matches": [None] * 8 + [[1]] * 4,
            },
            "盐": {
                "character": "盐",
                "definition": "salt",
                "pinyin": ["yán"],
                "decomposition": "⿱圤皿",
                "etymology": {
                    "type": "pictophonetic",
                    "phonetic": "㕣 (yǎn)",
                    "semantic": "皿 (mǐn, vessel)",
                    "hint": None,
                    "ai": "盐 means salt.",
                },
                "radical": "皿",
                "matches": [[0]] * 5 + [[1]] * 5,
            },
        }
        stroke_counts = {"练": 8, "纟": 3, "柬": 9, "东": 5, "黑": 12, "灬": 4, "盐": 10}

        lian_issues = rh.detect_deterministic_issues(
            rows_by_char["练"], stroke_counts, rows_by_char, ["練"]
        )
        self.assertTrue(any(i.startswith("stroke_mismatch:柬") for i in lian_issues))

        hei_issues = rh.detect_deterministic_issues(
            rows_by_char["黑"], stroke_counts, rows_by_char, ["黑"]
        )
        self.assertIn("missing_component_qmark", hei_issues)

        yan_issues = rh.detect_deterministic_issues(
            rows_by_char["盐"], stroke_counts, rows_by_char, ["鹽"]
        )
        self.assertIn("malformed_phonetic", yan_issues)
        self.assertIn("malformed_semantic", yan_issues)

    def test_reconcile_matches_preserves_paths_and_upgrades_single_qmark(self) -> None:
        stroke_counts = {"纟": 3, "东": 5, "又": 2, "工": 3, "灬": 4}
        # 练: ⿰纟柬 -> ⿰纟东 keeps all 8 stroke paths intact
        m_lian = rh.reconcile_matches(
            "⿰纟柬",
            "⿰纟东",
            [[0], [0], [0], [1], [1], [1], [1], [1]],
            8,
            stroke_counts,
        )
        self.assertEqual(m_lian, [[0], [0], [0], [1], [1], [1], [1], [1]])

        # 经: ⿰纟⿱？工 -> ⿰纟⿱又工 upgrades the two None strokes to [1, 0]!
        m_jing = rh.reconcile_matches(
            "⿰纟⿱？工",
            "⿰纟⿱又工",
            [[0], [0], [0], None, None, [1, 1], [1, 1], [1, 1]],
            8,
            stroke_counts,
        )
        self.assertEqual(m_jing, [[0], [0], [0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]])

        # 黑: ⿱？灬 -> ⿱⿱⿴口丷土灬 keeps [1] (灬) mapped cleanly and leaves top strokes None
        m_hei = rh.reconcile_matches(
            "⿱？灬",
            "⿱⿱⿴口丷土灬",
            [None] * 8 + [[1]] * 4,
            12,
            stroke_counts,
        )
        self.assertEqual(m_hei, [None] * 8 + [[1]] * 4)

    def test_validate_repaired_semantics_blocks_nonvisual_phonetic_and_tofu_extb(self) -> None:
        rows_by_char = {"纟": {"decomposition": "？"}, "东": {"decomposition": "⿻七小"}}
        bad_phon = rh.RepairResponse.model_validate(
            {
                "decomposition": "⿰纟东",
                "etymology": {
                    "type": "pictophonetic",
                    "phonetic": "柬",
                    "semantic": "纟",
                    "hint": "thread",
                    "ai": "练 combines 纟 (sī) and 东 (dōng).",
                },
            }
        )
        with self.assertRaises(ValueError):
            rh.validate_repaired_semantics("练", "⿰纟柬", bad_phon, rows_by_char)

        good = rh.RepairResponse.model_validate(
            {
                "decomposition": "⿰纟东",
                "etymology": {
                    "type": "pictophonetic",
                    "phonetic": "东",
                    "semantic": "纟",
                    "hint": "thread",
                    "ai": "Visually, 练 combines silk 纟 (sī) with 东 (dōng), simplified from traditional 練 (糹 + 柬 jiǎn).",
                },
            }
        )
        rh.validate_repaired_semantics("练", "⿰纟柬", good, rows_by_char)

        bad_tofu = rh.RepairResponse.model_validate(
            {
                "decomposition": "⿰氵𦰩",
                "etymology": {
                    "type": "ideographic",
                    "hint": "river",
                    "ai": "汉 combines 氵 (shuǐ) with 又 (yòu).",
                },
            }
        )
        with self.assertRaises(ValueError):
            rh.validate_repaired_semantics("汉", "⿰氵又", bad_tofu, rows_by_char)

    def test_degoog_client_caches_and_filters_junk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.json"
            client = rh.DegoogClient(
                rh.SearchSettings(
                    degoog_endpoint="http://docker.homelab:4444/api/search",
                    min_interval_seconds=0.2,
                    timeout_seconds=5,
                    max_results=3,
                    cache_file=cache_file,
                )
            )
            fake_payload = json.dumps(
                {
                    "results": [
                        {"title": "DuckDuckGo - Protection. Privacy", "snippet": "Privacy", "url": "https://ddg"},
                        {"title": "练_百度百科", "snippet": "练（liàn）由練简化而来，柬简化为东。", "url": "https://baike"},
                    ]
                }
            ).encode("utf-8")

            fake_resp = mock.MagicMock()
            fake_resp.__enter__.return_value.read.return_value = fake_payload
            with mock.patch.object(rh, "urlopen", return_value=fake_resp) as m_open:
                r1 = client.search("练 汉字 字源")
                r2 = client.search("练 汉字 字源")
                self.assertEqual(m_open.call_count, 1)
                self.assertEqual(len(r1), 1)
                self.assertEqual(r1, r2)
                self.assertEqual(client.live_requests, 1)
                self.assertEqual(client.cache_hits, 1)


if __name__ == "__main__":
    unittest.main()
