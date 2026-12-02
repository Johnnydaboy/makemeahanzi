import unittest

from normalize_classroom_radicals import (
    normalize_radical_prose,
    normalize_row_classroom_radicals,
)


class NormalizeClassroomRadicalsTests(unittest.TestCase):
    def test_replaces_archaic_kangxi_readings_with_classroom_names(self) -> None:
        self.assertEqual(
            normalize_radical_prose("过 pairs 辶 (chuò), the walking radical, with 寸 (cùn)."),
            "过 pairs 辶 (zǒu zhī dǐ), the walking radical, with 寸 (cùn).",
        )
        self.assertEqual(
            normalize_radical_prose("病 combines 疒 (nè, sickness) with 丙 (bǐng)."),
            "病 combines 疒 (bìng zì páng, sickness) with 丙 (bǐng).",
        )
        self.assertEqual(
            normalize_radical_prose("家 shows 宀 (mián, roof) over 豕 (shǐ)."),
            "家 shows 宀 (bǎo gài tóu, roof) over 豕 (shǐ).",
        )
        self.assertEqual(
            normalize_radical_prose("练 is drawn as 纟 (sī, silk) + 东 (dōng)."),
            "练 is drawn as 纟 (jiǎo sī páng, silk) + 东 (dōng).",
        )
        self.assertEqual(
            normalize_radical_prose("热 has 灬 (huǒ, fire) below and 扌 (shǒu) on the left."),
            "热 has 灬 (sì diǎn dǐ, fire) below and 扌 (tí shǒu páng) on the left.",
        )

    def test_does_not_corrupt_unrelated_words_or_compounds(self) -> None:
        # 彳亍 (chìchù) is a real word compound, not 彳 (chì)
        sample = "In 彳亍 (chìchù), 彳 and 亍 picture small steps."
        self.assertEqual(normalize_radical_prose(sample), sample)
        # Standalone silk 糸 (mì) must not be touched by 冖 (mì)
        silk = "索 depicts 糸 (mì, silk) beneath 十 and 冖."
        self.assertEqual(normalize_radical_prose(silk), silk)
        # Idempotent
        once = normalize_radical_prose("过 uses 辶 (chuò, walk).")
        self.assertEqual(normalize_radical_prose(once), once)

    def test_updates_bound_radical_pinyin_and_kwukyel_definition(self) -> None:
        row, changed = normalize_row_classroom_radicals(
            {
                "character": "辶",
                "definition": "to walk; walking",
                "pinyin": ["chuò"],
                "etymology": {"type": "pictographic", "hint": "walk", "ai": "辶 (chuò), the 'walk' radical."},
            }
        )
        self.assertTrue(changed)
        self.assertEqual(row["pinyin"], ["zǒu zhī dǐ"])
        self.assertEqual(row["etymology"]["ai"], "辶 (zǒu zhī dǐ), the 'walk' radical.")

        kw_row, kw_changed = normalize_row_classroom_radicals(
            {"character": "丷", "definition": "kwukyel", "pinyin": ["ha"]}
        )
        self.assertTrue(kw_changed)
        self.assertEqual(kw_row["pinyin"], ["dào bā tóu"])
        self.assertEqual(kw_row["definition"], "two-dot crown (variant of 八)")


if __name__ == "__main__":
    unittest.main()
