#!/usr/bin/env python3
"""Deterministically normalize bound radicals & strokes to spoken Mandarin classroom names.

Upstream Make Me a Hanzi stores archaic Kangxi/Unihan readings on bound radical
glyphs (e.g. 辶 -> chuò, 宀 -> mián, 冖 -> mì, 疒 -> nè, 攵 -> pū, 彳 -> chì,
丨 -> gǔn, 亅 -> jué) and bare base-character readings on bound variants
(e.g. 氵 -> shuǐ instead of sān diǎn shuǐ, 亻 -> rén instead of dān rén páng).

This module aligns both `pinyin` on bound-radical rows and inline parenthetical
radical readings in `etymology.ai` / `etymology.hint` with the spoken Mandarin
classroom names used by Inkstone Native (`scripts/radical_names.tsv` and
`assets/lists/100cr.list`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

# Bound (non-standalone) radicals and strokes -> (Chinese classroom name, tone-marked pinyin, legacy readings to replace)
CLASSROOM_RADICAL_NAMES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # Archaic Kangxi-only radical readings -> spoken classroom names
    "辶": ("走之底", "zǒu zhī dǐ", ("chuò", "chuo")),
    "宀": ("宝盖头", "bǎo gài tóu", ("mián", "mian", "gài", "gai")),
    "冖": ("秃宝盖", "tū bǎo gài", ("mì", "mi")),
    "廴": ("建之旁", "jiàn zhī páng", ("yǐn", "yin")),
    "疒": ("病字旁", "bìng zì páng", ("nè", "ne")),
    "攵": ("反文旁", "fǎn wén páng", ("pū", "pu")),
    "彳": ("双人旁", "shuāng rén páng", ("chì", "chi")),
    "亠": ("文字头", "wén zì tóu", ("tóu", "tou")),
    "夂": ("冬字头", "dōng zì tóu", ("zhǐ", "zhi")),
    "夊": ("夊字底", "suī zì dǐ", ("suī", "sui")),
    "卩": ("单耳旁", "dān ěr páng", ("jié", "jie")),
    "勹": ("包字头", "bāo zì tóu", ("bāo", "bao")),
    "匚": ("区字框", "qū zì kuàng", ("fāng", "fang")),
    "凵": ("凶字框", "xiōng zì kuàng", ("qiǎn", "kǎn", "kan")),
    "囗": ("国字框", "guó zì kuàng", ("wéi", "wei")),
    "冂": ("同字框", "tóng zì kuàng", ("jiōng", "jiong")),
    "癶": ("登字头", "dēng zì tóu", ("bō", "bo")),
    "覀": ("西字头", "xī zì tóu", ("yà", "xī")),
    "厶": ("私字儿", "sī zì er", ("sī", "si")),
    "彐": ("横山", "héng shān", ("jì", "ji")),
    "⺕": ("横山", "héng shān", ("jì", "ji")),
    "彡": ("三撇", "sān piě", ("shān", "shan")),
    "廾": ("弄字底", "nòng zì dǐ", ("gǒng", "gong")),
    "虍": ("虎字头", "hǔ zì tóu", ("hū", "hu")),
    "丬": ("将字旁", "jiāng zì páng", ("qiáng", "qiang")),
    # Strokes & kwukyel fragments -> spoken classroom names
    "丨": ("竖", "shù", ("gǔn", "gun")),
    "亅": ("竖钩", "shù gōu", ("jué", "jue")),
    "乚": ("竖弯钩", "shù wān gōu", ("gōu", "yǐn", "ya")),
    "乛": ("横钩", "héng gōu", ("ya", "héngzhé", "hengzhe")),
    "丷": ("倒八头", "dào bā tóu", ("ha", "bā")),
    "㇆": ("横折钩", "héng zhé gōu", ()),
    # Bound radical variants -> spoken classroom names
    "氵": ("三点水", "sān diǎn shuǐ", ("shuǐ", "shui")),
    "氺": ("泰字底", "tài zì dǐ", ("shuǐ", "shui")),
    "冫": ("两点水", "liǎng diǎn shuǐ", ("bīng", "bing")),
    "⺀": ("两点底", "liǎng diǎn dǐ", ("bīng", "bing")),
    "灬": ("四点底", "sì diǎn dǐ", ("huǒ", "huo")),
    "亻": ("单人旁", "dān rén páng", ("rén", "ren")),
    "扌": ("提手旁", "tí shǒu páng", ("shǒu", "shou")),
    "忄": ("竖心旁", "shù xīn páng", ("xīn", "xin")),
    "⺗": ("恭字底", "gōng zì dǐ", ("xīn", "xin")),
    "讠": ("言字旁", "yán zì páng", ("yán", "yan")),
    "纟": ("绞丝旁", "jiǎo sī páng", ("sī", "mì", "si")),
    "钅": ("金字旁", "jīn zì páng", ("jīn", "jin")),
    "刂": ("立刀旁", "lì dāo páng", ("dāo", "dao")),
    "⺈": ("斜刀头", "xié dāo tóu", ("dāo", "dao")),
    "犭": ("反犬旁", "fǎn quǎn páng", ("quǎn", "quan")),
    "饣": ("食字旁", "shí zì páng", ("shí", "shi")),
    "衤": ("衣字旁", "yī zì páng", ("yī", "yi")),
    "礻": ("示字旁", "shì zì páng", ("shì", "shi")),
    "艹": ("草字头", "cǎo zì tóu", ("cǎo", "cao")),
    "⺮": ("竹字头", "zhú zì tóu", ("zhú", "zhu")),
    "⺼": ("肉月旁", "ròu yuè páng", ("ròu", "rou")),
    "罒": ("四字头", "sì zì tóu", ("wǎng", "wang")),
    "⺳": ("罕字头", "hǎn zì tóu", ("wǎng", "wang")),
    "爫": ("爪字头", "zhǎo zì tóu", ("zhǎo", "zhao")),
    "⺌": ("光字头", "guāng zì tóu", ("xiǎo", "xiao")),
    "⺍": ("学字头", "xué zì tóu", ("xiǎo", "xiao")),
    "⺊": ("占字头", "zhān zì tóu", ("bǔ", "bu")),
    "龶": ("青字头", "qīng zì tóu", ("shēng", "sheng")),
    "耂": ("老字头", "lǎo zì tóu", ("lǎo", "lao")),
}

KWUKYEL_DEFINITION_FIXES: dict[str, str] = {
    "丷": "two-dot crown (variant of 八)",
    "乛": "horizontal-hook top",
}


def _compile_patterns() -> list[tuple[str, str, re.Pattern[str], re.Pattern[str]]]:
    compiled: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = []
    for rad, (_, spoken_pinyin, old_readings) in CLASSROOM_RADICAL_NAMES.items():
        if not old_readings:
            continue
        paren_rx = re.compile(rf"({re.escape(rad)}\s*\()([^)]+)(\))")
        # Match whole pinyin token (not part of another word like 'single' or 'side')
        alts = "|".join(re.escape(tok) for tok in sorted(old_readings, key=len, reverse=True))
        token_rx = re.compile(rf"(?<![A-Za-zÀ-ž])(?:{alts})(?![A-Za-zÀ-ž])")
        compiled.append((rad, spoken_pinyin, paren_rx, token_rx))
    return compiled


_COMPILED_PATTERNS = _compile_patterns()


def normalize_radical_prose(text: str) -> str:
    """Replace archaic/base parenthetical readings immediately following bound radicals."""
    if not text:
        return text
    out = text
    for rad, spoken_pinyin, paren_rx, token_rx in _COMPILED_PATTERNS:
        if rad not in out:
            continue

        def _repl(match: re.Match[str]) -> str:
            prefix, inner, suffix = match.group(1), match.group(2), match.group(3)
            if spoken_pinyin in inner:
                return match.group(0)
            new_inner = token_rx.sub(spoken_pinyin, inner)
            return f"{prefix}{new_inner}{suffix}"

        out = paren_rx.sub(_repl, out)
    return out


def normalize_row_classroom_radicals(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return (normalized_row, changed) applying spoken Mandarin classroom radical names."""
    changed = False
    new_row = dict(row)
    ch = new_row.get("character", "")

    if ch in CLASSROOM_RADICAL_NAMES:
        _, spoken_pinyin, _ = CLASSROOM_RADICAL_NAMES[ch]
        if new_row.get("pinyin") != [spoken_pinyin]:
            new_row["pinyin"] = [spoken_pinyin]
            changed = True
    if ch in KWUKYEL_DEFINITION_FIXES:
        cur_def = (new_row.get("definition") or "").strip().lower()
        if cur_def in ("", "kwukyel"):
            new_row["definition"] = KWUKYEL_DEFINITION_FIXES[ch]
            changed = True

    etym = new_row.get("etymology")
    if isinstance(etym, dict):
        new_etym = dict(etym)
        for field in ("ai", "hint"):
            val = new_etym.get(field)
            if isinstance(val, str) and val:
                updated = normalize_radical_prose(val)
                if updated != val:
                    new_etym[field] = updated
                    changed = True
        if changed:
            new_row["etymology"] = new_etym

    return new_row, changed


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize bound radical readings in dictionary_ai.txt / dictionary.txt to spoken Mandarin classroom names."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=["dictionary_ai.txt", "dictionary.txt"],
        help="JSONL dictionary files to update in place (default: dictionary_ai.txt dictionary.txt).",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    for rel in args.files:
        path = Path(rel) if Path(rel).is_absolute() else base / rel
        if not path.exists():
            print(f"Skipping missing file: {path}")
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        updated_rows: list[dict[str, Any]] = []
        changed_count = 0
        for row in rows:
            new_row, changed = normalize_row_classroom_radicals(row)
            updated_rows.append(new_row)
            if changed:
                changed_count += 1
        write_jsonl_atomic(path, updated_rows)
        print(f"Updated {path.name}: {changed_count}/{len(rows)} rows normalized to classroom radical names.")


if __name__ == "__main__":
    main()
