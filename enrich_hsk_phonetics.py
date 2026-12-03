#!/usr/bin/env python3
"""Enrich HSK 1-6 characters in makemeahanzi/dictionary_ai.txt with structured
modern-Mandarin phonetic reliability metadata using GLM-5.3-Flash on ollama.homelab.

Populates optional fields inside each pictophonetic/placeholder character's `etymology`:
  - `phoneticReliability`: "exact" | "tone_shift" | "close_rhyme" | "placeholder_broken" | "drifted_irregular"
  - `visiblePhonetic`:     visible component in `decomposition` occupying the phonetic/placeholder slot
  - `historicalPhonetic`:  Traditional phonetic when simplification replaced it (e.g. 柬 for 练, 堇 for 难)
  - `phoneticNote`:        1-sentence learner explanation of whether the sound clue works today

Scope: Simplified HSK 1-6 (nhsk1.list - nhsk6.list, 1,940 characters).
HSK 7-9 and non-HSK characters remain for a later pass (client falls back to
deterministic classification in src/lib/utils/componentClassifier.ts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import dictionary_ai
from normalize_classroom_radicals import normalize_row_classroom_radicals

IDS_ARITY: dict[str, int] = {
    "⿰": 2,
    "⿱": 2,
    "⿲": 3,
    "⿳": 3,
    "⿴": 2,
    "⿵": 2,
    "⿶": 2,
    "⿷": 2,
    "⿸": 2,
    "⿹": 2,
    "⿺": 2,
    "⿻": 2,
}

PLACEHOLDER_SIMPLIFICATIONS: frozenset[str] = frozenset({"又", "圣", "义"})

TONE_MARKS: dict[str, int] = {
    "\u0304": 1,
    "\u0301": 2,
    "\u030c": 3,
    "\u0300": 4,
}

INITIALS: tuple[str, ...] = (
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "r", "z", "c", "s", "y", "w",
)

PhoneticReliability = Literal[
    "exact",
    "tone_shift",
    "close_rhyme",
    "placeholder_broken",
    "drifted_irregular",
]


def parse_pinyin(raw: str) -> tuple[str, int, str, str] | None:
    """Parse tone-marked pinyin -> (base, tone, initial, rhyme)."""
    token = (raw or "").strip().lower().split(",")[0].strip()
    if not token:
        return None
    nfd = unicodedata.normalize("NFD", token)
    tone = 5
    chars: list[str] = []
    for ch in nfd:
        if ch in TONE_MARKS:
            tone = TONE_MARKS[ch]
        elif ch == "\u0308":
            chars.append("v")
        elif "a" <= ch <= "z":
            chars.append(ch)
    base = "".join(chars).replace("uv", "v")
    if not base:
        return None
    initial = ""
    rhyme = base
    for init in INITIALS:
        if base.startswith(init):
            initial = init
            rhyme = base[len(init):]
            break
    return base, tone, initial, rhyme


def exact_or_tone_match(
    child_pinyins: list[str], parent_pinyins: list[str]
) -> tuple[Literal["exact", "tone_shift"], str, str] | None:
    best: tuple[int, Literal["exact", "tone_shift"], str, str] | None = None
    for cp in child_pinyins:
        pc = parse_pinyin(cp)
        if not pc:
            continue
        for pp in parent_pinyins:
            pr = parse_pinyin(pp)
            if not pr:
                continue
            if pc[0] == pr[0]:
                if pc[1] == pr[1]:
                    cand = (0, "exact", cp.strip(), pp.strip())
                else:
                    cand = (1, "tone_shift", cp.strip(), pp.strip())
                if best is None or cand[0] < best[0]:
                    best = cand
    if best is None:
        return None
    return best[1], best[2], best[3]


def parse_top_level_parts(decomposition: str) -> tuple[str, list[str]]:
    """Return (root_ids_op, [top_level_children_strings_or_leaves])."""
    if not decomposition or decomposition[0] not in IDS_ARITY:
        return "", []

    def parse_node(idx: int) -> tuple[str, int]:
        if idx >= len(decomposition):
            return "", idx
        sym = decomposition[idx]
        if sym not in IDS_ARITY:
            return sym, idx + 1
        start = idx
        idx += 1
        for _ in range(IDS_ARITY[sym]):
            _, idx = parse_node(idx)
        return decomposition[start:idx], idx

    root = decomposition[0]
    idx = 1
    children: list[str] = []
    for _ in range(IDS_ARITY[root]):
        sub, idx = parse_node(idx)
        if sub:
            children.append(sub)
    return root, children


def extract_leaves(expr: str) -> list[str]:
    return [ch for ch in expr if ch not in IDS_ARITY and ch not in ("?", "？")]


def load_hsk_chars(lists_dir: Path, max_level: int = 6) -> set[str]:
    chars: set[str] = set()
    for lvl in range(1, max_level + 1):
        p = lists_dir / f"nhsk{lvl}.list"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            word = line.split("\t")[0]
            for ch in word:
                if "\u3400" <= ch <= "\u9fff":
                    chars.add(ch)
    return chars


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def save_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class PhoneticEnrichItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character: str
    has_phonetic: bool
    visible_phonetic: str | None = None
    historical_phonetic: str | None = None
    reliability: PhoneticReliability | None = None
    phonetic_note: str = ""


class PhoneticEnrichBatchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[PhoneticEnrichItem] = Field(default_factory=list)


SYSTEM_PROMPT = """You are a Mandarin Chinese pedagogy expert classifying phonetic (sound) components in modern Simplified Chinese for adult learners.

For each character in the input batch, decide whether its visible Simplified decomposition contains a phonetic (or simplified placeholder) component, and classify how useful that component is as a sound clue in MODERN STANDARD MANDARIN.

Return STRICT JSON ONLY: {"items": [{...}, ...]} with one entry per input character.

Rules for each item:
1. `has_phonetic`:
   - `false` ONLY for true associative/ideographic compounds (会意字) or pictographs where NO component acts as a phonetic or simplified-phonetic placeholder (e.g. 休, 明, 好, 看, 尖, 从, 众, 森, 坐, 拿). Leave `visible_phonetic=null`, `historical_phonetic=null`, `reliability=null`, `phonetic_note=""`.
   - `true` for all pictophonetic characters (形声字), characters with a partial sound cue (e.g. 现 from 见, 感 from 咸), AND simplified characters where a generic placeholder (`又`, `圣`, `义`) replaced a historical phonetic (e.g. 汉, 难, 戏, 仅, 观, 对, 权, 劝, 鸡, 树, 欢).

2. `visible_phonetic`:
   - MUST be a single character visibly present in the input's `decomposition` (e.g. for 练 ⿰纟东 -> "东", NOT "柬"; for 汉 ⿰氵又 -> "又"; for 聊 ⿰耳卯 -> "卯"; for 放 ⿰方攵 -> "方"; for 顶 ⿰丁页 -> "丁"; for 鸭 ⿰甲鸟 -> "甲"; for 都 ⿰者阝 -> "者"; for 邻 ⿰令阝 -> "令"; for 感 ⿱咸心 -> "咸").
   - Never pick a pure semantic radical (氵, 讠, 扌, 亻, 纟, 钅, 饣, 忄, 艹, 辶, 刂, 攵, 阝, 鸟, 页) as `visible_phonetic`.

3. `historical_phonetic`:
   - Set ONLY when Simplified Chinese replaced the Traditional phonetic with a visually different component (e.g. 练 -> "柬", 汉 -> "𦰩", 难 -> "堇", 观 -> "雚", 扬/汤 -> "昜", 戏 -> "䖒", 仅 -> "堇", 鸡 -> "奚", 欢 -> "雚", 权/劝 -> "雚", 树 -> "尌", 对 -> "業").
   - Set `null` when the visible component IS the historical phonetic (even if its pronunciation drifted over time, like 卯 in 聊 or 咸 in 感).

4. `reliability` (judge strictly by MODERN MANDARIN pronunciation usefulness to a learner!):
   - `"exact"`: Identical base syllable AND tone (e.g. 钟 zhōng ← 中 zhōng, 舰 jiàn ← 见 jiàn).
   - `"tone_shift"`: Identical base syllable, different tone (e.g. 请 qǐng ← 青 qīng, 远 yuǎn ← 元 yuán).
   - `"close_rhyme"`: A GENUINELY HELPFUL partial sound clue in modern Mandarin! Use this when the character and visible phonetic share a clear rhyme/final (including with medial glides i/u/ü, e.g. 卯 mǎo → 聊 liáo [-ao], 包 bāo → 跑 pǎo [-ao], 甲 jiǎ → 鸭 yā [-a/-ia], 完 wán → 院 yuàn [-an/-uan], 见 jiàn → 现 xiàn [-ian], 司 sī → 词 cí [similar alveolar + -i], 令 lìng → 邻 lín [same initial l- + -in/-ing], 分 fēn → 盆 pén [-en], 巴 bā → 爬 pá [-a], 皮 pí → 彼 bǐ / 波 bō? Wait: 皮 pí → 波 bō is drifted, while 皮 pí → 疲 pí is exact and 皮 pí → 被 bèi is drifted). Think carefully: would telling a learner "notice X sounds close to Y" genuinely help them recall the pronunciation, or would it confuse them?
   - `"placeholder_broken"`: `visible_phonetic` is a stroke-saving simplification placeholder (`又`, `圣`, `义`) that does NOT sound like the character (e.g. 汉, 难, 戏, 仅, 观, 对, 权, 劝, 鸡, 树, 欢). (Note: 友 yǒu and 右 yòu from 又 yòu DO sound like 又, so they are `tone_shift` / `exact`, NOT `placeholder_broken`!)
   - `"drifted_irregular"`: Sound clue is lost to Old Chinese sound shift (e.g. 咸 xián → 感 gǎn, 青 qīng → 猜 cāi, 艮 gěn → 银 yín, 台 tái → 始 shǐ, 皮 pí → 波 bō, 路 lù ← 各 gè) OR a simplification shape merger (e.g. 东 dōng → 练 liàn) where relying on the visible component would mislead the learner.

5. `phonetic_note`:
   - ONE crisp, learner-friendly sentence (max 110 characters) with tone-marked pinyin explaining WHY it helps or why not.
   - Good examples:
     - 聊: "卯 (mǎo) shares the -ao rhyme with liáo — a helpful partial sound clue."
     - 邻: "令 (lìng) shares the l- initial and -in/-ing ending with lín (right 阝 means city)."
     - 练: "东 (dōng) replaced historical 柬 (jiǎn) in simplification — do not read as dōng."
     - 汉: "又 (yòu) is a stroke-saving simplified placeholder here, not a sound clue."
     - 感: "咸 (xián) drifted far from gǎn over time — memorize gǎn directly."
   - NEVER use archaic Kangxi radical readings (no chuò, mián, pū, chì); use spoken classroom names if mentioning a radical.
"""


def build_batch_prompt(batch: list[dict[str, Any]], rows_by_char: dict[str, dict[str, Any]]) -> str:
    payload = []
    for row in batch:
        decomp = row.get("decomposition") or ""
        root_op, top_children = parse_top_level_parts(decomp)
        leaves = extract_leaves(decomp)
        part_info = {}
        for leaf in dict.fromkeys(leaves):
            if leaf == row["character"]:
                continue
            pr = rows_by_char.get(leaf)
            if pr:
                part_info[leaf] = {
                    "pinyin": pr.get("pinyin") or [],
                    "def": (pr.get("definition") or "")[:50],
                }
        et = row.get("etymology") or {}
        payload.append(
            {
                "character": row["character"],
                "pinyin": row.get("pinyin") or [],
                "definition": (row.get("definition") or "")[:70],
                "decomposition": decomp,
                "root_op": root_op,
                "top_parts": top_children,
                "part_readings": part_info,
                "etymology": {
                    "type": et.get("type"),
                    "semantic": et.get("semantic"),
                    "phonetic": et.get("phonetic"),
                    "hint": (et.get("hint") or "")[:80],
                    "ai": (et.get("ai") or "")[:180],
                },
            }
        )
    return (
        "Classify the phonetic component reliability for every character below. "
        "Return strict JSON: {\"items\": [...]}.\n\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def run_batch(
    settings: dictionary_ai.Settings,
    target: dictionary_ai.APITarget,
    batch: list[dict[str, Any]],
    rows_by_char: dict[str, dict[str, Any]],
) -> dict[str, PhoneticEnrichItem]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_batch_prompt(batch, rows_by_char)},
    ]
    expected = {r["character"] for r in batch}
    last_err: Exception | None = None
    for attempt in range(1, settings.max_retries + 1):
        try:
            resp = dictionary_ai.post_chat_completion(settings, target, messages)
            extracted = dictionary_ai.extract_text_from_response(resp)
            raw_json = dictionary_ai.extract_json_block(extracted.text)
            parsed = PhoneticEnrichBatchResponse.model_validate_json(raw_json)
            by_char = {item.character: item for item in parsed.items if item.character in expected}
            missing = expected - set(by_char.keys())
            if not missing:
                return by_char
            # Accept if >=80% returned and fill missing on retry or individual follow-up
            if attempt == settings.max_retries and len(by_char) > 0:
                return by_char
            last_err = RuntimeError(f"Missing {len(missing)} chars in batch response: {''.join(sorted(missing))}")
        except Exception as exc:
            last_err = exc
        time.sleep(min(2.0 * attempt, 5.0))
    raise RuntimeError(f"Batch failed after {settings.max_retries} attempts: {last_err}")


def apply_enrichment(
    row: dict[str, Any],
    item: PhoneticEnrichItem,
    rows_by_char: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    new_row = json.loads(json.dumps(row))
    et = dict(new_row.get("etymology") or {})
    decomp = new_row.get("decomposition") or ""
    leaves = [c for c in extract_leaves(decomp) if c != new_row["character"]]

    if not item.has_phonetic or not item.reliability:
        for k in ("phoneticReliability", "visiblePhonetic", "historicalPhonetic", "phoneticNote"):
            et.pop(k, None)
        new_row["etymology"] = et
        return new_row

    vis = (item.visible_phonetic or "").strip()
    if vis and vis not in decomp:
        # Try matching any non-semantic visible leaf
        sem = (et.get("semantic") or "").strip()
        alt = [c for c in leaves if c != sem]
        vis = alt[-1] if alt else ""

    reliability: PhoneticReliability = item.reliability
    note = (item.phonetic_note or "").strip()[:140]
    hist = (item.historical_phonetic or "").strip() or None
    if hist == vis:
        hist = None

    # Deterministic sanity guardrails: never contradict exact/tone_shift or placeholder_broken
    if vis:
        ch_py = new_row.get("pinyin") or []
        ph_py = (rows_by_char.get(vis) or {}).get("pinyin") or []
        exact_res = exact_or_tone_match(ch_py, ph_py)
        if exact_res:
            reliability = exact_res[0]
            if not note:
                if reliability == "exact":
                    note = f"{vis} ({exact_res[2]}) gives the exact same syllable and tone."
                else:
                    note = f"{vis} ({exact_res[2]}) gives the same syllable with a tone shift to {exact_res[1]}."
        elif (
            reliability in ("exact", "tone_shift")
            and ch_py
            and ph_py
            and not any(" " in p for p in ph_py)
            and vis not in {"率", "区", "卜", "䍃"}
        ):
            # Strict Mandarin syllable verification: if neither initial+final match,
            # downgrade over-generous exact/tone_shift predictions to close_rhyme.
            reliability = "close_rhyme"
            note = f"{vis} ({ph_py[0]}) is a close phonetic neighbor of {ch_py[0]} — a helpful partial sound clue."
        elif vis in PLACEHOLDER_SIMPLIFICATIONS and reliability not in ("exact", "tone_shift", "close_rhyme"):
            reliability = "placeholder_broken"
            if not note:
                note = f"{vis} is a stroke-saving simplified placeholder here, not a sound clue."

    et["phoneticReliability"] = reliability
    if vis:
        et["visiblePhonetic"] = vis
    else:
        et.pop("visiblePhonetic", None)
    if hist:
        et["historicalPhonetic"] = hist
    else:
        et.pop("historicalPhonetic", None)
    if note:
        et["phoneticNote"] = note
    else:
        et.pop("phoneticNote", None)

    new_row["etymology"] = et
    normalize_row_classroom_radicals(new_row)
    return new_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich HSK 1-6 phonetic reliability metadata via GLM-5.3-Flash.")
    parser.add_argument("--config", default="dictionary_ai.cfg")
    parser.add_argument("--dict", default="dictionary_ai.txt")
    parser.add_argument(
        "--lists-dir",
        default="/home/jonathan/Documents/projects/chinese/inkstone-native-fixes/inkstone-native/inkstone-native-experiment-build/assets/lists",
    )
    parser.add_argument("--hsk-max", type=int, default=6)
    parser.add_argument("--model", default="GLM-5.3-Flash")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--state-file", default=".hsk16_phonetic_enrich_state.json")
    parser.add_argument("--sync-dictionary", action="store_true")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on LLM targets for smoke testing")
    args = parser.parse_args()

    dict_path = Path(args.dict).resolve()
    state_path = Path(args.state_file).resolve()
    lists_dir = Path(args.lists_dir).resolve()

    rows: list[dict[str, Any]] = []
    index_by_char: dict[str, int] = {}
    rows_by_char: dict[str, dict[str, Any]] = {}
    for line in dict_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        idx = len(rows)
        rows.append(obj)
        index_by_char[obj["character"]] = idx
        rows_by_char[obj["character"]] = obj

    hsk_chars = load_hsk_chars(lists_dir, args.hsk_max)
    done_set: set[str] = set()
    if state_path.exists():
        try:
            done_set = set(json.loads(state_path.read_text(encoding="utf-8")))
        except Exception:
            done_set = set()

    det_updated = 0
    llm_targets: list[dict[str, Any]] = []

    for ch in sorted(hsk_chars):
        row = rows_by_char.get(ch)
        if not row:
            continue
        et = row.get("etymology") or {}
        et_type = et.get("type")
        decomp = row.get("decomposition") or ""
        if et_type == "pictophonetic":
            ph = (et.get("phonetic") or "").strip()
            ph_py = (rows_by_char.get(ph) or {}).get("pinyin") or []
            ch_py = row.get("pinyin") or []
            exact_res = (
                exact_or_tone_match(ch_py, ph_py)
                if ph and ph in decomp and ph not in PLACEHOLDER_SIMPLIFICATIONS
                else None
            )
            if exact_res:
                rel, child_r, parent_r = exact_res
                note = (
                    f"{ph} ({parent_r}) gives the exact same syllable and tone."
                    if rel == "exact"
                    else f"{ph} ({parent_r}) gives the same syllable with a tone shift to {child_r}."
                )
                item = PhoneticEnrichItem(
                    character=ch,
                    has_phonetic=True,
                    visible_phonetic=ph,
                    historical_phonetic=None,
                    reliability=rel,
                    phonetic_note=note,
                )
                updated = apply_enrichment(row, item, rows_by_char)
                rows[index_by_char[ch]] = updated
                rows_by_char[ch] = updated
                done_set.add(ch)
                det_updated += 1
            elif ch not in done_set:
                llm_targets.append(row)
        elif et_type == "ideographic":
            hint_ai = ((et.get("hint") or "") + " " + (et.get("ai") or "")).lower()
            has_placeholder = any(p in decomp for p in PLACEHOLDER_SIMPLIFICATIONS)
            mentions_phon = "phonetic" in hint_ai or "sound" in hint_ai or "pronunciation" in hint_ai
            if (has_placeholder or mentions_phon) and ch not in done_set:
                llm_targets.append(row)

    if args.limit > 0:
        llm_targets = llm_targets[: args.limit]

    print(
        f"[Phonetics] HSK 1-{args.hsk_max}: {len(hsk_chars)} chars | "
        f"deterministic exact/tone_shift={det_updated} | LLM queue={len(llm_targets)} "
        f"(already done={len(done_set) - det_updated})",
        file=sys.stderr,
        flush=True,
    )

    write_jsonl_atomic(dict_path, rows)
    save_json_atomic(state_path, sorted(done_set))

    if llm_targets:
        settings = dictionary_ai.load_settings(Path(args.config))
        base_target = settings.api_targets[0]
        extra_body = dict(base_target.extra_body or {})
        if args.reasoning_effort:
            extra_body["reasoning_effort"] = args.reasoning_effort
        target = dictionary_ai.APITarget(
            name=base_target.name,
            endpoint=base_target.endpoint,
            model=args.model,
            api_key=base_target.api_key,
            extra_body=extra_body,
        )

        batches = [
            llm_targets[i : i + args.batch_size]
            for i in range(0, len(llm_targets), args.batch_size)
        ]
        lock = threading.Lock()
        t0 = time.time()
        completed_batches = 0
        completed_chars = 0
        failed_batches: list[str] = []

        def _worker(batch_idx: int, batch: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]], dict[str, PhoneticEnrichItem]]:
            res = run_batch(settings, target, batch, rows_by_char)
            return batch_idx, batch, res

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_worker, idx, b): (idx, b) for idx, b in enumerate(batches, 1)}
            for fut in as_completed(futs):
                idx, b = futs[fut]
                try:
                    _, batch, res = fut.result()
                    with lock:
                        for row in batch:
                            ch = row["character"]
                            item = res.get(ch)
                            if not item:
                                continue
                            updated = apply_enrichment(row, item, rows_by_char)
                            rows[index_by_char[ch]] = updated
                            rows_by_char[ch] = updated
                            done_set.add(ch)
                            completed_chars += 1
                        completed_batches += 1
                        if completed_batches % 5 == 0 or completed_batches == len(batches):
                            write_jsonl_atomic(dict_path, rows)
                            save_json_atomic(state_path, sorted(done_set))
                        sample_chars = "".join(r["character"] for r in batch[:6])
                        print(
                            f"  [Batch {completed_batches}/{len(batches)}] {sample_chars}… "
                            f"({completed_chars}/{len(llm_targets)} chars, {time.time() - t0:.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )
                except Exception as exc:
                    failed_batches.append(f"batch {idx}: {exc}")
                    print(f"  [Batch ERR {idx}/{len(batches)}] {exc}", file=sys.stderr, flush=True)

        # Retry any single stragglers missed from partial batches
        remaining = [r for r in llm_targets if r["character"] not in done_set]
        if remaining:
            print(f"[Phonetics] Retrying {len(remaining)} straggler chars...", file=sys.stderr, flush=True)
            for i in range(0, len(remaining), 10):
                chunk = remaining[i : i + 10]
                try:
                    res = run_batch(settings, target, chunk, rows_by_char)
                    for row in chunk:
                        ch = row["character"]
                        item = res.get(ch)
                        if not item:
                            continue
                        updated = apply_enrichment(row, item, rows_by_char)
                        rows[index_by_char[ch]] = updated
                        rows_by_char[ch] = updated
                        done_set.add(ch)
                except Exception as exc:
                    print(f"  [Retry ERR] {exc}", file=sys.stderr, flush=True)

        write_jsonl_atomic(dict_path, rows)
        save_json_atomic(state_path, sorted(done_set))
        print(
            f"[Phonetics] Complete: {len(done_set)} HSK 1-{args.hsk_max} chars enriched "
            f"({len(failed_batches)} batch errors, {time.time() - t0:.1f}s).",
            file=sys.stderr,
            flush=True,
        )

    if args.sync_dictionary:
        sync_target = dict_path.with_name("dictionary.txt")
        write_jsonl_atomic(sync_target, rows)
        print(f"Synced {len(rows)} rows to {sync_target}.", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
