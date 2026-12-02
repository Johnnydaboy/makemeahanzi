#!/usr/bin/env python3
"""Audit and repair HSK 1-6 characters in makemeahanzi/dictionary_ai.txt using
GLM-5.3-Flash on ollama.homelab plus rate-limited Degoog web search.

Fixes two core learner pain points:
  1. Historical / Traditional-vs-Simplified discrepancies where Make Me a Hanzi
     or earlier AI etymologies assume historical knowledge or reference undrawn
     Traditional components (e.g. 练 showing ⿰纟柬 instead of visual ⿰纟东
     simplified from 練, or 扬/汤/畅/肠 showing 9-stroke 昜 instead of 3-stroke
     simplified right component).
  2. Missing `?` / `？` components in Make Me a Hanzi decompositions (e.g. 黑
     as ⿱？灬, 经 as ⿰纟⿱？工, 紧 as ⿱⿰？又糸, 有/右/左/友 as ⿸？X).

Workflow (two-pass, resumable, rate-limited):
  - Pass 1 (Audit): Deterministic structural checks + batched GLM-5.3-Flash
    review across all HSK 1-6 characters to find every historical discrepancy,
    unexplained simplification, malformed field, or missing `?` component.
  - Pass 2 (Search & Repair): ONLY for flagged characters, performs a
    rate-limited, disk-cached Degoog search when historical verification is
    needed, then uses GLM-5.3-Flash with strict IDS/matches/etymology
    validation to rewrite `decomposition`, `matches`, and `etymology`.
"""

from __future__ import annotations

import argparse
import collections
import configparser
import json
import re
import sqlite3
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Union
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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

# Truly atomic / indivisible characters where Make Me a Hanzi intentionally uses "？".
ATOMIC_SINGLE_PICTOGRAPHS: frozenset[str] = frozenset(
    {
        "一", "二", "三", "人", "八", "入", "几", "力", "匕", "十", "卜", "厂",
        "又", "口", "土", "士", "大", "女", "子", "寸", "小", "山", "川", "工",
        "己", "已", "巾", "干", "广", "弓", "心", "戈", "户", "手", "支", "文",
        "斗", "斤", "方", "日", "月", "木", "欠", "止", "水", "火", "爪", "父",
        "牛", "犬", "王", "瓜", "瓦", "甘", "生", "用", "田", "白", "皮", "皿",
        "目", "矛", "矢", "石", "示", "禾", "立", "竹", "米", "羊", "羽", "耳",
        "肉", "自", "至", "舌", "舟", "虫", "血", "行", "衣", "西", "见", "角",
        "言", "豆", "贝", "走", "足", "身", "车", "辛", "辰", "酉", "里", "金",
        "长", "门", "雨", "非", "面", "革", "音", "页", "风", "飞", "食", "首",
        "马", "骨", "高", "鬼", "鱼", "鸟", "鹿", "麦", "麻", "黄", "齐", "齿",
        "龙", "龟", "乙", "七", "九", "了", "也", "乃", "久", "之", "乎", "乏",
        "习", "乡", "书", "买", "亏", "井", "亚", "亡", "亦", "产", "亥", "交",
        "氏", "牙", "母", "而", "予", "事", "五", "互", "为", "主", "举", "久",
    }
)

# Radical & positional visual equivalence sets for verifying visual presence.
VISUAL_EQUIV: dict[str, frozenset[str]] = {
    "氵": frozenset({"氵", "水", "氺"}),
    "水": frozenset({"氵", "水", "氺"}),
    "氺": frozenset({"氵", "水", "氺"}),
    "扌": frozenset({"扌", "手", "龵"}),
    "手": frozenset({"扌", "手", "龵"}),
    "讠": frozenset({"讠", "言", "訁"}),
    "言": frozenset({"讠", "言", "訁"}),
    "纟": frozenset({"纟", "糸", "糹"}),
    "糸": frozenset({"纟", "糸", "糹"}),
    "钅": frozenset({"钅", "金", "釒"}),
    "金": frozenset({"钅", "金", "釒"}),
    "饣": frozenset({"饣", "食", "飠"}),
    "食": frozenset({"饣", "食", "飠"}),
    "忄": frozenset({"忄", "心", "⺗"}),
    "心": frozenset({"忄", "心", "⺗"}),
    "亻": frozenset({"亻", "人", "𠂉"}),
    "人": frozenset({"亻", "人", "𠂉"}),
    "刂": frozenset({"刂", "刀", "⺈"}),
    "刀": frozenset({"刂", "刀", "⺈"}),
    "灬": frozenset({"灬", "火"}),
    "火": frozenset({"灬", "火"}),
    "艹": frozenset({"艹", "艸"}),
    "辶": frozenset({"辶", "辵"}),
    "阝": frozenset({"阝", "阜", "邑"}),
    "犭": frozenset({"犭", "犬"}),
    "犬": frozenset({"犭", "犬"}),
    "王": frozenset({"王", "玉"}),
    "玉": frozenset({"王", "玉"}),
    "月": frozenset({"月", "肉", "⺼"}),
    "肉": frozenset({"月", "肉", "⺼"}),
    "⺼": frozenset({"月", "肉", "⺼"}),
    "竹": frozenset({"竹", "⺮"}),
    "⺮": frozenset({"竹", "⺮"}),
    "衣": frozenset({"衣", "衤"}),
    "衤": frozenset({"衣", "衤"}),
    "示": frozenset({"示", "礻"}),
    "礻": frozenset({"示", "礻"}),
    "牛": frozenset({"牛", "牜"}),
    "牜": frozenset({"牛", "牜"}),
    "足": frozenset({"足", "⻊"}),
    "⻊": frozenset({"足", "⻊"}),
    "目": frozenset({"目", "罒"}),
    "罒": frozenset({"目", "罒", "网", "⺳"}),
    "网": frozenset({"罒", "网", "⺳"}),
    "爪": frozenset({"爪", "爫"}),
    "爫": frozenset({"爪", "爫"}),
    "小": frozenset({"小", "⺌", "⺍"}),
    "⺌": frozenset({"小", "⺌", "⺍"}),
    "⺍": frozenset({"小", "⺌", "⺍"}),
    "八": frozenset({"八", "丷"}),
    "丷": frozenset({"八", "丷"}),
    "老": frozenset({"老", "耂"}),
    "耂": frozenset({"老", "耂"}),
    "卜": frozenset({"卜", "⺊"}),
    "⺊": frozenset({"卜", "⺊"}),
    "冫": frozenset({"冫", "⺀"}),
    "又": frozenset({"又", "𠂇"}),
    "𠂇": frozenset({"又", "𠂇"}),
}

KNOWN_VARIANT_STROKES: dict[str, set[int]] = {
    "辶": {3, 4}, "艹": {3, 4}, "阝": {2, 3}, "忄": {3}, "扌": {3}, "氵": {3},
    "犭": {3}, "纟": {3}, "讠": {2}, "钅": {5}, "饣": {3}, "亻": {2}, "刂": {2},
    "灬": {4}, "⺮": {6}, "衤": {5}, "礻": {4}, "⺼": {4}, "月": {4}, "⻊": {7},
    "足": {7}, "牜": {4}, "王": {4}, "玉": {4, 5}, "罒": {5}, "⺳": {4, 5},
    "⺈": {2}, "⺍": {3}, "⺌": {3}, "⺗": {4}, "爫": {4}, "⺊": {2}, "⺀": {2},
    "丷": {2}, "乛": {1}, "乚": {1}, "𠂇": {2}, "𠂉": {2}, "𠂊": {2}, "𠃓": {3},
    "龶": {4}, "耂": {4}, "龷": {4},
}

# Only Ext-B glyphs that Inkstone explicitly supports in kComponentOverrides.ts.
ALLOWED_EXTB_GLYPHS: frozenset[str] = frozenset({"𠂇", "𠂉", "𠂊", "𠃓"})

HANZI_CHAR_RE = re.compile(r"[\u2e80-\u2eff\u2f00-\u2fdf\u31c0-\u31ef\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]")

JUNK_SNIPPET_PATTERNS = (
    "duckduckgo - protection. privacy",
    "how to force docker",
    "cookies",
    "sign in to continue",
)


def is_single_hanzi(value: str | None) -> bool:
    if value is None:
        return True
    s = value.strip()
    return len(s) == 1 and bool(HANZI_CHAR_RE.fullmatch(s))


def parse_ids_tree(decomp: str) -> tuple[Any | None, int]:
    """Parses an IDS string; returns (tree, chars_consumed)."""
    if not decomp:
        return None, 0

    def _parse(pos: int) -> tuple[Any | None, int]:
        if pos >= len(decomp):
            return None, pos
        ch = decomp[pos]
        if ch in IDS_ARITY:
            arity = IDS_ARITY[ch]
            children: list[Any] = []
            cur = pos + 1
            for _ in range(arity):
                node, cur = _parse(cur)
                if node is None:
                    return None, cur
                children.append(node)
            return (ch, children), cur
        return ch, pos + 1

    return _parse(0)


def is_valid_ids(decomp: str) -> bool:
    if not decomp or not decomp.strip():
        return False
    tree, consumed = parse_ids_tree(decomp)
    return tree is not None and consumed == len(decomp)


def iter_ids_leaves(tree: Any, path: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], str]]:
    if isinstance(tree, str):
        return [(path, tree)]
    if isinstance(tree, tuple):
        out: list[tuple[tuple[int, ...], str]] = []
        for idx, child in enumerate(tree[1]):
            out.extend(iter_ids_leaves(child, path + (idx,)))
        return out
    return []


def extract_ids_leaf_chars(decomp: str) -> list[str]:
    tree, consumed = parse_ids_tree(decomp)
    if tree is None or consumed != len(decomp):
        return [c for c in decomp if c not in IDS_ARITY]
    return [leaf for _, leaf in iter_ids_leaves(tree)]


def component_visually_in_decomp(
    comp: str | None,
    decomp: str,
    rows_by_char: dict[str, dict[str, Any]],
    max_depth: int = 2,
) -> bool:
    if not comp:
        return True
    comp = comp.strip()
    if len(comp) != 1:
        return False
    candidates = VISUAL_EQUIV.get(comp, frozenset({comp})) | {comp}
    leaves = extract_ids_leaf_chars(decomp)
    if any(leaf in candidates for leaf in leaves):
        return True
    if max_depth <= 0:
        return False
    for leaf in leaves:
        sub = rows_by_char.get(leaf, {}).get("decomposition", "")
        if sub and sub not in ("？", "?") and component_visually_in_decomp(comp, sub, rows_by_char, max_depth - 1):
            return True
    return False


def reconcile_matches(
    old_decomp: str,
    new_decomp: str,
    old_matches: list[Any],
    stroke_count: int,
    stroke_counts: dict[str, int],
) -> list[Any]:
    """Reconciles `matches` safely when `decomposition` is updated.

    Guarantees `len(result) == stroke_count` and every non-None entry is a valid
    leaf path inside `new_decomp`.
    """
    n_strokes = stroke_count if stroke_count > 0 else len(old_matches)
    if n_strokes <= 0:
        return []

    old_tree, old_n = parse_ids_tree(old_decomp)
    new_tree, new_n = parse_ids_tree(new_decomp)
    if new_tree is None or new_n != len(new_decomp):
        return list(old_matches[:n_strokes]) + [None] * max(0, n_strokes - len(old_matches))

    new_leaves = dict(iter_ids_leaves(new_tree))
    old_leaves = dict(iter_ids_leaves(old_tree)) if (old_tree is not None and old_n == len(old_decomp)) else {}

    # Normalize length of old_matches
    base_matches: list[Any] = list(old_matches[:n_strokes])
    if len(base_matches) < n_strokes:
        base_matches.extend([None] * (n_strokes - len(base_matches)))

    if old_decomp == new_decomp:
        return base_matches

    # Same tree path topology (e.g. 练: ⿰纟柬 -> ⿰纟东, 扬: ⿰扌昜 -> ⿰扌𠃓):
    # every leaf path is preserved 1-to-1!
    if set(old_leaves.keys()) == set(new_leaves.keys()):
        result: list[Any] = []
        qmark_paths = [p for p, v in old_leaves.items() if v in ("？", "?")]
        only_one_qmark = len(qmark_paths) == 1
        qpath = qmark_paths[0] if only_one_qmark else None
        replaced_leaf = new_leaves[qpath] if qpath is not None else None
        none_count = sum(1 for m in base_matches if m is None)
        expected_q_strokes: set[int] = set()
        if replaced_leaf and replaced_leaf not in ("？", "?"):
            if replaced_leaf in stroke_counts:
                expected_q_strokes.add(stroke_counts[replaced_leaf])
            expected_q_strokes |= KNOWN_VARIANT_STROKES.get(replaced_leaf, set())
        can_assign_none = bool(
            only_one_qmark
            and qpath is not None
            and replaced_leaf not in (None, "？", "?")
            and none_count > 0
            and (not expected_q_strokes or any(abs(none_count - e) <= 1 for e in expected_q_strokes))
        )
        for m in base_matches:
            if isinstance(m, list) and tuple(m) in new_leaves and new_leaves[tuple(m)] not in ("？", "?"):
                result.append(m)
            elif m is None and can_assign_none and qpath is not None:
                result.append(list(qpath))
            else:
                result.append(None)
        return result

    # Different tree shape (e.g. 黑: ⿱？灬 -> ⿱⿱⿴口丷土灬 where `[1]` = 灬 stays valid!).
    # Keep every stroke path that still points to the SAME valid leaf component in new_decomp.
    reconciled: list[Any] = []
    for m in base_matches:
        if isinstance(m, list):
            pt = tuple(m)
            if pt in new_leaves and new_leaves[pt] not in ("？", "?"):
                old_leaf = old_leaves.get(pt)
                new_leaf = new_leaves[pt]
                if old_leaf == new_leaf or (
                    old_leaf in VISUAL_EQUIV and new_leaf in VISUAL_EQUIV[old_leaf]
                ):
                    reconciled.append(m)
                    continue
        reconciled.append(None)
    return reconciled


def detect_deterministic_issues(
    row: dict[str, Any],
    stroke_counts: dict[str, int],
    rows_by_char: dict[str, dict[str, Any]],
    traditional_forms: list[str],
) -> list[str]:
    """Returns deterministic issue codes for a character entry."""
    issues: list[str] = []
    char = row["character"]
    decomp = (row.get("decomposition") or "").strip()
    matches = row.get("matches") or []
    et = row.get("etymology") or {}

    if decomp in ("？", "?"):
        if char not in ATOMIC_SINGLE_PICTOGRAPHS:
            issues.append("missing_full_decomposition")
    elif "？" in decomp or "?" in decomp:
        issues.append("missing_component_qmark")

    if not is_valid_ids(decomp):
        issues.append("invalid_ids")

    # Malformed phonetic/semantic fields (e.g., 盐 "㕣 (yǎn)", 紧 "top component...")
    if et.get("type") == "pictophonetic":
        for field in ("phonetic", "semantic"):
            val = et.get(field)
            if val is not None and not is_single_hanzi(val):
                issues.append(f"malformed_{field}")
            elif val is not None and not component_visually_in_decomp(val, decomp, rows_by_char):
                issues.append(f"nonvisual_{field}")

    # Stroke-count mismatch between leaf in decomposition and strokes assigned in matches!
    tree, consumed = parse_ids_tree(decomp)
    if tree is not None and consumed == len(decomp):
        path_counts = collections.Counter(tuple(m) for m in matches if isinstance(m, list))
        for path, leaf in iter_ids_leaves(tree):
            if leaf in ("？", "?") or not path:
                continue
            actual = path_counts.get(path, 0)
            if actual == 0:
                continue
            allowed = set(KNOWN_VARIANT_STROKES.get(leaf, set()))
            if leaf in stroke_counts:
                allowed.add(stroke_counts[leaf])
            if allowed and all(abs(actual - a) >= 2 for a in allowed):
                issues.append(f"stroke_mismatch:{leaf}({actual}!={min(allowed)})")

    # Check if AI etymology references an undrawn non-equivalent Traditional glyph without
    # mentioning the visible simplified component(s) drawn in `decomposition`.
    ai_text = (et.get("ai") or "").strip()
    if not ai_text:
        issues.append("missing_ai")
    elif traditional_forms and any(t != char for t in traditional_forms):
        # Flag simplified chars whose decomposition has a clear visual component not mentioned in ai
        leaves = [
            l for l in extract_ids_leaf_chars(decomp)
            if l not in ("？", "?") and l != char
        ]
        if len(leaves) >= 2 and not any(l in ai_text for l in leaves):
            issues.append("ai_omits_visual_components")

    return issues


@dataclass(frozen=True)
class SearchSettings:
    degoog_endpoint: str
    min_interval_seconds: float
    timeout_seconds: int
    max_results: int
    cache_file: Path


def load_search_settings(config_path: Path) -> SearchSettings:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(config_path, encoding="utf-8")
    base_dir = config_path.parent
    if not parser.has_section("search"):
        return SearchSettings(
            degoog_endpoint="http://docker.homelab:4444/api/search",
            min_interval_seconds=1.5,
            timeout_seconds=15,
            max_results=4,
            cache_file=(base_dir / ".degoog_cache.json").resolve(),
        )
    sec = parser["search"]
    cache_rel = sec.get("cache_file", ".degoog_cache.json").strip() or ".degoog_cache.json"
    return SearchSettings(
        degoog_endpoint=sec.get("degoog_endpoint", "http://docker.homelab:4444/api/search").strip(),
        min_interval_seconds=max(0.2, float(sec.get("min_interval_seconds", "1.5"))),
        timeout_seconds=max(3, int(sec.get("timeout_seconds", "15"))),
        max_results=max(1, min(10, int(sec.get("max_results", "4")))),
        cache_file=(base_dir / cache_rel).resolve(),
    )


class DegoogClient:
    """Thread-safe, rate-limited, disk-cached client for the homelab Degoog API."""

    def __init__(self, settings: SearchSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._last_request_ts = 0.0
        self._cache: dict[str, list[dict[str, str]]] = {}
        self.live_requests = 0
        self.cache_hits = 0
        if settings.cache_file.exists():
            try:
                loaded = json.loads(settings.cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = loaded
            except Exception:
                self._cache = {}

    def _save_cache_locked(self) -> None:
        tmp = self.settings.cache_file.with_name(self.settings.cache_file.name + ".tmp")
        tmp.write_text(
            json.dumps(self._cache, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        tmp.replace(self.settings.cache_file)

    def search(self, query: str) -> list[dict[str, str]]:
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query:
            return []

        with self._lock:
            if cleaned_query in self._cache:
                self.cache_hits += 1
                return self._cache[cleaned_query][: self.settings.max_results]

            # Rate-limit live web requests politely.
            now = time.monotonic()
            wait_sec = self.settings.min_interval_seconds - (now - self._last_request_ts)
            if wait_sec > 0:
                time.sleep(wait_sec)
            self._last_request_ts = time.monotonic()
            self.live_requests += 1

        url = f"{self.settings.degoog_endpoint}?q={urllib.parse.quote(cleaned_query)}"
        req = Request(url, headers={"User-Agent": "makemeahanzi-hsk-audit/1.0"})
        results: list[dict[str, str]] = []
        for attempt in range(3):
            try:
                with urlopen(req, timeout=self.settings.timeout_seconds) as resp:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                raw_results = payload.get("results") or []
                for item in raw_results:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or "").strip()
                    snippet = str(item.get("snippet") or "").strip()
                    link = str(item.get("url") or "").strip()
                    combined_lower = f"{title} {snippet}".lower()
                    if not snippet or any(pat in combined_lower for pat in JUNK_SNIPPET_PATTERNS):
                        continue
                    results.append(
                        {
                            "title": title[:120],
                            "snippet": snippet[:280],
                            "url": link[:160],
                        }
                    )
                    if len(results) >= self.settings.max_results:
                        break
                break
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    print(f"  [degoog warn] query={cleaned_query!r} failed: {exc}", file=sys.stderr, flush=True)
                    return []
                time.sleep(2.0 * (attempt + 1))

        with self._lock:
            self._cache[cleaned_query] = results
            self._save_cache_locked()
        return results


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas for Audit & Repair
# ---------------------------------------------------------------------------

class AuditItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character: str
    needs_fix: bool
    needs_search: bool = False
    search_query: str = ""
    reason: str = ""


class AuditBatchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    flagged: list[AuditItem] = Field(default_factory=list)
    items: list[AuditItem] = Field(default_factory=list)


class RepairPictophonetic(dictionary_ai.StrictModel):
    type: Literal["pictophonetic"]
    phonetic: str | None = None
    semantic: str | None = None
    hint: str | None = None
    ai: str

    @field_validator("phonetic", "semantic")
    @classmethod
    def validate_single_hanzi(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not is_single_hanzi(cleaned):
            raise ValueError(
                f"phonetic/semantic must be a single Hanzi character or null, got {value!r}"
            )
        return cleaned

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ai must not be empty")
        if len(cleaned) > 450:
            raise ValueError("ai must be <= 450 characters")
        return cleaned


class RepairIdeographic(dictionary_ai.StrictModel):
    type: Literal["ideographic"]
    hint: str
    ai: str

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ai must not be empty")
        if len(cleaned) > 450:
            raise ValueError("ai must be <= 450 characters")
        return cleaned


class RepairPictographic(dictionary_ai.StrictModel):
    type: Literal["pictographic"]
    hint: str
    ai: str

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ai must not be empty")
        if len(cleaned) > 450:
            raise ValueError("ai must be <= 450 characters")
        return cleaned


RepairEtymology = Union[RepairPictophonetic, RepairIdeographic, RepairPictographic]


class RepairResponse(dictionary_ai.StrictModel):
    decomposition: str
    etymology: RepairEtymology = Field(discriminator="type")

    @field_validator("decomposition")
    @classmethod
    def validate_decomposition(cls, value: str) -> str:
        cleaned = value.strip()
        if not is_valid_ids(cleaned):
            raise ValueError(f"decomposition {value!r} is not a valid complete IDS string")
        return cleaned


AUDIT_SYSTEM_PROMPT = """You audit Simplified Chinese character dictionary entries (Make Me a Hanzi format) for learners who have NO knowledge of Traditional Chinese or ancient seal/oracle-bone script.

Return JSON ONLY (no markdown, no code fences) containing ONLY characters that need fixing:
{"flagged":[{"character":"练","needs_fix":true,"needs_search":true,"search_query":"练 汉字 字源 简化 柬 东","reason":"..."}]}
If ALL characters in the batch are already clean, return {"flagged":[]}.

Include a character in `flagged` ONLY if ANY of the following is true:
1. Visual vs historical decomposition mismatch: `decomposition` lists a Traditional or wrong component that is NOT what is visually drawn in the Simplified glyph (e.g. 练 has ⿰纟柬 instead of ⿰纟东; 扬/汤/畅/肠 have 昜 instead of the 3-stroke simplified right part).
2. Missing `?` / `？` component in `decomposition` on a decomposable character (e.g. 黑 = ⿱？灬, 经 = ⿰纟⿱？工, 紧 = ⿱⿰？又糸, 有 = ⿸？月, 步 = ⿱止？). (Note: truly indivisible single-component pictographs like 一, 人, 八, 女, 心, 手, 又, 寸 legitimately keep "？".)
3. Historical knowledge assumed: `etymology.ai`, `phonetic`, or `semantic` mentions an undrawn Traditional/archaic component (like 柬, 雚, 昜, 𦰩, 臱, 咼, 冃, 㕣, 臤, 門, 興, 貝, 東) WITHOUT clearly grounding the explanation in the components VISUALLY drawn in the modern Simplified character first.
4. Malformed `phonetic`/`semantic` (anything other than a single Hanzi character or null) or contradictory/confusing explanation.

Set needs_search=true ONLY when there is a real historical/simplification discrepancy or uncertain component structure that should be fact-checked via web search; set needs_search=false for straightforward fixes.
Keep `search_query` short and in Chinese (e.g. "练 汉字 字源 简化", "黑 汉字 结构 部件 字源").
Be selective: DO NOT include clean characters whose `decomposition`, `phonetic`/`semantic`, and `etymology.ai` already match the visible Simplified components and make immediate sense to a modern learner (for example 好 ⿰女子, 明 ⿰日月, 清 ⿰氵青, 妈 ⿰女马).
"""

REPAIR_SYSTEM_PROMPT = """You repair Simplified Chinese character entries (Make Me a Hanzi format) for modern learners with NO prior knowledge of Traditional Chinese or ancient script.

Return JSON ONLY (no markdown, no code fences, no extra keys):
{
  "decomposition": "<valid IDS string>",
  "etymology": {"type": "pictophonetic"|"ideographic"|"pictographic", ...}
}

Strict Rules:
1. `decomposition`:
   - Must be a valid, complete IDS string using operators ⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻ and real components matching what is VISUALLY drawn in the modern Simplified character (e.g. 练 -> "⿰纟东", 炼 -> "⿰火东", 黑 -> "⿱⿱⿴口丷土灬", 经 -> "⿰纟⿱又工", 紧 -> "⿱⿰刂又糸" or "⿱⿰丨又糸").
   - Double-check IDS operator arity: ⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻ each take EXACTLY 2 operands, while ⿲ and ⿳ take EXACTLY 3 operands! Also double-check that the leaves' total stroke count closely matches the character's stroke count.
   - Replace partial `？`/`?` placeholders with concrete, recognizable standard BMP CJK characters/radicals/strokes (such as 一, 丨, 丿, 丶, 乛, 乚, 亅, 丷, ⺌, ⺍, ⺈, ⺊, 卜, 又, 丁, 厂, 几, 刀, 匕, or allowed fragments 𠂇, 𠂉, 𠂊, 𠃓). NEVER invent rare Extension-B characters outside {𠂇, 𠂉, 𠂊, 𠃓} (e.g. use 人, never 𠆢).
   - Preserve the existing outer IDS operator whenever possible so existing stroke-to-component mappings stay intact! (For example, keep 黑 top-to-bottom `⿱...灬` rather than changing to `⿳`, and keep `练` `⿰纟东`.)
   - For truly indivisible/atomic single-unit pictographs or Kangxi radicals (like 一, 人, 心, 不, 衣, 长, 乡, 虫, 鼠, 方), do NOT force awkward multi-stroke IDS chains — simply set `"decomposition"` to the character itself (e.g. `"虫"`, `"长"`, `"衣"`) or `"？"`.
2. `etymology`:
   - For `"pictophonetic"`: exact keys `"type"`, `"phonetic"`, `"semantic"`, `"hint"`, `"ai"`.
     - `"phonetic"` and `"semantic"` MUST each be a SINGLE Hanzi character VISUALLY present in `decomposition` (or standard radical variant like 氵/水, 扌/手, 讠/言, 纟/糸, 钅/金, 亻/人, 忄/心, 灬/火, 艹, 辶, 阝) — OR `null` if simplified away. NEVER write English prose, pinyin, or parentheses in `phonetic` or `semantic`!
     - If simplification replaced the original phonetic with a different visual component (e.g. 练: 柬->东; 权: 雚->又; 场/扬/汤: 昜->𠃓; 边: 臱->力; 过: 咼->寸), either set `"phonetic"` to that visual stand-in component (e.g. `"东"` on 练, `"又"` on 权) or set `"phonetic": null` / switch to `"ideographic"` if no sound cue remains—and explain the substitution clearly in `"ai"`.
   - For `"ideographic"` or `"pictographic"`: exact keys `"type"`, `"hint"`, `"ai"`.
3. `etymology.ai`:
   - Maximum 420 characters (2–3 crisp, plain-English sentences; be concise!).
   - ALWAYS start from the components VISUALLY drawn in the modern Simplified character, pairing Hanzi with tone-marked Spoken Mandarin / classroom Pinyin (e.g. 纟 (jiǎo sī páng), 东 (dōng), 灬 (sì diǎn dǐ), 辶 (zǒu zhī dǐ), 宀 (bǎo gài tóu), 疒 (bìng zì páng), 土 (tǔ)). NEVER use archaic Kangxi readings like chuò, mián, mì, nè, pū, chì, gǔn, or jué for bound radicals/strokes!
   - If the character is simplified from a Traditional form whose original component differs (e.g. 練 糹+柬 -> 练 纟+东; 權 -> 权; 場 -> 场), explicitly explain that Traditional→Simplified replacement in plain English so a learner with zero historical background immediately understands why the character looks the way it does.
"""


def load_hsk_characters(lists_dir: Path, max_level: int = 6) -> list[tuple[str, int]]:
    """Loads unique simplified Hanzi characters from nhsk1..nhsk{max_level}.list."""
    level_of: dict[str, int] = {}
    for lvl in range(1, max_level + 1):
        list_path = lists_dir / f"nhsk{lvl}.list"
        if not list_path.exists():
            raise FileNotFoundError(f"HSK list not found: {list_path}")
        for line in list_path.read_text(encoding="utf-8").splitlines():
            word = line.strip().split("\t")[0]
            for ch in word:
                if "\u3400" <= ch <= "\u9fff":
                    level_of.setdefault(ch, lvl)
    return sorted(level_of.items(), key=lambda pair: (pair[1], pair[0]))


def load_traditional_map(cedict_db: Path | None) -> dict[str, list[str]]:
    """Maps simplified single chars -> distinct traditional forms from dictionary.db."""
    if cedict_db is None or not cedict_db.exists():
        return {}
    mapping: dict[str, list[str]] = {}
    con = sqlite3.connect(str(cedict_db))
    try:
        for simp, trad in con.execute(
            "SELECT DISTINCT simplified, traditional FROM dictionary_entries WHERE length(simplified) = 1"
        ):
            if simp and trad:
                lst = mapping.setdefault(simp, [])
                if trad not in lst:
                    lst.append(trad)
    finally:
        con.close()
    return mapping


def load_stroke_counts(graphics_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not graphics_path.exists():
        return counts
    for line in graphics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counts[row["character"]] = len(row.get("strokes") or [])
    return counts


def build_audit_batch_prompt(
    batch: list[dict[str, Any]],
    stroke_counts: dict[str, int],
    trad_map: dict[str, list[str]],
    det_issues_by_char: dict[str, list[str]],
) -> str:
    compact_entries = []
    for row in batch:
        ch = row["character"]
        trads = [t for t in trad_map.get(ch, []) if t != ch]
        compact_entries.append(
            {
                "character": ch,
                "traditional": trads if trads else None,
                "pinyin": row.get("pinyin"),
                "definition": row.get("definition"),
                "strokes": stroke_counts.get(ch, len(row.get("matches") or [])),
                "decomposition": row.get("decomposition"),
                "etymology": row.get("etymology"),
                "auto_flags": det_issues_by_char.get(ch, []),
            }
        )
    return (
        "Audit each character below for visual-vs-historical simplification discrepancies, "
        "assumed historical/Traditional knowledge, malformed fields, or missing `？` components.\n"
        "Return JSON only with ONLY the characters that need fixing: {\"flagged\": [...]}.\n\n"
        + json.dumps(compact_entries, ensure_ascii=False, separators=(",", ":"))
    )


def run_audit_batch(
    settings: dictionary_ai.Settings,
    target: dictionary_ai.APITarget,
    batch: list[dict[str, Any]],
    stroke_counts: dict[str, int],
    trad_map: dict[str, list[str]],
    det_issues_by_char: dict[str, list[str]],
) -> dict[str, AuditItem]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_audit_batch_prompt(batch, stroke_counts, trad_map, det_issues_by_char),
        },
    ]
    batch_chars = {r["character"] for r in batch}
    last_err: Exception | None = None
    last_text = ""

    for attempt in range(1, settings.max_retries + 1):
        resp = dictionary_ai.post_chat_completion(settings, target, messages)
        extracted: dictionary_ai.ExtractedResponse | None = None
        try:
            extracted = dictionary_ai.extract_text_from_response(resp)
            last_text = extracted.text
            raw_json = dictionary_ai.extract_json_block(last_text)
            parsed = AuditBatchResponse.model_validate_json(raw_json)
            returned_items = parsed.flagged if parsed.flagged else parsed.items
            by_char: dict[str, AuditItem] = {}
            for item in returned_items:
                if item.character in batch_chars:
                    by_char[item.character] = item
            # Any character omitted from `flagged` is clean unless deterministic flags require review.
            for ch in batch_chars:
                if ch not in by_char:
                    flags = det_issues_by_char.get(ch, [])
                    hard_flags = [f for f in flags if f != "ai_omits_visual_components"]
                    by_char[ch] = AuditItem(
                        character=ch,
                        needs_fix=bool(hard_flags),
                        needs_search=bool(hard_flags),
                        search_query=f"{ch} 汉字 字源 简化 部件" if hard_flags else "",
                        reason="; ".join(hard_flags),
                    )
            return by_char
        except (ValidationError, ValueError) as exc:
            last_err = exc
            if attempt == settings.max_retries:
                break
            hint = f"Previous JSON was invalid ({exc}). Return ONLY valid JSON `{{\"items\": [...]}}`."
            if extracted is None or extracted.used_reasoning_fallback:
                messages.append({"role": "user", "content": hint})
            else:
                messages.append({"role": "assistant", "content": last_text})
                messages.append({"role": "user", "content": hint})

    raise RuntimeError(f"Audit batch failed after {settings.max_retries} attempts: {last_err}")


def validate_repaired_semantics(
    char: str,
    old_decomp: str,
    repaired: RepairResponse,
    rows_by_char: dict[str, dict[str, Any]],
) -> None:
    """Extra semantic guardrails beyond Pydantic schema validation."""
    new_decomp = repaired.decomposition
    leaves = extract_ids_leaf_chars(new_decomp)

    # Disallow unexplained Extension-B tofu characters outside Inkstone's known overrides.
    for leaf in leaves:
        if ord(leaf) >= 0x20000 and leaf not in ALLOWED_EXTB_GLYPHS:
            raise ValueError(
                f"decomposition {new_decomp!r} uses rare Extension-B glyph {leaf!r} (U+{ord(leaf):04X}); "
                "use standard BMP CJK components or allowed fragments (𠂇, 𠂉, 𠂊, 𠃓) instead"
            )

    # Partial `？` must be eliminated!
    if ("？" in new_decomp or "?" in new_decomp) and new_decomp not in ("？", "?"):
        raise ValueError(
            f"decomposition {new_decomp!r} still contains a `？` placeholder; replace it with real visual components"
        )
    if new_decomp in ("？", "?") and old_decomp not in ("？", "?") and char not in ATOMIC_SINGLE_PICTOGRAPHS:
        raise ValueError(
            f"decomposition cannot regress from {old_decomp!r} to bare `？` for non-atomic character {char}"
        )

    # Verify pictophonetic phonetic/semantic components are visually present in the new decomposition.
    et = repaired.etymology
    if isinstance(et, RepairPictophonetic):
        if et.phonetic and not component_visually_in_decomp(et.phonetic, new_decomp, rows_by_char):
            raise ValueError(
                f"etymology.phonetic {et.phonetic!r} is NOT visually present in decomposition {new_decomp!r}. "
                "Use the visible component (or null / ideographic) and explain the historical origin in etymology.ai."
            )
        if et.semantic and not component_visually_in_decomp(et.semantic, new_decomp, rows_by_char):
            raise ValueError(
                f"etymology.semantic {et.semantic!r} is NOT visually present in decomposition {new_decomp!r}. "
                "Use the visible semantic component (or null / ideographic) and explain the historical origin in etymology.ai."
            )


def repair_one_character(
    settings: dictionary_ai.Settings,
    target: dictionary_ai.APITarget,
    row: dict[str, Any],
    stroke_counts: dict[str, int],
    rows_by_char: dict[str, dict[str, Any]],
    pinyin_by_character: dict[str, list[str]],
    trad_map: dict[str, list[str]],
    det_issues: list[str],
    audit_item: AuditItem,
    search_snippets: list[dict[str, str]],
) -> dict[str, Any]:
    char = row["character"]
    stroke_count = stroke_counts.get(char, len(row.get("matches") or []))
    trads = [t for t in trad_map.get(char, []) if t != char]

    # Collect per-leaf stroke counts from current matches so the model sees exact visual stroke evidence!
    old_decomp = row.get("decomposition") or ""
    old_matches = row.get("matches") or []
    tree, consumed = parse_ids_tree(old_decomp)
    leaf_stroke_summary = []
    if tree is not None and consumed == len(old_decomp):
        path_counts = collections.Counter(tuple(m) for m in old_matches if isinstance(m, list))
        for path, leaf in iter_ids_leaves(tree):
            actual = path_counts.get(path, 0)
            exp = stroke_counts.get(leaf)
            leaf_stroke_summary.append(
                f"path={list(path)} leaf={leaf} strokes_in_char={actual}"
                + (f" standalone_strokes={exp}" if exp is not None else "")
            )
        none_strokes = sum(1 for m in old_matches if m is None)
        if none_strokes:
            leaf_stroke_summary.append(f"unmatched(None)_strokes={none_strokes}")

    input_entry = dictionary_ai.InputDictionaryEntry.model_validate(row)
    refs = dictionary_ai.collect_reference_component_pinyin(input_entry, pinyin_by_character)
    ref_lines = ", ".join(f"{k}: {'/'.join(v)}" for k, v in refs.items())

    snippet_block = ""
    if search_snippets:
        formatted = "\n".join(
            f"- [{s['title']}] {s['snippet']}" for s in search_snippets
        )
        snippet_block = f"\nWeb search verification snippets (from Degoog):\n{formatted}\n"

    user_prompt = (
        f"Repair this Simplified Chinese character entry: {char} (total strokes: {stroke_count}).\n"
        f"Traditional counterpart(s): {trads if trads else 'same as simplified'}.\n"
        f"Detected structural flags: {det_issues if det_issues else 'none'}.\n"
        f"Audit reason: {audit_item.reason or 'improve visual accuracy and remove assumed historical knowledge'}.\n"
        f"Current stroke breakdown: {'; '.join(leaf_stroke_summary) or 'n/a'}.\n"
        + (f"Reference component Pinyin: {ref_lines}\n" if ref_lines else "")
        + snippet_block
        + "\nCurrent entry JSON:\n"
        + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_err: Exception | None = None
    last_text = ""
    for attempt in range(1, settings.max_retries + 1):
        resp = dictionary_ai.post_chat_completion(settings, target, messages)
        extracted: dictionary_ai.ExtractedResponse | None = None
        try:
            extracted = dictionary_ai.extract_text_from_response(resp)
            last_text = extracted.text
            raw_json = dictionary_ai.extract_json_block(last_text)
            repaired = RepairResponse.model_validate_json(raw_json)
            validate_repaired_semantics(char, old_decomp, repaired, rows_by_char)

            new_matches = reconcile_matches(
                old_decomp=old_decomp,
                new_decomp=repaired.decomposition,
                old_matches=old_matches,
                stroke_count=stroke_count,
                stroke_counts=stroke_counts,
            )
            et = repaired.etymology
            if isinstance(et, RepairPictophonetic):
                et_dict: dict[str, Any] = {
                    "type": "pictophonetic",
                    "phonetic": et.phonetic,
                    "semantic": et.semantic,
                    "hint": et.hint,
                    "ai": et.ai,
                }
            else:
                et_dict = {
                    "type": et.type,
                    "hint": et.hint,
                    "ai": et.ai,
                }
            updated_row = {
                "character": row["character"],
                "definition": row.get("definition"),
                "pinyin": row.get("pinyin") or [],
                "decomposition": repaired.decomposition,
                "etymology": et_dict,
                "radical": row.get("radical"),
                "matches": new_matches,
            }
            # Final strict validation against dictionary_ai schema!
            dictionary_ai.OutputDictionaryEntry.model_validate(updated_row)
            updated_row, _ = normalize_row_classroom_radicals(updated_row)
            return updated_row
        except (ValidationError, ValueError) as exc:
            last_err = exc
            if attempt == settings.max_retries:
                break
            hint = (
                f"Your previous reply failed strict validation:\n{exc}\n"
                "Fix the issue and return ONLY valid JSON with keys `decomposition` and `etymology`."
            )
            if extracted is None or extracted.used_reasoning_fallback:
                messages.append({"role": "user", "content": hint})
            else:
                messages.append({"role": "assistant", "content": last_text})
                messages.append({"role": "user", "content": hint})

    raise RuntimeError(
        f"Failed to repair {char} after {settings.max_retries} attempt(s): {last_err}\n"
        f"Last reply: {dictionary_ai.truncate(last_text)}"
    )


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def save_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and repair HSK 1-6 character decompositions & etymologies via GLM-5.3-Flash + Degoog."
    )
    parser.add_argument("--config", default="dictionary_ai.cfg", help="Path to dictionary_ai.cfg")
    parser.add_argument("--file", default="dictionary_ai.txt", help="Path to dictionary_ai.txt")
    parser.add_argument("--graphics", default="graphics.txt", help="Path to graphics.txt")
    parser.add_argument(
        "--hsk-lists-dir",
        default="/home/jonathan/Documents/projects/chinese/inkstone-native-fixes/inkstone-native/inkstone-native-experiment-build/assets/lists",
        help="Directory containing nhsk1.list..nhsk6.list",
    )
    parser.add_argument("--hsk-max", type=int, default=6, help="Highest HSK level to process (default: 6)")
    parser.add_argument(
        "--cedict-db",
        default="/home/jonathan/Documents/projects/chinese/inkstone-native-fixes/inkstone-native/inkstone-native-experiment-build/assets/dictionary.db",
        help="Optional CC-CEDICT dictionary.db for Simplified->Traditional lookup",
    )
    parser.add_argument("--model", default=None, help="Override LLM model id (e.g. GLM-5.3-Flash or GLM-5.3-Flash-low)")
    parser.add_argument("--chars", nargs="*", default=None, help="Optional explicit characters to process instead of full HSK 1-6")
    parser.add_argument(
        "--phase",
        choices=("all", "audit", "repair"),
        default="all",
        help="Which phase to run: audit, repair, or all (default: all)",
    )
    parser.add_argument("--audit-batch-size", type=int, default=12, help="Characters per LLM audit call (default: 12)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel LLM workers (default: 1)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max characters to process")
    parser.add_argument("--save-every", type=int, default=10, help="Persist dictionary_ai.txt every N repairs")
    parser.add_argument("--audit-state", default=".hsk16_audit_state.json", help="Resumable audit checkpoint file")
    parser.add_argument("--repair-state", default=".hsk16_repair_state.json", help="Resumable repair checkpoint file")
    parser.add_argument("--report", default=".hsk16_repair_report.jsonl", help="Before/after diff log")
    parser.add_argument("--no-search", action="store_true", help="Disable Degoog web search calls")
    parser.add_argument("--sync-dictionary", action="store_true", help="Also copy updated dictionary_ai.txt to dictionary.txt")
    parser.add_argument("--dry-run", action="store_true", help="Show deterministic audit stats and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    dict_path = Path(args.file).resolve()
    graphics_path = Path(args.graphics).resolve()

    settings = dictionary_ai.load_settings(config_path)
    base_target = settings.api_targets[0]
    target = (
        dictionary_ai.APITarget(
            endpoint=base_target.endpoint,
            model=args.model,
            api_key=base_target.api_key,
            extra_body=base_target.extra_body,
            name=base_target.name,
        )
        if args.model
        else base_target
    )
    search_settings = load_search_settings(config_path)

    rows = [
        json.loads(line)
        for line in dict_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    index_by_char = {r["character"]: idx for idx, r in enumerate(rows)}
    rows_by_char = {r["character"]: r for r in rows}
    pinyin_by_character = {
        r["character"]: [p.strip() for p in (r.get("pinyin") or []) if isinstance(p, str) and p.strip()]
        for r in rows
        if r.get("pinyin")
    }
    stroke_counts = load_stroke_counts(graphics_path)
    trad_map = load_traditional_map(Path(args.cedict_db) if args.cedict_db else None)

    if args.chars:
        target_pairs = [(ch, 0) for ch in args.chars if ch in index_by_char]
    else:
        target_pairs = [
            (ch, lvl)
            for ch, lvl in load_hsk_characters(Path(args.hsk_lists_dir), args.hsk_max)
            if ch in index_by_char
        ]
    if args.limit is not None:
        target_pairs = target_pairs[: args.limit]

    det_issues_by_char: dict[str, list[str]] = {}
    for ch, _ in target_pairs:
        det_issues_by_char[ch] = detect_deterministic_issues(
            rows_by_char[ch], stroke_counts, rows_by_char, trad_map.get(ch, [])
        )

    flagged_det = [ch for ch, _ in target_pairs if det_issues_by_char[ch]]
    print(
        f"Scope: {len(target_pairs)} HSK 1-{args.hsk_max} characters | "
        f"Deterministic flags: {len(flagged_det)} | "
        f"LLM: {target.model} @ {target.endpoint} | "
        f"Degoog: {search_settings.degoog_endpoint} (min_interval={search_settings.min_interval_seconds}s)",
        file=sys.stderr,
        flush=True,
    )
    if args.dry_run:
        for ch in flagged_det[:40]:
            print(f"  {ch}: decomp={rows_by_char[ch]['decomposition']} flags={det_issues_by_char[ch]}")
        return

    audit_state_path = Path(args.audit_state).resolve()
    repair_state_path = Path(args.repair_state).resolve()
    report_path = Path(args.report).resolve()

    audit_results: dict[str, dict[str, Any]] = {}
    if audit_state_path.exists():
        try:
            audit_results = json.loads(audit_state_path.read_text(encoding="utf-8"))
        except Exception:
            audit_results = {}

    # ------------------------------------------------------------------
    # Phase 1: Batched GLM-5.3-Flash Audit across ALL target characters
    # ------------------------------------------------------------------
    if args.phase in ("all", "audit"):
        pending_audit = [ch for ch, _ in target_pairs if ch not in audit_results]
        batches = [
            [rows_by_char[ch] for ch in pending_audit[i : i + args.audit_batch_size]]
            for i in range(0, len(pending_audit), args.audit_batch_size)
        ]
        print(
            f"[Audit] {len(pending_audit)} remaining ({len(audit_results)} already cached) -> {len(batches)} batch(es)",
            file=sys.stderr,
            flush=True,
        )
        t_audit = time.time()
        audit_lock = threading.Lock()
        completed_batches = 0

        def _do_batch(batch_rows: list[dict[str, Any]]) -> dict[str, AuditItem]:
            return run_audit_batch(
                settings, target, batch_rows, stroke_counts, trad_map, det_issues_by_char
            )

        if args.workers > 1 and len(batches) > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_do_batch, b): b for b in batches}
                for fut in as_completed(futures):
                    res_map = fut.result()
                    with audit_lock:
                        completed_batches += 1
                        for ch, item in res_map.items():
                            # Always enforce deterministic flags!
                            dflags = det_issues_by_char.get(ch, [])
                            hard_det = [f for f in dflags if f != "ai_omits_visual_components"]
                            needs_fix = item.needs_fix or bool(hard_det)
                            needs_search = item.needs_search or any(
                                f.startswith("stroke_mismatch:") or f.startswith("nonvisual_") or f == "missing_component_qmark"
                                for f in hard_det
                            )
                            q = item.search_query.strip() or (f"{ch} 汉字 字源 简化 部件" if needs_search else "")
                            audit_results[ch] = {
                                "character": ch,
                                "needs_fix": needs_fix,
                                "needs_search": needs_search,
                                "search_query": q,
                                "reason": item.reason or "; ".join(dflags),
                            }
                        save_json_atomic(audit_state_path, audit_results)
                        flagged_so_far = sum(1 for v in audit_results.values() if v.get("needs_fix"))
                        print(
                            f"  [Audit {completed_batches}/{len(batches)}] "
                            f"audited={len(audit_results)} flagged={flagged_so_far} "
                            f"elapsed={time.time() - t_audit:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )
        else:
            for b_idx, batch_rows in enumerate(batches, 1):
                res_map = _do_batch(batch_rows)
                for ch, item in res_map.items():
                    dflags = det_issues_by_char.get(ch, [])
                    hard_det = [f for f in dflags if f != "ai_omits_visual_components"]
                    needs_fix = item.needs_fix or bool(hard_det)
                    needs_search = item.needs_search or any(
                        f.startswith("stroke_mismatch:") or f.startswith("nonvisual_") or f == "missing_component_qmark"
                        for f in hard_det
                    )
                    q = item.search_query.strip() or (f"{ch} 汉字 字源 简化 部件" if needs_search else "")
                    audit_results[ch] = {
                        "character": ch,
                        "needs_fix": needs_fix,
                        "needs_search": needs_search,
                        "search_query": q,
                        "reason": item.reason or "; ".join(dflags),
                    }
                save_json_atomic(audit_state_path, audit_results)
                flagged_so_far = sum(1 for v in audit_results.values() if v.get("needs_fix"))
                print(
                    f"  [Audit {b_idx}/{len(batches)}] "
                    f"audited={len(audit_results)} flagged={flagged_so_far} "
                    f"elapsed={time.time() - t_audit:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Phase 2: Targeted Rate-Limited Degoog Search + GLM-5.3-Flash Repair
    # ------------------------------------------------------------------
    if args.phase in ("all", "repair"):
        repaired_set: set[str] = set()
        if repair_state_path.exists():
            try:
                repaired_set = set(json.loads(repair_state_path.read_text(encoding="utf-8")))
            except Exception:
                repaired_set = set()

        to_repair: list[tuple[str, AuditItem]] = []
        for ch, _ in target_pairs:
            if ch in repaired_set:
                continue
            raw_item = audit_results.get(ch)
            dflags = det_issues_by_char.get(ch, [])
            if raw_item:
                item = AuditItem.model_validate(raw_item)
                if item.needs_fix:
                    to_repair.append((ch, item))
            elif dflags:
                to_repair.append(
                    (
                        ch,
                        AuditItem(
                            character=ch,
                            needs_fix=True,
                            needs_search=True,
                            search_query=f"{ch} 汉字 字源 简化 部件",
                            reason="; ".join(dflags),
                        ),
                    )
                )

        print(
            f"[Repair] {len(to_repair)} characters to repair ({len(repaired_set)} already completed).",
            file=sys.stderr,
            flush=True,
        )
        degoog = None if args.no_search else DegoogClient(search_settings)
        t_rep = time.time()
        unsaved = 0
        failures: list[tuple[str, str]] = []
        file_lock = threading.Lock()

        def _repair_task(pair: tuple[str, AuditItem]) -> tuple[str, dict[str, Any], dict[str, Any], int]:
            ch, item = pair
            old_row = rows_by_char[ch]
            snippets: list[dict[str, str]] = []
            if degoog is not None and item.needs_search:
                q = item.search_query.strip() or f"{ch} 汉字 字源 简化 部件"
                snippets = degoog.search(q)
            new_row = repair_one_character(
                settings=settings,
                target=target,
                row=old_row,
                stroke_counts=stroke_counts,
                rows_by_char=rows_by_char,
                pinyin_by_character=pinyin_by_character,
                trad_map=trad_map,
                det_issues=det_issues_by_char.get(ch, []),
                audit_item=item,
                search_snippets=snippets,
            )
            return ch, old_row, new_row, len(snippets)

        def _commit_repaired(pos: int, total: int, ch: str, old_row: dict[str, Any], new_row: dict[str, Any], n_snip: int) -> None:
            nonlocal unsaved
            with file_lock:
                rows[index_by_char[ch]] = new_row
                rows_by_char[ch] = new_row
                repaired_set.add(ch)
                unsaved += 1
                with report_path.open("a", encoding="utf-8") as rep_f:
                    rep_f.write(
                        json.dumps(
                            {
                                "character": ch,
                                "old_decomposition": old_row.get("decomposition"),
                                "new_decomposition": new_row.get("decomposition"),
                                "old_etymology": old_row.get("etymology"),
                                "new_etymology": new_row.get("etymology"),
                                "search_snippets": n_snip,
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                if unsaved >= args.save_every:
                    write_jsonl_atomic(dict_path, rows)
                    save_json_atomic(repair_state_path, sorted(repaired_set))
                    unsaved = 0
                print(
                    f"  [Repair {pos}/{total}] {ch}: {old_row.get('decomposition')} -> {new_row.get('decomposition')} "
                    f"(snippets={n_snip}, {time.time() - t_rep:.1f}s) | ai={new_row['etymology']['ai'][:95]}",
                    file=sys.stderr,
                    flush=True,
                )

        if args.workers > 1 and len(to_repair) > 1:
            done_count = 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_repair_task, pair): pair[0] for pair in to_repair}
                for fut in as_completed(futs):
                    ch_key = futs[fut]
                    done_count += 1
                    try:
                        ch, old_row, new_row, n_snip = fut.result()
                        _commit_repaired(done_count, len(to_repair), ch, old_row, new_row, n_snip)
                    except Exception as exc:
                        failures.append((ch_key, str(exc)))
                        print(f"  [Repair ERR {done_count}/{len(to_repair)}] {ch_key}: {exc}", file=sys.stderr, flush=True)
        else:
            for pos, pair in enumerate(to_repair, 1):
                try:
                    ch, old_row, new_row, n_snip = _repair_task(pair)
                    _commit_repaired(pos, len(to_repair), ch, old_row, new_row, n_snip)
                except Exception as exc:
                    failures.append((pair[0], str(exc)))
                    print(f"  [Repair ERR {pos}/{len(to_repair)}] {pair[0]}: {exc}", file=sys.stderr, flush=True)

        # Final atomic flush!
        write_jsonl_atomic(dict_path, rows)
        save_json_atomic(repair_state_path, sorted(repaired_set))
        if args.sync_dictionary:
            sync_target = dict_path.with_name("dictionary.txt")
            write_jsonl_atomic(sync_target, rows)
            print(f"Synced {len(rows)} rows to {sync_target}.", file=sys.stderr, flush=True)

        search_summary = (
            f"degoog_live={degoog.live_requests}, degoog_cache={degoog.cache_hits}"
            if degoog is not None
            else "search=disabled"
        )
        print(
            f"Finished repairs: {len(to_repair) - len(failures)}/{len(to_repair)} succeeded, "
            f"{len(failures)} failed ({search_summary}, {time.time() - t_rep:.1f}s).",
            file=sys.stderr,
            flush=True,
        )
        if failures:
            for ch, msg in failures[:20]:
                print(f"  FAILED {ch}: {msg}", file=sys.stderr)


if __name__ == "__main__":
    main()
