#!/usr/bin/env python3
"""Generate dictionary_ai.txt from dictionary.txt via an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import configparser
import json
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence, Union
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


SYSTEM_PROMPT = """You create etymology JSON for a Chinese character dictionary.
Return JSON only. Do not return markdown, code fences, explanations, or extra keys.

You must return exactly one object shaped like:
{"etymology":{"type":"ideographic"|"pictographic"|"pictophonetic", ...}}

Rules:
- If the input already contains an etymology object, treat its known fields as the source of truth
  UNLESS a Simplified character's historical component does not match what is visually drawn.
- Always return an etymology object that includes an "ai" field.
- For type "pictophonetic", include exactly these keys:
  "type", "phonetic", "semantic", "hint", "ai"
  where "phonetic" and "semantic" are each either a single Hanzi character visibly present in the
  character (or standard radical variant) or null — NEVER English prose or parenthetical pinyin.
- For type "ideographic" or "pictographic", include exactly these keys:
  "type", "hint", "ai"
- Use null for unknown pictophonetic fields instead of inventing certainty.
- Keep "ai" concise (maximum 360 characters, 1-2 short sentences), learner-friendly, and plain English.
- Never assume the learner knows Traditional Chinese or ancient seal/oracle-bone script:
  always ground "ai" in the components visibly drawn in the character first. When a Simplified
  component replaced a Traditional component (for example 练 visually shows 纟 + 东, simplified from
  traditional 練 糹 + 柬; or 权/欢/鸡 use 又 in place of a complex phonetic), state the visible
  components first and briefly explain the simplification in plain English.
- In "ai", explicitly mention the actual Chinese character and relevant components
  or radicals (for example 齒, 吾, 扌, 讠), not only English glosses.
- For radicals and components, pair the Hanzi with its Spoken Mandarin / classroom
  Pinyin name whenever possible (for example 讠 (yán zì páng), 扌 (tí shǒu páng),
  氵 (sān diǎn shuǐ), 辶 (zǒu zhī dǐ), 宀 (bǎo gài tóu), 疒 (bìng zì páng)) — NEVER
  use archaic Kangxi readings like chuò, mián, mì, nè, pū, chì, gǔn, or jué — instead
  of writing English-only parentheticals like 讠 (speech). Explain meanings in plain
  English prose when helpful, while keeping both the Hanzi and spoken Pinyin visible.
- "ai" should explain how the character form works, not just restate the definition.
"""

TRANSIENT_API_RETRY_DELAYS_SECONDS = (60, 300, 1200)


def fail(message: str) -> "NoReturn":
    raise SystemExit(message)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InputIdeographicEtymology(StrictModel):
    type: Literal["ideographic"]
    hint: str
    ai: str | None = None


class InputPictographicEtymology(StrictModel):
    type: Literal["pictographic"]
    hint: str
    ai: str | None = None


class InputPictophoneticEtymology(StrictModel):
    type: Literal["pictophonetic"]
    phonetic: str | None = None
    semantic: str | None = None
    hint: str | None = None
    ai: str | None = None


InputEtymology = Annotated[
    Union[
        InputIdeographicEtymology,
        InputPictographicEtymology,
        InputPictophoneticEtymology,
    ],
    Field(discriminator="type"),
]


class OutputIdeographicEtymology(StrictModel):
    type: Literal["ideographic"]
    hint: str
    ai: str

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("ai must not be empty")
        if len(value) > 450:
            raise ValueError("ai must stay concise")
        return value


class OutputPictographicEtymology(StrictModel):
    type: Literal["pictographic"]
    hint: str
    ai: str

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("ai must not be empty")
        if len(value) > 450:
            raise ValueError("ai must stay concise")
        return value


class OutputPictophoneticEtymology(StrictModel):
    type: Literal["pictophonetic"]
    phonetic: str | None = None
    semantic: str | None = None
    hint: str | None = None
    ai: str

    @field_validator("ai")
    @classmethod
    def validate_ai(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("ai must not be empty")
        if len(value) > 450:
            raise ValueError("ai must stay concise")
        return value


OutputEtymology = Annotated[
    Union[
        OutputIdeographicEtymology,
        OutputPictographicEtymology,
        OutputPictophoneticEtymology,
    ],
    Field(discriminator="type"),
]


class AIEnvelope(StrictModel):
    etymology: OutputEtymology


class InputDictionaryEntry(StrictModel):
    character: str
    definition: str | None = None
    pinyin: list[str]
    decomposition: str
    etymology: InputEtymology | None = None
    radical: str
    matches: list[Any]


class OutputDictionaryEntry(StrictModel):
    character: str
    definition: str | None = None
    pinyin: list[str]
    decomposition: str
    etymology: OutputEtymology
    radical: str
    matches: list[Any]


@dataclass(frozen=True)
class APITarget:
    endpoint: str
    model: str
    api_key: str | None
    extra_body: dict[str, Any]
    name: str


@dataclass(frozen=True)
class Settings:
    api_targets: tuple[APITarget, ...]
    input_file: Path
    output_file: Path
    timeout_seconds: int
    temperature: float
    max_tokens: int
    max_retries: int
    resume: bool
    sleep_seconds: float
    log_every: int
    response_format_type: str | None
    thinking_budget_tokens: int | None


@dataclass(frozen=True)
class InputRow:
    sequence_index: int
    line_number: int
    entry: InputDictionaryEntry


@dataclass(frozen=True)
class InputData:
    rows: tuple[InputRow, ...]
    rows_missing_etymology: int

    @property
    def total_rows(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class OutputRowIssue:
    line_number: int
    character: str


@dataclass(frozen=True)
class OutputAudit:
    input_row_count: int
    total_rows: int
    reusable_rows: dict[int, str]
    missing_sequence_indices: tuple[int, ...]
    duplicate_rows: tuple[OutputRowIssue, ...]
    extra_rows: tuple[OutputRowIssue, ...]
    out_of_order_rows: tuple[OutputRowIssue, ...]
    stale_rows: tuple[OutputRowIssue, ...]
    prefix_rows: int

    @property
    def reusable_count(self) -> int:
        return len(self.reusable_rows)

    @property
    def missing_count(self) -> int:
        return len(self.missing_sequence_indices)

    @property
    def is_exact_match(self) -> bool:
        return self.total_rows == self.input_row_count and self.prefix_rows == self.input_row_count

    @property
    def is_append_safe_prefix(self) -> bool:
        return self.total_rows < self.input_row_count and self.prefix_rows == self.total_rows


@dataclass(frozen=True)
class GenerationPlan:
    rewrite_output: bool
    skip_rows: int
    audit: OutputAudit | None = None


@dataclass(frozen=True)
class ExtractedResponse:
    text: str
    source: str
    used_reasoning_fallback: bool = False


@dataclass(frozen=True)
class GenerationTask:
    sequence_index: int
    line_number: int
    entry: InputDictionaryEntry
    pinyin_by_character: dict[str, list[str]] | None = None


def parse_optional_json_object(raw_value: str, setting_name: str) -> dict[str, Any]:
    if not raw_value.strip():
        return {}

    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        fail(f"{setting_name} must be valid JSON: {exc}")

    if not isinstance(parsed, dict):
        fail(f"{setting_name} must decode to a JSON object")

    return parsed


def parse_optional_int(raw_value: str, setting_name: str) -> int | None:
    stripped = raw_value.strip()
    if not stripped:
        return None

    try:
        return int(stripped)
    except ValueError as exc:
        fail(f"{setting_name} must be an integer: {exc}")


def parse_config_value(raw_value: str) -> Any:
    stripped = raw_value.strip()
    if not stripped:
        return None

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def parse_generation_request_fields(parser: configparser.ConfigParser) -> dict[str, Any]:
    if not parser.has_section("generation"):
        return {}

    handled_keys = {
        "timeout_seconds",
        "temperature",
        "max_tokens",
        "max_retries",
        "resume",
        "sleep_seconds",
        "log_every",
        "response_format_type",
        "thinking_budget_tokens",
        "workflow_mode",
    }
    request_fields: dict[str, Any] = {}
    for key, raw_value in parser.items("generation", raw=True):
        if key in handled_keys:
            continue
        value = parse_config_value(raw_value)
        if value is not None:
            request_fields[key] = value
    return request_fields


def load_api_target(
    parser: configparser.ConfigParser,
    section_name: str,
    generation_request_fields: dict[str, Any],
    required: bool,
) -> APITarget | None:
    if not parser.has_section(section_name):
        if required:
            fail(f"Config is missing [{section_name}] section")
        return None

    endpoint = parser.get(section_name, "endpoint", fallback="").strip()
    model = parser.get(section_name, "model", fallback="").strip()
    api_key = parser.get(section_name, "api_key", fallback="").strip() or None
    raw_extra_body = parser.get(section_name, "extra_body_json", fallback="")

    if not endpoint and not model:
        if api_key or raw_extra_body.strip():
            fail(
                f"[{section_name}] endpoint and model must both be set when "
                f"other [{section_name}] values are configured"
            )
        if required:
            fail(f"Config is missing [{section_name}] endpoint")
        return None

    if not endpoint or not model:
        fail(f"[{section_name}] endpoint and model must either both be set or both be blank")

    extra_body = dict(generation_request_fields)
    extra_body.update(
        parse_optional_json_object(
            raw_extra_body,
            f"[{section_name}] extra_body_json",
        )
    )
    return APITarget(
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        extra_body=extra_body,
        name=section_name,
    )


def load_settings(config_path: Path) -> Settings:
    parser = configparser.ConfigParser()
    loaded = parser.read(config_path, encoding="utf-8")
    if not loaded:
        fail(
            f"Config file not found: {config_path}\n"
            "Copy or edit dictionary_ai.cfg and try again."
        )

    generation_request_fields = parse_generation_request_fields(parser)
    primary_target = load_api_target(
        parser,
        "api",
        generation_request_fields=generation_request_fields,
        required=True,
    )
    secondary_target = load_api_target(
        parser,
        "api2",
        generation_request_fields=generation_request_fields,
        required=False,
    )
    if primary_target is None:
        fail("Config is missing [api] endpoint and model")
    input_file = Path(
        parser.get("files", "input_file", fallback="dictionary.txt")
    ).expanduser()
    output_file = Path(
        parser.get("files", "output_file", fallback="dictionary_ai.txt")
    ).expanduser()
    response_format_type = (
        parser.get("generation", "response_format_type", fallback="json_object")
        .strip()
        .lower()
    )
    thinking_budget_tokens = parse_optional_int(
        parser.get("generation", "thinking_budget_tokens", fallback=""),
        "[generation] thinking_budget_tokens",
    )
    if response_format_type in {"", "none", "off", "false"}:
        response_format_type = None
    elif response_format_type != "json_object":
        fail(
            "response_format_type must be one of: json_object, none"
        )

    settings = Settings(
        api_targets=(primary_target,)
        if secondary_target is None
        else (primary_target, secondary_target),
        input_file=input_file,
        output_file=output_file,
        timeout_seconds=parser.getint("generation", "timeout_seconds", fallback=120),
        temperature=parser.getfloat("generation", "temperature", fallback=0.2),
        max_tokens=parser.getint("generation", "max_tokens", fallback=220),
        max_retries=parser.getint("generation", "max_retries", fallback=3),
        resume=parser.getboolean("generation", "resume", fallback=True),
        sleep_seconds=parser.getfloat("generation", "sleep_seconds", fallback=0.0),
        log_every=parser.getint("generation", "log_every", fallback=50),
        response_format_type=response_format_type,
        thinking_budget_tokens=thinking_budget_tokens,
    )

    if settings.max_retries < 1:
        fail("max_retries must be at least 1")
    if settings.timeout_seconds < 1:
        fail("timeout_seconds must be at least 1")
    if settings.max_tokens < 1:
        fail("max_tokens must be at least 1")
    if settings.log_every < 1:
        fail("log_every must be at least 1")
    if settings.input_file.resolve() == settings.output_file.resolve():
        fail("input_file and output_file must be different paths")

    return settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate dictionary.txt rows, call an OpenAI-compatible endpoint, "
            "and write dictionary_ai.txt with schema-validated etymology.ai fields."
        )
    )
    parser.add_argument(
        "--config",
        default="dictionary_ai.cfg",
        help="Path to the .cfg file (default: %(default)s)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate input and any existing output file, then exit without API calls.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process this many rows after any resume offset.",
    )
    parser.add_argument(
        "--start-line",
        type=int,
        default=1,
        help="1-based input line to start from when not resuming an existing output file.",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Start a new output file instead of resuming an existing one.",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr)


def canonical_input_record(entry: InputDictionaryEntry) -> dict[str, Any]:
    record: dict[str, Any] = {"character": entry.character}
    if "definition" in entry.model_fields_set:
        record["definition"] = entry.definition
    record["pinyin"] = entry.pinyin
    record["decomposition"] = entry.decomposition
    record["etymology"] = canonical_input_etymology(entry.etymology)
    record["radical"] = entry.radical
    record["matches"] = entry.matches
    return record


def canonical_input_etymology(etymology: InputEtymology | None) -> dict[str, Any] | None:
    if etymology is None:
        return None
    if isinstance(etymology, InputPictophoneticEtymology):
        return {
            "type": etymology.type,
            "phonetic": etymology.phonetic,
            "semantic": etymology.semantic,
            "hint": etymology.hint,
        }
    return {"type": etymology.type, "hint": etymology.hint}


def canonical_output_etymology(etymology: OutputEtymology) -> dict[str, Any]:
    if isinstance(etymology, OutputPictophoneticEtymology):
        return {
            "type": etymology.type,
            "phonetic": etymology.phonetic,
            "semantic": etymology.semantic,
            "hint": etymology.hint,
            "ai": etymology.ai,
        }
    return {"type": etymology.type, "hint": etymology.hint, "ai": etymology.ai}


def build_output_record(
    entry: InputDictionaryEntry, etymology: OutputEtymology
) -> OutputDictionaryEntry:
    record: dict[str, Any] = {"character": entry.character}
    if "definition" in entry.model_fields_set:
        record["definition"] = entry.definition
    record["pinyin"] = entry.pinyin
    record["decomposition"] = entry.decomposition
    record["etymology"] = canonical_output_etymology(etymology)
    record["radical"] = entry.radical
    record["matches"] = entry.matches
    return OutputDictionaryEntry.model_validate(record)


def serialize_output_record(
    entry: InputDictionaryEntry, etymology: OutputEtymology
) -> str:
    output_record = build_output_record(entry, etymology)
    payload = build_output_record_dict(output_record, entry)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_output_record_dict(
    output_entry: OutputDictionaryEntry, input_entry: InputDictionaryEntry
) -> dict[str, Any]:
    record: dict[str, Any] = {"character": output_entry.character}
    if "definition" in input_entry.model_fields_set:
        record["definition"] = output_entry.definition
    record["pinyin"] = output_entry.pinyin
    record["decomposition"] = output_entry.decomposition
    record["etymology"] = canonical_output_etymology(output_entry.etymology)
    record["radical"] = output_entry.radical
    record["matches"] = output_entry.matches
    return record


def load_input_data(path: Path) -> InputData:
    rows: list[InputRow] = []
    rows_missing_etymology = 0
    seen_characters: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                entry = InputDictionaryEntry.model_validate_json(stripped)
            except ValidationError as exc:
                fail(f"Input validation failed on line {line_number} of {path}: {exc}")
            previous_line = seen_characters.get(entry.character)
            if previous_line is not None:
                fail(
                    "Input validation failed because dictionary.txt is not unique by "
                    f"character: {entry.character!r} appears on lines {previous_line} "
                    f"and {line_number} of {path}."
                )
            seen_characters[entry.character] = line_number
            rows.append(
                InputRow(
                    sequence_index=len(rows),
                    line_number=line_number,
                    entry=entry,
                )
            )
            if entry.etymology is None:
                rows_missing_etymology += 1

    return InputData(rows=tuple(rows), rows_missing_etymology=rows_missing_etymology)


def normalized_output_record_dict(
    input_row: InputRow, output_entry: OutputDictionaryEntry
) -> dict[str, Any]:
    normalized_entry = build_output_record(
        input_row.entry,
        merge_etymology(input_row.entry.etymology, output_entry.etymology),
    )
    return build_output_record_dict(normalized_entry, input_row.entry)


def validate_output_file(path: Path, input_data: InputData) -> OutputAudit:
    input_rows_by_character = {
        row.entry.character: row for row in input_data.rows
    }
    reusable_rows: dict[int, str] = {}
    duplicate_rows: list[OutputRowIssue] = []
    extra_rows: list[OutputRowIssue] = []
    out_of_order_rows: list[OutputRowIssue] = []
    stale_rows: list[OutputRowIssue] = []
    seen_characters: set[str] = set()
    total_rows = 0
    prefix_rows = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                raw_payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                fail(f"Output validation failed on line {line_number} of {path}: {exc}")
            try:
                output_entry = OutputDictionaryEntry.model_validate_json(stripped)
            except ValidationError as exc:
                fail(f"Output validation failed on line {line_number} of {path}: {exc}")

            output_row_index = total_rows
            total_rows += 1
            input_row = input_rows_by_character.get(output_entry.character)
            if input_row is None:
                extra_rows.append(
                    OutputRowIssue(line_number=line_number, character=output_entry.character)
                )
                continue

            normalized_payload = normalized_output_record_dict(input_row, output_entry)
            in_sync = raw_payload == normalized_payload
            if not in_sync:
                stale_rows.append(
                    OutputRowIssue(line_number=line_number, character=output_entry.character)
                )

            if output_entry.character in seen_characters:
                duplicate_rows.append(
                    OutputRowIssue(line_number=line_number, character=output_entry.character)
                )
                continue

            seen_characters.add(output_entry.character)
            reusable_rows[input_row.sequence_index] = json.dumps(
                normalized_payload,
                ensure_ascii=False,
                separators=(",", ":"),
            )

            if input_row.sequence_index != output_row_index:
                out_of_order_rows.append(
                    OutputRowIssue(line_number=line_number, character=output_entry.character)
                )

            if (
                prefix_rows == output_row_index
                and input_row.sequence_index == output_row_index
                and in_sync
            ):
                prefix_rows += 1

    missing_sequence_indices = tuple(
        row.sequence_index
        for row in input_data.rows
        if row.sequence_index not in reusable_rows
    )
    return OutputAudit(
        input_row_count=input_data.total_rows,
        total_rows=total_rows,
        reusable_rows=reusable_rows,
        missing_sequence_indices=missing_sequence_indices,
        duplicate_rows=tuple(duplicate_rows),
        extra_rows=tuple(extra_rows),
        out_of_order_rows=tuple(out_of_order_rows),
        stale_rows=tuple(stale_rows),
        prefix_rows=prefix_rows,
    )


def join_text_fragments(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [join_text_fragments(item) for item in value]
        return "".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        if value.get("type") == "text":
            return join_text_fragments(value.get("text"))
        if value.get("type") in {"output_text", "input_text"}:
            return join_text_fragments(value.get("text"))

        for key in ("text", "content", "output_text", "completion", "generated_text", "value"):
            if key in value:
                text = join_text_fragments(value[key])
                if text:
                    return text
    return ""


def collect_reasoning_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [collect_reasoning_text(item) for item in value]
        return "".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        for key in (
            "reasoning",
            "reasoning_content",
            "reasoning_text",
            "analysis",
            "thinking",
        ):
            if key in value:
                text = collect_reasoning_text(value[key])
                if text:
                    return text
    return ""


QWEN_THINK_CLOSE = "</think>"
GEMMA_THOUGHT_BLOCK_RE = re.compile(
    r"^\s*<\|channel(?:\|)?>\s*(?:thought|analysis)\s*(.*?)"
    r"(?:<channel\|>|<\|channel\|>)\s*",
    re.DOTALL,
)


def normalize_model_output_text(text: str) -> str:
    candidate = text.strip()
    if not candidate:
        return candidate

    # Qwen reasoning output may contain a full <think>...</think> block,
    # or only a trailing </think> marker from some chat templates.
    if QWEN_THINK_CLOSE in candidate:
        trailing = candidate.split(QWEN_THINK_CLOSE, 1)[1].strip()
        if trailing:
            candidate = trailing

    # Gemma thought channels may be returned inline before the final answer.
    while True:
        match = GEMMA_THOUGHT_BLOCK_RE.match(candidate)
        if not match:
            break
        trailing = candidate[match.end() :].strip()
        if not trailing:
            break
        candidate = trailing

    return candidate


def extract_text_from_response(response_payload: dict[str, Any]) -> ExtractedResponse:
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response did not contain any choices")

    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("response choice was not an object")

    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        joined = normalize_model_output_text(join_text_fragments(content))
        if joined:
            return ExtractedResponse(joined, "choices[0].message.content")

        for key in ("output_text", "completion", "generated_text"):
            if key in message:
                joined = normalize_model_output_text(join_text_fragments(message[key]))
                if joined:
                    return ExtractedResponse(joined, f"choices[0].message.{key}")

    text = choice.get("text")
    if isinstance(text, str) and text.strip():
        return ExtractedResponse(normalize_model_output_text(text), "choices[0].text")

    for key in ("output_text", "completion", "generated_text"):
        if key in choice:
            joined = normalize_model_output_text(join_text_fragments(choice[key]))
            if joined:
                return ExtractedResponse(joined, f"choices[0].{key}")

    if isinstance(message, dict):
        reasoning = normalize_model_output_text(collect_reasoning_text(message))
        if reasoning:
            return ExtractedResponse(
                reasoning,
                "choices[0].message.reasoning_content",
                used_reasoning_fallback=True,
            )

    reasoning = normalize_model_output_text(collect_reasoning_text(choice))
    if reasoning:
        return ExtractedResponse(
            reasoning,
            "choices[0].reasoning_content",
            used_reasoning_fallback=True,
        )

    raise ValueError(
        "response did not contain usable assistant text; choice payload was: "
        f"{truncate(json.dumps(choice, ensure_ascii=False, separators=(',', ':')))}"
    )


def extract_json_block(text: str) -> str:
    candidate = normalize_model_output_text(text)
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    if candidate.startswith("{") and candidate.endswith("}"):
        return candidate

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        return candidate[start : end + 1]

    raise ValueError("could not find a JSON object in the model response")


def truncate(text: str, limit: int = 400) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def is_retryable_http_status(status_code: int) -> bool:
    return 500 <= status_code <= 599


def format_retry_delay(seconds: int) -> str:
    minutes, remainder = divmod(seconds, 60)
    if remainder == 0:
        if minutes == 1:
            return "1 minute"
        return f"{minutes} minutes"
    return f"{seconds} seconds"


def build_request_payload(
    settings: Settings,
    target: APITarget,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    payload = {
        "model": target.model,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "stream": False,
    }
    if settings.response_format_type == "json_object":
        payload["response_format"] = {"type": "json_object"}
    if settings.thinking_budget_tokens is not None:
        payload["thinking_budget_tokens"] = settings.thinking_budget_tokens
    if target.extra_body:
        payload.update(target.extra_body)
    return payload


def post_chat_completion(
    settings: Settings,
    target: APITarget,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    payload = build_request_payload(settings, target, messages)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"

    request = Request(target.endpoint, data=body, headers=headers, method="POST")
    raw_response = ""
    retry_count = len(TRANSIENT_API_RETRY_DELAYS_SECONDS)
    for attempt_index in range(retry_count + 1):
        try:
            with urlopen(request, timeout=settings.timeout_seconds) as response:
                raw_response = response.read().decode("utf-8")
            break
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if not is_retryable_http_status(exc.code) or attempt_index == retry_count:
                raise RuntimeError(
                    f"HTTP {exc.code} from {target.endpoint}: {truncate(detail)}"
                ) from exc
            retry_delay = TRANSIENT_API_RETRY_DELAYS_SECONDS[attempt_index]
            log(
                f"Transient HTTP {exc.code} from {target.endpoint}: "
                f"{truncate(detail)} Retrying in {format_retry_delay(retry_delay)} "
                f"(retry {attempt_index + 1}/{retry_count})."
            )
            time.sleep(retry_delay)
        except URLError as exc:
            if attempt_index == retry_count:
                raise RuntimeError(
                    f"Could not reach {target.endpoint}: {exc.reason}"
                ) from exc
            retry_delay = TRANSIENT_API_RETRY_DELAYS_SECONDS[attempt_index]
            log(
                f"Connection error to {target.endpoint}: {exc.reason}. "
                f"Retrying in {format_retry_delay(retry_delay)} "
                f"(retry {attempt_index + 1}/{retry_count})."
            )
            time.sleep(retry_delay)

    try:
        return json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "The endpoint response was not valid JSON: "
            f"{truncate(raw_response)}"
        ) from exc


def collect_reference_component_pinyin(
    entry: InputDictionaryEntry,
    pinyin_by_character: dict[str, list[str]] | None,
) -> dict[str, list[str]]:
    if not pinyin_by_character:
        return {}

    candidates: list[str] = []
    if entry.radical:
        candidates.append(entry.radical)
    if isinstance(entry.etymology, InputPictophoneticEtymology):
        if entry.etymology.semantic:
            candidates.append(entry.etymology.semantic)
        if entry.etymology.phonetic:
            candidates.append(entry.etymology.phonetic)
    for ch in entry.decomposition:
        cp = ord(ch)
        if 0x2FF0 <= cp <= 0x2FFB or ch in {"?", "？", entry.character}:
            continue
        candidates.append(ch)

    refs: dict[str, list[str]] = {}
    for symbol in candidates:
        symbol = symbol.strip()
        if not symbol or symbol in refs:
            continue
        readings = [p.strip() for p in pinyin_by_character.get(symbol, []) if p.strip()]
        if readings:
            refs[symbol] = readings
    return refs


def build_user_prompt(
    entry: InputDictionaryEntry,
    pinyin_by_character: dict[str, list[str]] | None = None,
) -> str:
    serialized_entry = json.dumps(
        canonical_input_record(entry),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    refs = collect_reference_component_pinyin(entry, pinyin_by_character)
    ref_block = ""
    if refs:
        formatted = ", ".join(f"{sym}: {'/'.join(readings)}" for sym, readings in refs.items())
        ref_block = f"\nReference Pinyin for radical/components: {formatted}\n"
    return (
        "Create or repair the `etymology` object for this dictionary entry.\n"
        "Return only JSON as {\"etymology\": ...}.\n"
        "If the entry already has etymology fields, preserve them unless they are missing.\n"
        "In `ai`, pair radicals and components with their tone-marked Pinyin whenever possible "
        "(for example 讠 (yán) instead of 讠 (speech)).\n"
        "Use cautious wording in `ai` when the structure is uncertain.\n"
        "Keep `ai` to one or two short sentences (maximum 300 characters).\n"
        f"{ref_block}\n"
        f"Entry:\n{serialized_entry}"
    )


def repair_message(error_text: str) -> str:
    return (
        "Your previous reply was invalid.\n"
        "Return only JSON with the exact shape {\"etymology\": ...} and no extra text.\n"
        "Validation error:\n"
        f"{error_text}"
    )


def reasoning_only_retry_message(error_text: str) -> str:
    return (
        "Your previous reply did not contain any final assistant JSON content.\n"
        "Return only the final JSON object as assistant content with the exact shape "
        "{\"etymology\": ...}. Do not include reasoning or hidden thinking.\n"
        "Validation error:\n"
        f"{error_text}"
    )


def parse_output_etymology(
    entry: InputDictionaryEntry, text: str
) -> OutputEtymology:
    json_block = extract_json_block(text)
    envelope = AIEnvelope.model_validate_json(json_block)
    return merge_etymology(entry.etymology, envelope.etymology)


def merge_etymology(
    existing: InputEtymology | None, generated: OutputEtymology
) -> OutputEtymology:
    if existing is None:
        return generated

    if isinstance(existing, InputPictophoneticEtymology):
        generated_phonetic = (
            generated.phonetic if isinstance(generated, OutputPictophoneticEtymology) else None
        )
        generated_semantic = (
            generated.semantic if isinstance(generated, OutputPictophoneticEtymology) else None
        )
        generated_hint = (
            generated.hint if isinstance(generated, OutputPictophoneticEtymology) else None
        )
        return OutputPictophoneticEtymology.model_validate(
            {
                "type": "pictophonetic",
                "phonetic": existing.phonetic
                if existing.phonetic is not None
                else generated_phonetic,
                "semantic": existing.semantic
                if existing.semantic is not None
                else generated_semantic,
                "hint": existing.hint if existing.hint is not None else generated_hint,
                "ai": generated.ai,
            }
        )

    return type_to_output_model(existing.type).model_validate(
        {
            "type": existing.type,
            "hint": existing.hint
            if existing.hint is not None
            else generated.hint,
            "ai": generated.ai,
        }
    )


def type_to_output_model(
    etymology_type: str,
) -> type[OutputIdeographicEtymology] | type[OutputPictographicEtymology]:
    if etymology_type == "ideographic":
        return OutputIdeographicEtymology
    if etymology_type == "pictographic":
        return OutputPictographicEtymology
    raise ValueError(f"unsupported etymology type for non-pictophonetic merge: {etymology_type}")


def generate_etymology(
    settings: Settings,
    target: APITarget,
    line_number: int,
    entry: InputDictionaryEntry,
    pinyin_by_character: dict[str, list[str]] | None = None,
) -> OutputEtymology:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(entry, pinyin_by_character)},
    ]

    last_error: Exception | None = None
    last_text = ""
    last_source = ""
    last_payload_excerpt = ""

    for attempt in range(1, settings.max_retries + 1):
        response_payload = post_chat_completion(settings, target, messages)
        last_payload_excerpt = truncate(
            json.dumps(response_payload, ensure_ascii=False, separators=(",", ":"))
        )
        extracted: ExtractedResponse | None = None
        try:
            extracted = extract_text_from_response(response_payload)
            last_text = extracted.text
            last_source = extracted.source
            return parse_output_etymology(entry, last_text)
        except (ValidationError, ValueError) as exc:
            last_error = exc
            if attempt == settings.max_retries:
                break
            if extracted is None:
                messages.append({"role": "user", "content": repair_message(str(exc))})
            elif extracted.used_reasoning_fallback:
                messages.append(
                    {"role": "user", "content": reasoning_only_retry_message(str(exc))}
                )
            else:
                messages.append({"role": "assistant", "content": last_text})
                messages.append({"role": "user", "content": repair_message(str(exc))})

    raise RuntimeError(
        f"Model response from {target.name} ({target.model}) for input line {line_number} "
        f"never validated after "
        f"{settings.max_retries} attempt(s).\n"
        f"Last response source: {last_source or 'unknown'}\n"
        f"Last error: {last_error}\n"
        f"Last response: {truncate(last_text)}\n"
        f"Last raw payload: {last_payload_excerpt}\n"
        "If the model reached the output limit before returning final JSON, "
        "increase max_tokens in dictionary_ai.cfg. Use thinking_budget_tokens "
        "only if you explicitly want to cap hidden reasoning."
    )


def build_pinyin_lookup(input_rows: Sequence[InputRow]) -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    for row in input_rows:
        readings = [p.strip() for p in row.entry.pinyin if p.strip()]
        if readings:
            lookup[row.entry.character] = readings
    return lookup


def build_generation_tasks(
    input_rows: Sequence[InputRow], skip_rows: int, limit: int | None
) -> list[GenerationTask]:
    pinyin_lookup = build_pinyin_lookup(input_rows)
    tasks: list[GenerationTask] = []
    for input_row in input_rows[skip_rows:]:
        if limit is not None and len(tasks) >= limit:
            break
        tasks.append(
            GenerationTask(
                sequence_index=input_row.sequence_index,
                line_number=input_row.line_number,
                entry=input_row.entry,
                pinyin_by_character=pinyin_lookup,
            )
        )

    return tasks


def generate_output_row(
    settings: Settings,
    target: APITarget,
    task: GenerationTask,
    pinyin_by_character: dict[str, list[str]] | None = None,
) -> str:
    etymology = generate_etymology(
        settings,
        target,
        task.line_number,
        task.entry,
        pinyin_by_character
        if pinyin_by_character is not None
        else task.pinyin_by_character,
    )
    serialized = serialize_output_record(task.entry, etymology)
    OutputDictionaryEntry.model_validate_json(serialized)
    if settings.sleep_seconds > 0:
        time.sleep(settings.sleep_seconds)
    return serialized


def log_progress(
    processed_this_run: int,
    already_resolved_rows: int,
    total_rows: int,
    line_number: int,
    log_every: int,
) -> None:
    absolute_processed = already_resolved_rows + processed_this_run
    if (
        processed_this_run == 1
        or absolute_processed == total_rows
        or processed_this_run % log_every == 0
    ):
        log(
            f"Processed {absolute_processed}/{total_rows} rows "
            f"(latest input line {line_number})."
        )


def format_issue_examples(issues: Sequence[OutputRowIssue]) -> str:
    if not issues:
        return ""
    sample = ", ".join(f"{issue.character}@{issue.line_number}" for issue in issues[:5])
    remaining = len(issues) - 5
    if remaining > 0:
        sample += f", +{remaining} more"
    return sample


def format_character_examples(characters: Sequence[str]) -> str:
    if not characters:
        return ""
    sample = ", ".join(characters[:5])
    remaining = len(characters) - 5
    if remaining > 0:
        sample += f", +{remaining} more"
    return sample


def describe_output_audit(
    path: Path,
    input_file: Path,
    input_data: InputData,
    audit: OutputAudit,
) -> str:
    details = [f"reusable rows: {audit.reusable_count}/{input_data.total_rows}"]
    if audit.missing_count:
        missing_characters = [
            input_data.rows[index].entry.character for index in audit.missing_sequence_indices
        ]
        details.append(
            "missing characters: "
            f"{audit.missing_count} ({format_character_examples(missing_characters)})"
        )
    if audit.duplicate_rows:
        details.append(
            "duplicate output rows: "
            f"{len(audit.duplicate_rows)} ({format_issue_examples(audit.duplicate_rows)})"
        )
    if audit.extra_rows:
        details.append(
            "extra output rows: "
            f"{len(audit.extra_rows)} ({format_issue_examples(audit.extra_rows)})"
        )
    if audit.out_of_order_rows:
        details.append(
            "out-of-order rows: "
            f"{len(audit.out_of_order_rows)} ({format_issue_examples(audit.out_of_order_rows)})"
        )
    if audit.stale_rows:
        details.append(
            "rows needing normalization: "
            f"{len(audit.stale_rows)} ({format_issue_examples(audit.stale_rows)})"
        )
    return f"{path} is not a one-to-one match for {input_file}: " + "; ".join(details) + "."


def run_validation_only(settings: Settings) -> None:
    input_data = load_input_data(settings.input_file)
    log(
        f"Validated {input_data.total_rows} input rows from {settings.input_file}. "
        f"Rows missing etymology: {input_data.rows_missing_etymology}."
    )
    if not settings.output_file.exists():
        return

    audit = validate_output_file(settings.output_file, input_data)
    if not audit.is_exact_match:
        fail(describe_output_audit(settings.output_file, settings.input_file, input_data, audit))
    log(
        f"Validated {audit.total_rows} existing output rows from {settings.output_file}; "
        "the file is a one-to-one match for dictionary.txt."
    )


def prepare_generation_plan(
    settings: Settings,
    input_data: InputData,
    overwrite_output: bool,
    start_line: int,
    limit: int | None,
) -> GenerationPlan:
    if overwrite_output:
        return GenerationPlan(rewrite_output=False, skip_rows=max(0, start_line - 1))

    if settings.output_file.exists():
        if not settings.resume:
            fail(
                f"{settings.output_file} already exists. Use --overwrite-output or enable "
                "resume."
            )

        audit = validate_output_file(settings.output_file, input_data)
        if start_line > 1:
            log(
                "--start-line is ignored while resuming an existing output file; "
                f"continuing from row {audit.total_rows + 1}."
            )

        if audit.is_exact_match or audit.is_append_safe_prefix:
            log(f"Resuming from {audit.total_rows} existing output row(s).")
            return GenerationPlan(rewrite_output=False, skip_rows=audit.total_rows, audit=audit)

        if limit is not None and audit.missing_count > limit:
            fail(
                "--limit is smaller than the number of missing rows required to repair "
                f"{settings.output_file}. Missing rows: {audit.missing_count}."
            )

        log(
            "Repairing existing output before continuing: "
            f"reusing {audit.reusable_count}/{input_data.total_rows} row(s), "
            f"regenerating {audit.missing_count} missing row(s), "
            f"dropping {len(audit.duplicate_rows)} duplicate row(s), "
            f"{len(audit.extra_rows)} extra row(s), "
            f"reordering {len(audit.out_of_order_rows)} row(s), and "
            f"normalizing {len(audit.stale_rows)} row(s)."
        )
        return GenerationPlan(rewrite_output=True, skip_rows=0, audit=audit)

    return GenerationPlan(rewrite_output=False, skip_rows=max(0, start_line - 1))


def build_missing_generation_tasks(
    input_rows: Sequence[InputRow], missing_sequence_indices: Sequence[int]
) -> list[GenerationTask]:
    pinyin_lookup = build_pinyin_lookup(input_rows)
    return [
        GenerationTask(
            sequence_index=input_rows[index].sequence_index,
            line_number=input_rows[index].line_number,
            entry=input_rows[index].entry,
            pinyin_by_character=pinyin_lookup,
        )
        for index in missing_sequence_indices
    ]


def write_reconciled_output(
    output_file: Path,
    input_rows: Sequence[InputRow],
    reusable_rows: dict[int, str],
    generated_rows: dict[int, str],
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = output_file.with_name(output_file.name + ".tmp")
    with temp_file.open("w", encoding="utf-8", newline="\n") as output_handle:
        for input_row in input_rows:
            serialized = generated_rows.get(input_row.sequence_index)
            if serialized is None:
                serialized = reusable_rows.get(input_row.sequence_index)
            if serialized is None:
                fail(
                    "Cannot write reconciled output because input line "
                    f"{input_row.line_number} ({input_row.entry.character}) has no "
                    "reusable or generated row."
                )
            output_handle.write(serialized + "\n")
    temp_file.replace(output_file)


def run_rewrite_generation(
    settings: Settings,
    input_data: InputData,
    audit: OutputAudit,
) -> None:
    tasks = build_missing_generation_tasks(input_data.rows, audit.missing_sequence_indices)
    generated_rows: dict[int, str] = {}

    if tasks:
        log(
            f"Using {len(settings.api_targets)} API target(s): "
            + ", ".join(f"{target.name}={target.model}" for target in settings.api_targets)
        )

    processed_this_run = 0
    with ThreadPoolExecutor(
        max_workers=len(settings.api_targets),
        thread_name_prefix="dictionary-ai",
    ) as executor:
        in_flight: dict[Future[str], tuple[GenerationTask, APITarget]] = {}
        next_submit_index = 0
        first_failure: tuple[int, RuntimeError] | None = None

        def submit_next_task(target: APITarget) -> None:
            nonlocal next_submit_index
            if first_failure is not None or next_submit_index >= len(tasks):
                return
            task = tasks[next_submit_index]
            future = executor.submit(generate_output_row, settings, target, task)
            in_flight[future] = (task, target)
            next_submit_index += 1

        for target in settings.api_targets:
            submit_next_task(target)

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                task, target = in_flight.pop(future)
                try:
                    serialized = future.result()
                except Exception as exc:
                    failure = RuntimeError(
                        f"Generation failed on {target.name} ({target.model}) "
                        f"for input line {task.line_number}: {exc}"
                    )
                    if first_failure is None or task.sequence_index < first_failure[0]:
                        first_failure = (task.sequence_index, failure)
                else:
                    generated_rows[task.sequence_index] = serialized
                    processed_this_run += 1
                    log_progress(
                        processed_this_run=processed_this_run,
                        already_resolved_rows=audit.reusable_count,
                        total_rows=input_data.total_rows,
                        line_number=task.line_number,
                        log_every=settings.log_every,
                    )
                    if first_failure is None:
                        submit_next_task(target)

        if first_failure is not None:
            raise first_failure[1]

    write_reconciled_output(
        settings.output_file,
        input_data.rows,
        audit.reusable_rows,
        generated_rows,
    )
    log(
        f"Wrote {input_data.total_rows} row(s) to {settings.output_file}. "
        f"Reused {audit.reusable_count} existing row(s); "
        f"generated {len(generated_rows)} missing row(s)."
    )


def run_generation(
    settings: Settings, start_line: int, limit: int | None, overwrite_output: bool
) -> None:
    input_data = load_input_data(settings.input_file)
    plan = prepare_generation_plan(
        settings=settings,
        input_data=input_data,
        overwrite_output=overwrite_output,
        start_line=start_line,
        limit=limit,
    )
    if plan.skip_rows > input_data.total_rows:
        fail(
            f"Resume/start offset ({plan.skip_rows}) is beyond the end of {settings.input_file} "
            f"which has {input_data.total_rows} rows."
        )

    if plan.rewrite_output:
        if plan.audit is None:
            fail("Internal error: rewrite mode requires an output audit.")
        run_rewrite_generation(settings, input_data, plan.audit)
        return

    mode = "w" if overwrite_output or not settings.output_file.exists() else "a"
    settings.output_file.parent.mkdir(parents=True, exist_ok=True)
    tasks = build_generation_tasks(input_data.rows, plan.skip_rows, limit)
    if not tasks:
        log(
            f"Wrote 0 row(s) to {settings.output_file}. "
            f"Total input rows: {input_data.total_rows}."
        )
        return

    log(
        f"Using {len(settings.api_targets)} API target(s): "
        + ", ".join(f"{target.name}={target.model}" for target in settings.api_targets)
    )

    processed_this_run = 0
    with settings.output_file.open(
        mode, encoding="utf-8", newline="\n"
    ) as output_handle, ThreadPoolExecutor(
        max_workers=len(settings.api_targets),
        thread_name_prefix="dictionary-ai",
    ) as executor:
        in_flight: dict[Future[str], tuple[GenerationTask, APITarget]] = {}
        buffered_rows: dict[int, tuple[int, str]] = {}
        next_submit_index = 0
        next_write_index = plan.skip_rows
        first_failure: tuple[int, RuntimeError] | None = None

        def submit_next_task(target: APITarget) -> None:
            nonlocal next_submit_index
            if first_failure is not None or next_submit_index >= len(tasks):
                return
            task = tasks[next_submit_index]
            future = executor.submit(generate_output_row, settings, target, task)
            in_flight[future] = (task, target)
            next_submit_index += 1

        for target in settings.api_targets:
            submit_next_task(target)

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                task, target = in_flight.pop(future)
                try:
                    serialized = future.result()
                except Exception as exc:
                    failure = RuntimeError(
                        f"Generation failed on {target.name} ({target.model}) "
                        f"for input line {task.line_number}: {exc}"
                    )
                    if first_failure is None or task.sequence_index < first_failure[0]:
                        first_failure = (task.sequence_index, failure)
                else:
                    buffered_rows[task.sequence_index] = (task.line_number, serialized)
                    if first_failure is None:
                        submit_next_task(target)

            while next_write_index in buffered_rows and (
                first_failure is None or next_write_index < first_failure[0]
            ):
                line_number, serialized = buffered_rows.pop(next_write_index)
                output_handle.write(serialized + "\n")
                output_handle.flush()
                processed_this_run += 1
                log_progress(
                    processed_this_run=processed_this_run,
                    already_resolved_rows=plan.skip_rows,
                    total_rows=input_data.total_rows,
                    line_number=line_number,
                    log_every=settings.log_every,
                )
                next_write_index += 1

            if first_failure is not None and next_write_index == first_failure[0]:
                break

    if first_failure is not None:
        raise first_failure[1]

    log(
        f"Wrote {processed_this_run} row(s) to {settings.output_file}. "
        f"Total input rows: {input_data.total_rows}."
    )


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        fail("--limit must be at least 1")
    if args.start_line < 1:
        fail("--start-line must be at least 1")

    settings = load_settings(Path(args.config))

    if not settings.input_file.exists():
        fail(f"Input file does not exist: {settings.input_file}")

    if args.validate_only:
        run_validation_only(settings)
        return

    run_generation(
        settings=settings,
        start_line=args.start_line,
        limit=args.limit,
        overwrite_output=args.overwrite_output,
    )


if __name__ == "__main__":
    main()
