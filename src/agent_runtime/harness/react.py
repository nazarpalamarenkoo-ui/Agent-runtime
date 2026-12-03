from collections.abc import Mapping, Sequence
import hashlib
import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
_THOUGHT_PREFIX_RE = re.compile(
    r"^(?:Thought|Reasoning|Plan)\s*:\s*(.+?)(?=\n\s*[\{\[`]|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", flags=re.DOTALL)

def extract_thought(text: str | None) -> str | None:
    
    if not text or not text.strip():
        return None
    
    think_match = _THINK_BLOCK_RE.search(text)
    if think_match:
        raw_thought = " ".join(think_match.group(1).strip().split())
        if raw_thought:
            return raw_thought[:500]

    prefix_match = _THOUGHT_PREFIX_RE.search(text.strip())
    if prefix_match:
        raw_thought = " ".join(prefix_match.group(1).strip().split())
        if raw_thought:
            return raw_thought[:500]

    # When model returns both tool_calls and brief explanatory text in content
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned and not cleaned.startswith(("{", "[", "```")):
        single_line = " ".join(cleaned.split())
        return single_line[:500]

    return None

def _find_balanced_json_span(text: str) -> str | None:
    """Finds the first balanced JSON object or array span while ignoring brackets in strings."""
    start_idx = -1
    open_char = ""
    close_char = ""

    for i, ch in enumerate(text):
        if ch == "{":
            start_idx = i
            open_char, close_char = "{", "}"
            break
        if ch == "[":
            start_idx = i
            open_char, close_char = "[", "]"
            break

    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start_idx, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    return text[start_idx : i + 1]

    return None

def extract_json_payload(text: str) -> str:
    """Extracts raw JSON from model output (strips think blocks, code fences, and prose)."""
    if not text:
        return ""

    cleaned = _THINK_BLOCK_RE.sub("", text).strip()

    fenced = _FENCED_JSON_RE.search(cleaned)
    if fenced:
        return fenced.group(1).strip()

    balanced = _find_balanced_json_span(cleaned)
    if balanced is not None:
        return balanced.strip()

    return cleaned


def compute_tool_call_signature(
    tool: str,
    operation: str,
    arguments: Mapping[str, Any],
) -> str:
    """Computes a deterministic SHA-256 signature for tool call repetition detection."""
    canonical_args = json.dumps(
        dict(arguments),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    raw = f"{tool}__{operation}:{canonical_args}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def format_node_state_summary(action_ledger: Sequence[str], max_items: int = 12) -> str | None:
    """Formats a compact summary of actions executed so far in the current node."""
    if not action_ledger:
        return None
    recent = list(action_ledger[-max_items:])
    omitted = len(action_ledger) - len(recent)
    prefix = f"({omitted} earlier actions omitted) " if omitted > 0 else ""
    return prefix + "; ".join(recent)


def build_reflexion_message(
    kind: str,
    error_detail: str,
    *,
    tool_name: str | None = None,
) -> str:
    """Builds a structured self-correction prompt after a tool or schema error."""
    target = f" on tool '{tool_name}'" if tool_name else ""
    return (
        f"ERROR [{kind}]{target}: {error_detail}\n"
        "[Reflexion Self-Correction]: Briefly analyze why this error occurred, "
        "verify required field names and types, and adjust your next action so you do not repeat the same mistake."
    )
    