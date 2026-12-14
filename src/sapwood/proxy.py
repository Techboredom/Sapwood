"""OpenAI-compatible hysteresis sliding-window + BM25 retrieval proxy for vLLM + Sapwood.

Sits in front of ``vllm serve`` so long conversations that exceed vLLM's
``max_model_len`` never fail with HTTP 400, while preserving KV prefix cache
hits in vLLM and Sapwood:

1. **Pass-through below budget**: conversations under ``input_budget`` are
   forwarded byte-for-byte unchanged.
2. **Hysteresis chunk compaction**: when a conversation exceeds
   ``input_budget``, older atomic turns are dropped in a coarse chunk down to
   ``target_fill_ratio * input_budget`` (default 75%), and the cut point is
   remembered per conversation fingerprint. Subsequent turns grow append-only
   from that same cut point with ~100% KV prefix cache hits until the next
   compaction.
3. **Tool-call-safe grouping**: ``assistant(tool_calls)`` messages and their
   immediately following ``role="tool"`` responses are treated as indivisible
   atomic units so chat templates never see orphaned tool messages.
4. **Prefix-preserving BM25 retrieval**: dropped turns are scored against the
   latest user query using Sapwood's Okapi BM25/IDF scorer
   (``sapwood.retrieval.compute_idf`` / ``bm25_score``), and the top matches
   are injected into the final user message so the entire
   ``[system] + kept_history[:-1]`` prefix stays 100% cacheable.

100% Python stdlib — zero third-party runtime dependencies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import logging
import os
import re
import signal
import ssl
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

from .retrieval import bm25_score, compute_idf

log = logging.getLogger("sapwood.proxy")

_WORD_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)

_HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def parse_model_upstreams(raw: str) -> dict[str, str]:
    """Parse ``SAPWOOD_PROXY_UPSTREAMS`` (``model=url,model2=url2`` or JSON object)."""
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("SAPWOOD_PROXY_UPSTREAMS JSON must be an object mapping model -> url")
        out: dict[str, str] = {}
        for k, v in parsed.items():
            model = str(k).strip()
            url = str(v).strip().rstrip("/")
            if not model or not url:
                raise ValueError(f"Invalid model upstream entry: {k!r}={v!r}")
            out[model] = url
        return out
    out = {}
    for entry in text.split(","):
        part = entry.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid SAPWOOD_PROXY_UPSTREAMS entry (expected model=url): {part!r}")
        model, url = part.split("=", 1)
        model = model.strip()
        url = url.strip().rstrip("/")
        if not model or not url:
            raise ValueError(f"Invalid SAPWOOD_PROXY_UPSTREAMS entry: {part!r}")
        out[model] = url
    return out


@dataclass
class ProxyConfig:
    """Runtime settings for :class:`SapwoodProxyServer`."""

    host: str = "0.0.0.0"
    port: int = 8000
    upstream_url: str = "http://vllm-inkling2:8000"
    # Optional per-model upstream routing: {"model-name": "http://host:port"}
    model_upstreams: dict[str, str] = field(default_factory=dict)
    # 0 = auto-discover per model from upstream GET /v1/models
    max_context_tokens: int = 0
    # Fallback context limit if /v1/models does not report max_model_len
    fallback_context_tokens: int = 32768
    reserve_output_tokens: int = 8192
    safety_margin_tokens: int = 256
    target_fill_ratio: float = 0.75
    min_recent_units: int = 4
    rag_top_k: int = 4
    rag_budget_ratio: float = 0.08
    rag_max_chars_per_turn: int = 2400
    # Deterministic middle-truncation for oversized individual messages
    enable_middle_truncation: bool = True
    # 0 = auto (base_input_budget * max_tool_output_ratio)
    max_tool_output_tokens: int = 0
    # Fraction of base input budget allowed for a single role="tool" message (0 disables proactive cap)
    max_tool_output_ratio: float = 0.35
    upstream_timeout: float = 600.0
    tokenize_timeout: float = 15.0
    max_tracked_conversations: int = 4096
    model_cache_ttl_seconds: float = 60.0
    # Guard against oversized request bodies (default 64 MiB; 0 disables)
    max_request_body_bytes: int = 64 * 1024 * 1024
    # Bound concurrent client requests handled simultaneously
    max_connections: int = 256
    # Optional Bearer API key for upstream vLLM (/v1/models, /tokenize)
    upstream_api_key: str | None = None

    def __post_init__(self) -> None:
        if not (0 <= int(self.port) <= 65535):
            raise ValueError(f"port out of range: {self.port!r}")
        if not (0.1 <= float(self.target_fill_ratio) <= 0.98):
            raise ValueError(f"target_fill_ratio must be in [0.1, 0.98], got {self.target_fill_ratio!r}")
        if not (0.0 <= float(self.rag_budget_ratio) <= 0.5):
            raise ValueError(f"rag_budget_ratio must be in [0.0, 0.5], got {self.rag_budget_ratio!r}")
        if not (0.0 <= float(self.max_tool_output_ratio) <= 0.95):
            raise ValueError(
                f"max_tool_output_ratio must be in [0.0, 0.95], got {self.max_tool_output_ratio!r}"
            )
        if int(self.max_tool_output_tokens) < 0:
            raise ValueError("max_tool_output_tokens must be >= 0")
        if int(self.min_recent_units) < 1:
            raise ValueError("min_recent_units must be >= 1")
        if float(self.upstream_timeout) <= 0:
            raise ValueError("upstream_timeout must be > 0")
        if int(self.max_request_body_bytes) < 0:
            raise ValueError("max_request_body_bytes must be >= 0")
        if int(self.max_connections) < 1:
            raise ValueError("max_connections must be >= 1")


# ---------------------------------------------------------------------------
# Message inspection, grouping & token estimation
# ---------------------------------------------------------------------------


def extract_message_text(msg: dict[str, Any]) -> str:
    """Extract plain searchable text from an OpenAI chat message."""
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append(reasoning)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                parts.append(f"{name}({args})")
    return "\n".join(parts)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Conservative local token estimate (~3.2 chars/token + chat framing)."""
    text = extract_message_text(msg)
    # Count non-text content parts (e.g. image_url) conservatively
    extra = 0
    content = msg.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") not in ("text", None):
                extra += 256
    return max(4, int(len(text) / 3.2) + 8 + extra)


def estimate_tools_tokens(tools: Any) -> int:
    if not tools:
        return 0
    try:
        raw = json.dumps(tools, separators=(",", ":"))
        return max(16, int(len(raw) / 3.2) + 32)
    except Exception:
        return 0


def middle_truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Middle-truncate *text* to fit within *max_chars*, preserving head and tail.

    Returns ``(result_text, was_truncated)``.  Snaps cut points to nearby
    newline boundaries when possible so code/log lines stay intact.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False

    if max_chars < 40:
        return text[:max_chars], True

    compact_marker = "\n...[truncated]...\n"
    if max_chars < 180:
        budget = max_chars - len(compact_marker)
        head_len = budget // 2
        tail_len = budget - head_len
        return f"{text[:head_len]}{compact_marker}{text[len(text) - tail_len:]}", True

    # Reserve space for the descriptive marker (exact length verified below)
    est_marker_len = 112
    budget = max(40, max_chars - est_marker_len)
    head_target = budget // 2
    tail_target = budget - head_target

    # Snap head cut back to a nearby newline if one exists in the last 200 chars
    head_end = head_target
    snap_lo = max(head_target // 2, head_target - 200)
    nl_head = text.rfind("\n", snap_lo, head_target)
    if nl_head != -1:
        head_end = nl_head

    # Snap tail cut forward to a nearby newline if one exists in the next 200 chars
    tail_start = len(text) - tail_target
    snap_hi = min(len(text) - (tail_target // 2), tail_start + 200)
    nl_tail = text.find("\n", tail_start, snap_hi)
    if nl_tail != -1:
        tail_start = nl_tail + 1

    omitted = tail_start - head_end
    if omitted <= 0:
        return text, False

    marker = (
        f"\n\n... [Sapwood truncated {omitted:,} middle chars "
        f"(~{max(1, int(omitted / 3.2)):,} tokens) to fit context window] ...\n\n"
    )
    out = f"{text[:head_end]}{marker}{text[tail_start:]}"
    if len(out) > max_chars:
        # Trim slightly from head_end so output strictly obeys max_chars
        excess = len(out) - max_chars
        head_end = max(16, head_end - excess)
        omitted = max(1, tail_start - head_end)
        marker = (
            f"\n\n... [Sapwood truncated {omitted:,} middle chars "
            f"(~{max(1, int(omitted / 3.2)):,} tokens) to fit context window] ...\n\n"
        )
        out = f"{text[:head_end]}{marker}{text[tail_start:]}"
        if len(out) > max_chars:
            out = out[:max_chars]
    return out, True


def middle_truncate_message(
    msg: dict[str, Any],
    max_chars: int,
) -> tuple[dict[str, Any], bool]:
    """Return a copy of *msg* whose text content is middle-truncated to *max_chars*.

    Never mutates *msg* in place. Supports both plain string ``content`` and
    multimodal list ``content`` (preserving non-text items such as images).
    """
    if max_chars <= 0:
        return msg, False
    content = msg.get("content")
    if isinstance(content, str):
        new_text, changed = middle_truncate_text(content, max_chars)
        if not changed:
            return msg, False
        copied = copy.deepcopy(msg)
        copied["content"] = new_text
        return copied, True

    if isinstance(content, list):
        text_indices = [
            i
            for i, item in enumerate(content)
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        if not text_indices:
            return msg, False
        total_len = sum(len(content[i]["text"]) for i in text_indices)
        if total_len <= max_chars:
            return msg, False

        copied = copy.deepcopy(msg)
        new_content = copied["content"]
        changed_any = False
        remaining_budget = max_chars
        remaining_len = total_len
        for pos, idx in enumerate(text_indices):
            txt = new_content[idx]["text"]
            if pos == len(text_indices) - 1:
                share = max(32, remaining_budget)
            else:
                share = max(32, int(remaining_budget * (len(txt) / max(1, remaining_len))))
            remaining_len -= len(txt)
            if len(txt) > share:
                trunc_txt, changed = middle_truncate_text(txt, share)
                if changed:
                    new_content[idx]["text"] = trunc_txt
                    changed_any = True
                remaining_budget = max(32, remaining_budget - len(new_content[idx]["text"]))
            else:
                remaining_budget = max(32, remaining_budget - len(txt))
        return (copied, True) if changed_any else (msg, False)

    return msg, False


def _message_text_len(msg: dict[str, Any]) -> int:
    content = msg.get("content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(
            len(item["text"])
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return 0


def split_pinned_and_units(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split *messages* into leading pinned system/developer messages and
    indivisible conversation units (keeping assistant tool_calls paired with
    their following ``role="tool"`` messages).
    """
    pinned: list[dict[str, Any]] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") in ("system", "developer"):
        pinned.append(messages[idx])
        idx += 1

    units: list[list[dict[str, Any]]] = []
    while idx < len(messages):
        msg = messages[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            idx += 1
            while idx < len(messages) and messages[idx].get("role") == "tool":
                group.append(messages[idx])
                idx += 1
            units.append(group)
        else:
            units.append([msg])
            idx += 1
    return pinned, units


def _word_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _unit_text(unit: list[dict[str, Any]], *, max_chars: int = 0) -> str:
    lines: list[str] = []
    for m in unit:
        role = str(m.get("role", "unknown"))
        txt = extract_message_text(m).strip()
        if not txt:
            continue
        lines.append(f"{role}: {txt}")
    joined = "\n".join(lines)
    if max_chars > 0 and len(joined) > max_chars:
        return joined[: max_chars - 3].rstrip() + "..."
    return joined


def _unit_fingerprint(unit: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(_unit_text(unit, max_chars=2048).encode("utf-8"))
    return h.hexdigest()[:16]


def _conversation_fingerprint(
    model: str,
    pinned: list[dict[str, Any]],
    units: list[list[dict[str, Any]]],
    session_id: str | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    if session_id:
        h.update(session_id.encode("utf-8"))
        h.update(b"\x00")
    for m in pinned:
        h.update(str(m.get("role", "")).encode("utf-8"))
        h.update(b":")
        h.update(extract_message_text(m).encode("utf-8"))
        h.update(b"\x00")
    if units:
        h.update(_unit_text(units[0], max_chars=2048).encode("utf-8"))
    return h.hexdigest()[:32]


# ---------------------------------------------------------------------------
# BM25 retrieval over dropped turns (reusing sapwood.retrieval)
# ---------------------------------------------------------------------------


def _extract_focused_snippet(
    full_text: str,
    query_words: list[str],
    idf: dict[str, float],
    max_chars: int,
) -> str:
    """Extract a *max_chars* snippet from *full_text*, centered around the
    highest-IDF matched query term if it occurs deep inside a long message.
    """
    if max_chars <= 0 or len(full_text) <= max_chars:
        return full_text

    lowered = full_text.lower()
    ranked_terms = sorted(set(query_words), key=lambda w: idf.get(w, 0.0), reverse=True)
    match_pos = -1
    for term in ranked_terms:
        pos = lowered.find(term)
        if pos != -1:
            match_pos = pos
            break

    if match_pos > max_chars // 2:
        half = max(32, (max_chars - 10) // 2)
        start = max(0, match_pos - half)
        end = min(len(full_text), start + max_chars - 10)
        start = max(0, end - (max_chars - 10))
        if start > 0:
            nl = full_text.find("\n", start, min(match_pos, start + 120))
            if nl != -1:
                start = nl + 1
        if end < len(full_text):
            nl = full_text.rfind("\n", max(match_pos, end - 120), end)
            if nl != -1:
                end = nl
        prefix = "...\n" if start > 0 else ""
        suffix = "\n..." if end < len(full_text) else ""
        return f"{prefix}{full_text[start:end].strip()}{suffix}"

    snip, _ = middle_truncate_text(full_text, max_chars)
    return snip


def retrieve_dropped_units(
    dropped_units: list[list[dict[str, Any]]],
    query_text: str,
    *,
    top_k: int = 4,
    token_budget: int = 2048,
    max_chars_per_turn: int = 2400,
) -> list[tuple[int, str]]:
    """Score *dropped_units* with Okapi BM25/IDF over their full text and
    return up to *top_k* relevant focused snippets within *token_budget*,
    ordered chronologically.
    """
    if not dropped_units or top_k <= 0 or token_budget <= 32:
        return []
    query_words = _word_tokens(query_text)
    if not query_words:
        return []

    docs: list[dict[str, Any]] = []
    full_texts: list[str] = []
    for idx, unit in enumerate(dropped_units):
        # Index full text (capped at 200K chars/unit for safety) so keywords
        # deep inside long tool outputs remain discoverable by BM25.
        full = _unit_text(unit, max_chars=200_000)
        full_texts.append(full)
        docs.append({"idx": idx, "tokens": _word_tokens(full)})

    lengths = [len(d["tokens"]) for d in docs]
    avg_dl = (sum(lengths) / len(lengths)) if lengths else 0.0
    if avg_dl <= 0:
        return []

    idf = compute_idf(docs)
    scored: list[tuple[float, int]] = []
    for d in docs:
        toks = d["tokens"]
        if not toks:
            continue
        score = bm25_score(toks, query_words, idf, avg_dl)
        if score > 0.0:
            scored.append((score, d["idx"]))

    if not scored:
        return []

    scored.sort(key=lambda pair: (-pair[0], -pair[1]))
    chosen_snippets: dict[int, str] = {}
    used_tokens = 24  # wrapper framing
    for _, idx in scored:
        if len(chosen_snippets) >= top_k:
            break
        full = full_texts[idx]
        if not full:
            continue
        snip = _extract_focused_snippet(full, query_words, idf, max_chars_per_turn)
        est = max(8, int(len(snip) / 3.2) + 6)
        if used_tokens + est > token_budget:
            if not chosen_snippets:
                avail_chars = max(80, int((token_budget - used_tokens - 16) * 3.0))
                chosen_snippets[idx] = _extract_focused_snippet(
                    full, query_words, idf, avail_chars
                )
            continue
        used_tokens += est
        chosen_snippets[idx] = snip

    return [(idx, chosen_snippets[idx]) for idx in sorted(chosen_snippets)]


def _inject_rag_into_last_user(
    messages: list[dict[str, Any]],
    retrieved: list[tuple[int, str]],
    dropped_count: int,
) -> list[dict[str, Any]]:
    """Inject BM25-retrieved dropped turns into the final ``user`` message.

    Placing retrieved context inside the final user message preserves 100% of
    the preceding ``[system] + kept_history[:-1]`` KV prefix cache and stays
    compatible with strict chat templates that forbid mid-conversation system
    messages or consecutive user messages.
    """
    if not retrieved or not messages:
        return messages
    if messages[-1].get("role") != "user":
        return messages

    lines = [
        f"[Earlier conversation context retrieved by Sapwood ({len(retrieved)} of {dropped_count} omitted turns)]"
    ]
    for orig_idx, snippet in retrieved:
        lines.append(f"--- Turn #{orig_idx + 1} ---\n{snippet}")
    lines.append("[End earlier conversation context]\n")
    prefix_block = "\n".join(lines)

    out = list(messages)
    last = copy.deepcopy(out[-1])
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = f"{prefix_block}\n{content}"
    elif isinstance(content, list):
        last["content"] = [{"type": "text", "text": prefix_block}] + list(content)
    else:
        last["content"] = prefix_block
    out[-1] = last
    return out


# ---------------------------------------------------------------------------
# Hysteresis Window Manager
# ---------------------------------------------------------------------------


@dataclass
class WindowResult:
    messages: list[dict[str, Any]]
    window_applied: bool
    dropped_units: int
    retrieved_units: int
    input_tokens: int
    context_limit: int
    input_budget: int
    cut_index: int
    truncated_messages: int = 0


class ConversationWindowManager:
    """Thread-safe hysteresis sliding-window + BM25 retrieval planner."""

    def __init__(self, config: ProxyConfig):
        self.config = config
        self._lock = threading.Lock()
        # conversation_fingerprint -> (cut_index, cut_unit_fingerprint)
        self._cuts: OrderedDict[str, tuple[int, str]] = OrderedDict()

    def _get_cut(self, key: str) -> tuple[int, str]:
        with self._lock:
            val = self._cuts.get(key, (0, ""))
            if key in self._cuts:
                self._cuts.move_to_end(key)
            return val

    def _set_cut(self, key: str, cut: int, unit_hash: str = "") -> None:
        with self._lock:
            if cut <= 0:
                self._cuts.pop(key, None)
                return
            self._cuts[key] = (cut, unit_hash)
            self._cuts.move_to_end(key)
            while len(self._cuts) > self.config.max_tracked_conversations:
                self._cuts.popitem(last=False)

    def _deterministic_tool_cap_chars(self, context_limit: int) -> int:
        """Return a session-stable character cap for individual ``role="tool"``
        messages so identical tool outputs truncate identically across turns
        (preserving KV prefix cache hits).
        """
        if not self.config.enable_middle_truncation:
            return 0
        if self.config.max_tool_output_tokens > 0:
            cap_tokens = int(self.config.max_tool_output_tokens)
        elif self.config.max_tool_output_ratio > 0.0:
            max_reserve = max(64, int(context_limit * 0.75))
            base_reserve = min(int(self.config.reserve_output_tokens), max_reserve)
            base_input_budget = max(
                128,
                context_limit - base_reserve - int(self.config.safety_margin_tokens),
            )
            cap_tokens = max(256, int(base_input_budget * float(self.config.max_tool_output_ratio)))
        else:
            return 0
        return max(512, int(cap_tokens * 3.2))

    def apply(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        context_limit: int,
        tools: Any = None,
        requested_max_tokens: int | None = None,
        tokenize_fn: Callable[[list[dict[str, Any]]], int | None] | None = None,
        session_id: str | None = None,
    ) -> WindowResult:
        """Fit *messages* within *context_limit* using hysteresis + BM25 RAG
        and deterministic middle-truncation for oversized messages.
        """
        if not messages or context_limit <= 0:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=0,
                context_limit=context_limit,
                input_budget=context_limit,
                cut_index=0,
                truncated_messages=0,
            )

        reserve = max(
            int(self.config.reserve_output_tokens),
            int(requested_max_tokens or 0),
        )
        # Never let output reserve starve input below 25% of context_limit
        max_reserve = max(64, int(context_limit * 0.75))
        reserve = min(reserve, max_reserve)
        input_budget = max(128, context_limit - reserve - int(self.config.safety_margin_tokens))

        pinned, orig_units = split_pinned_and_units(messages)
        if not orig_units:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=sum(estimate_message_tokens(m) for m in pinned),
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
                truncated_messages=0,
            )

        conv_key = _conversation_fingerprint(model, pinned, orig_units, session_id=session_id)
        saved_cut, saved_cut_hash = self._get_cut(conv_key)
        # Validate that the saved cut still points to the same conversation unit
        # (protects against history rewinds and fingerprint collisions on short openers).
        if saved_cut >= len(orig_units) or (
            saved_cut > 0 and saved_cut_hash and _unit_fingerprint(orig_units[saved_cut]) != saved_cut_hash
        ):
            saved_cut = 0
            self._set_cut(conv_key, 0)

        # Layer 1: Deterministic middle-truncation for oversized role="tool"
        # messages (runs before fast-path so the same tool message always
        # serializes byte-identically on every turn -> KV prefix cache safe).
        # Full orig_units are retained for BM25 retrieval over dropped turns.
        tool_cap_chars = self._deterministic_tool_cap_chars(context_limit)
        units: list[list[dict[str, Any]]] = []
        truncated_positions: set[tuple[int, int]] = set()
        for u_idx, unit in enumerate(orig_units):
            if u_idx < saved_cut or tool_cap_chars <= 0:
                units.append(unit)
                continue
            new_unit: list[dict[str, Any]] | None = None
            for m_idx, msg in enumerate(unit):
                if msg.get("role") == "tool" and _message_text_len(msg) > tool_cap_chars:
                    trunc_msg, changed = middle_truncate_message(msg, tool_cap_chars)
                    if changed:
                        if new_unit is None:
                            new_unit = list(unit)
                        new_unit[m_idx] = trunc_msg
                        truncated_positions.add((u_idx, m_idx))
            units.append(new_unit if new_unit is not None else unit)

        tools_est = estimate_tools_tokens(tools)
        pinned_est = sum(estimate_message_tokens(m) for m in pinned)
        unit_ests = [sum(estimate_message_tokens(m) for m in u) for u in units]
        full_est = tools_est + pinned_est + sum(unit_ests)

        def flatten(start_cut: int) -> list[dict[str, Any]]:
            out = list(pinned)
            for u in units[start_cut:]:
                out.extend(u)
            return out

        def kept_truncated_count(start_cut: int) -> int:
            return sum(1 for u_idx, _ in truncated_positions if u_idx >= start_cut)

        # Fast path: no prior compaction and well under budget -> skip /tokenize
        if saved_cut == 0 and full_est < int(input_budget * 0.65):
            trunc_kept = kept_truncated_count(0)
            return WindowResult(
                messages=flatten(0) if trunc_kept > 0 else messages,
                window_applied=trunc_kept > 0,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=full_est,
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
                truncated_messages=trunc_kept,
            )

        def measure(msgs: list[dict[str, Any]], est: int) -> tuple[int, float]:
            if tokenize_fn is not None:
                exact = tokenize_fn(msgs)
                if exact is not None and exact > 0:
                    scale = exact / max(1, est)
                    return exact, scale
            return est, 1.0

        # Check current window starting at saved_cut
        current_msgs = flatten(saved_cut)
        current_est = tools_est + pinned_est + sum(unit_ests[saved_cut:])
        current_tokens, scale = measure(current_msgs, current_est)

        cut = saved_cut
        rag_budget = (
            int(input_budget * self.config.rag_budget_ratio)
            if self.config.rag_top_k > 0
            else 0
        )
        # Keep headroom for BM25 retrieved context when already compacted
        effective_high_water = input_budget - (rag_budget if cut > 0 else 0)

        if current_tokens > effective_high_water:
            # Compact in a coarse chunk down to target_fill_ratio
            target_tokens = max(
                128,
                int(input_budget * self.config.target_fill_ratio) - rag_budget,
            )
            max_cut = max(0, len(units) - self.config.min_recent_units)
            kept_est = sum(unit_ests[cut:])
            base_tokens = (tools_est + pinned_est) * scale
            new_cut = cut
            while new_cut < max_cut and (base_tokens + kept_est * scale) > target_tokens:
                kept_est -= unit_ests[new_cut]
                new_cut += 1

            # If still above hard input_budget even at min_recent_units, allow
            # shrinking down to keeping just the final unit.
            while new_cut < len(units) - 1 and (base_tokens + kept_est * scale) > effective_high_water:
                kept_est -= unit_ests[new_cut]
                new_cut += 1

            cut = new_cut
            self._set_cut(conv_key, cut, _unit_fingerprint(orig_units[cut]) if cut > 0 else "")
            current_msgs = flatten(cut)
            current_est = tools_est + pinned_est + sum(unit_ests[cut:])
            current_tokens, scale = measure(current_msgs, current_est)

            # Final exact guard: if /tokenize says we're still over input_budget,
            # trim additional units one at a time until we fit.
            while cut < len(units) - 1 and current_tokens > input_budget:
                cut += 1
                self._set_cut(conv_key, cut, _unit_fingerprint(orig_units[cut]))
                current_msgs = flatten(cut)
                current_est = tools_est + pinned_est + sum(unit_ests[cut:])
                current_tokens, scale = measure(current_msgs, current_est)

        # Layer 2: Emergency single-unit overflow guard.
        # If even the final single unit (e.g. a batch of large parallel tool
        # results or one giant user paste) exceeds input_budget on its own,
        # middle-truncate its largest messages until it fits so vLLM never 400s.
        if self.config.enable_middle_truncation and current_tokens > input_budget:
            last_u_idx = len(units) - 1
            final_unit = list(units[last_u_idx])
            for _ in range(6):
                if current_tokens <= input_budget:
                    break
                fixed_tokens = int((tools_est + pinned_est) * scale)
                avail_unit_tokens = max(64, input_budget - fixed_tokens)
                # Prefer shrinking role="tool" messages first; fall back to all
                # messages in the final unit if tool text isn't enough.
                tool_indices = [
                    i
                    for i, m in enumerate(final_unit)
                    if m.get("role") == "tool" and _message_text_len(m) > 256
                ]
                non_tool_est = sum(
                    estimate_message_tokens(m)
                    for i, m in enumerate(final_unit)
                    if i not in tool_indices
                )
                if tool_indices and (non_tool_est * scale) < (avail_unit_tokens * 0.85):
                    target_indices = tool_indices
                    target_tokens_pool = max(
                        64, int((avail_unit_tokens - non_tool_est * scale) * 0.90)
                    )
                else:
                    target_indices = [
                        i for i, m in enumerate(final_unit) if _message_text_len(m) > 128
                    ]
                    target_tokens_pool = max(64, int(avail_unit_tokens * 0.90))

                if not target_indices:
                    break

                total_chars = sum(_message_text_len(final_unit[i]) for i in target_indices)
                if total_chars <= 0:
                    break
                # Convert token pool to character pool using calibrated scale
                chars_per_tok = 3.2 / max(0.25, scale)
                total_target_chars = max(128, int(target_tokens_pool * chars_per_tok))
                if total_target_chars >= total_chars:
                    # Tokenizer is denser than expected; shrink by ratio of budget/current
                    shrink = max(0.25, (input_budget / max(1, current_tokens)) * 0.85)
                    total_target_chars = max(128, int(total_chars * shrink))

                changed_round = False
                for m_idx in target_indices:
                    msg_len = _message_text_len(final_unit[m_idx])
                    share = max(128, int(total_target_chars * (msg_len / total_chars)))
                    if msg_len > share:
                        trunc_msg, changed = middle_truncate_message(final_unit[m_idx], share)
                        if changed:
                            final_unit[m_idx] = trunc_msg
                            truncated_positions.add((last_u_idx, m_idx))
                            changed_round = True
                if not changed_round:
                    break

                units[last_u_idx] = final_unit
                unit_ests[last_u_idx] = sum(estimate_message_tokens(m) for m in final_unit)
                current_msgs = flatten(cut)
                current_est = tools_est + pinned_est + sum(unit_ests[cut:])
                current_tokens, scale = measure(current_msgs, current_est)

        trunc_kept = kept_truncated_count(cut)
        if cut == 0 and trunc_kept == 0:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=current_tokens,
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
                truncated_messages=0,
            )

        # BM25 retrieval over dropped orig_units[0:cut], injected into the final
        # user message so [pinned] + units[cut:-1] stays 100% KV-prefix-cacheable.
        retrieved: list[tuple[int, str]] = []
        final_msgs = current_msgs
        if cut > 0 and self.config.rag_top_k > 0 and final_msgs and final_msgs[-1].get("role") == "user":
            avail_for_rag = min(rag_budget, max(0, input_budget - current_tokens))
            if avail_for_rag > 48:
                query_text = extract_message_text(final_msgs[-1])
                retrieved = retrieve_dropped_units(
                    orig_units[:cut],
                    query_text,
                    top_k=self.config.rag_top_k,
                    token_budget=avail_for_rag,
                    max_chars_per_turn=self.config.rag_max_chars_per_turn,
                )
                if retrieved:
                    candidate_msgs = _inject_rag_into_last_user(final_msgs, retrieved, cut)
                    rag_est = sum(estimate_message_tokens(m) for m in candidate_msgs) + tools_est
                    cand_tokens, _ = measure(candidate_msgs, rag_est)
                    if cand_tokens <= input_budget:
                        final_msgs = candidate_msgs
                        current_tokens = cand_tokens
                    else:
                        retrieved = []

        return WindowResult(
            messages=final_msgs,
            window_applied=True,
            dropped_units=cut,
            retrieved_units=len(retrieved),
            input_tokens=current_tokens,
            context_limit=context_limit,
            input_budget=input_budget,
            cut_index=cut,
            truncated_messages=trunc_kept,
        )


# ---------------------------------------------------------------------------
# Upstream vLLM HTTP client helpers
# ---------------------------------------------------------------------------


class _RequestTooLargeError(Exception):
    """Raised when an incoming HTTP request body exceeds max_request_body_bytes."""


class UpstreamClient:
    """Thin stdlib HTTP(S) helper for vLLM ``/v1/models``, ``/tokenize``, and
    streaming pass-through requests."""

    def __init__(self, config: ProxyConfig, upstream_url: str | None = None):
        self.config = config
        target_url = (upstream_url or config.upstream_url).rstrip("/")
        parsed = urlparse(target_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid upstream_url: {target_url!r}")
        self.upstream_url = target_url
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self._model_lock = threading.Lock()
        self._model_limits: dict[str, int] = {}
        self._model_fetched_at: float = 0.0

    def _auth_headers(self, auth_header: str | None = None) -> dict[str, str]:
        if auth_header:
            return {"Authorization": auth_header}
        if self.config.upstream_api_key:
            return {"Authorization": f"Bearer {self.config.upstream_api_key}"}
        return {}

    def has_cached_model(self, model: str) -> bool:
        with self._model_lock:
            return model in self._model_limits

    def fetch_models(self, *, auth_header: str | None = None) -> list[dict[str, Any]] | None:
        """Fetch ``GET /v1/models`` from this upstream and refresh its limit cache."""
        conn = None
        try:
            conn = self.open_connection(timeout=self.config.tokenize_timeout)
            conn.request(
                "GET",
                self._full_path("/v1/models"),
                headers=self._auth_headers(auth_header),
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            data = json.loads(body.decode("utf-8"))
            items = data.get("data", []) or []
            limits: dict[str, int] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                mid = item.get("id")
                mlen = item.get("max_model_len")
                if mid and isinstance(mlen, int) and mlen > 0:
                    limits[str(mid)] = mlen
            if limits:
                with self._model_lock:
                    self._model_limits = limits
                    self._model_fetched_at = time.monotonic()
            return [item for item in items if isinstance(item, dict)]
        except Exception as e:
            log.debug("failed to query upstream %s /v1/models: %s", self.upstream_url, e)
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def open_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = timeout if timeout is not None else self.config.upstream_timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=t,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _full_path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_path}{path}" if self.base_path else path

    def get_context_limit(self, model: str, *, auth_header: str | None = None) -> int:
        if self.config.max_context_tokens > 0:
            return int(self.config.max_context_tokens)
        now = time.monotonic()
        with self._model_lock:
            if (now - self._model_fetched_at) < self.config.model_cache_ttl_seconds:
                if model in self._model_limits:
                    return self._model_limits[model]
                if self._model_limits:
                    return next(iter(self._model_limits.values()))

        # Refresh from upstream GET /v1/models
        conn = None
        try:
            conn = self.open_connection(timeout=self.config.tokenize_timeout)
            conn.request(
                "GET",
                self._full_path("/v1/models"),
                headers=self._auth_headers(auth_header),
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                data = json.loads(body.decode("utf-8"))
                limits: dict[str, int] = {}
                for item in data.get("data", []) or []:
                    mid = item.get("id")
                    mlen = item.get("max_model_len")
                    if mid and isinstance(mlen, int) and mlen > 0:
                        limits[str(mid)] = mlen
                if limits:
                    with self._model_lock:
                        self._model_limits = limits
                        self._model_fetched_at = time.monotonic()
                    if model in limits:
                        return limits[model]
                    return next(iter(limits.values()))
        except Exception as e:
            log.debug("failed to query upstream /v1/models: %s", e)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return int(self.config.fallback_context_tokens)

    def tokenize_messages(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        *,
        auth_header: str | None = None,
    ) -> int | None:
        """Query vLLM's ``POST /tokenize`` endpoint for an exact token count."""
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
        }
        headers.update(self._auth_headers(auth_header))
        conn = None
        try:
            conn = self.open_connection(timeout=self.config.tokenize_timeout)
            conn.request(
                "POST",
                self._full_path("/tokenize"),
                body=raw,
                headers=headers,
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            data = json.loads(body.decode("utf-8"))
            count = data.get("count")
            if isinstance(count, int) and count > 0:
                return count
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
            return None
        except Exception as e:
            log.debug("upstream /tokenize unavailable, using local estimate: %s", e)
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Threading HTTP Proxy Server
# ---------------------------------------------------------------------------


class SapwoodProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, config: ProxyConfig):
        self.config = config
        self.upstream = UpstreamClient(config, config.upstream_url)
        by_url: dict[str, UpstreamClient] = {self.upstream.upstream_url: self.upstream}
        self.upstreams_by_model: dict[str, UpstreamClient] = {}
        for model_name, url in config.model_upstreams.items():
            norm_url = url.rstrip("/")
            client = by_url.get(norm_url)
            if client is None:
                client = UpstreamClient(config, norm_url)
                by_url[norm_url] = client
            self.upstreams_by_model[model_name] = client
        self.all_upstreams: list[UpstreamClient] = list(by_url.values())
        self.window_manager = ConversationWindowManager(config)
        self._conn_sem = threading.Semaphore(int(config.max_connections))
        super().__init__((config.host, config.port), _ProxyRequestHandler)

    def resolve_upstream(self, model: str | None) -> UpstreamClient:
        """Select the upstream client for *model*, falling back to default."""
        if model:
            direct = self.upstreams_by_model.get(model)
            if direct is not None:
                return direct
            for client in self.all_upstreams:
                if client.has_cached_model(model):
                    return client
        return self.upstream

    def aggregate_models(self, *, auth_header: str | None = None) -> tuple[int, dict[str, Any]]:
        """Aggregate ``GET /v1/models`` across all configured upstreams."""
        combined: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        succeeded = 0
        for client in self.all_upstreams:
            items = client.fetch_models(auth_header=auth_header)
            if items is None:
                continue
            succeeded += 1
            for item in items:
                mid = str(item.get("id") or "")
                if mid and mid in seen_ids:
                    continue
                if mid:
                    seen_ids.add(mid)
                combined.append(item)
        if succeeded == 0:
            return 502, {
                "error": {
                    "message": "all upstream vLLM servers failed /v1/models",
                    "type": "bad_gateway",
                }
            }
        return 200, {"object": "list", "data": combined}

    def server_bind(self) -> None:
        # Skip HTTPServer's socket.getfqdn(host) reverse-DNS lookup which can
        # stall startup on macOS and inside Kubernetes pods.
        import socketserver

        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class _ProxyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: SapwoodProxyServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_request_body(self) -> bytes:
        max_bytes = int(self.server.config.max_request_body_bytes)
        cl = self.headers.get("Content-Length")
        if cl is not None:
            try:
                length = int(cl)
            except ValueError:
                return b""
            if max_bytes > 0 and length > max_bytes:
                raise _RequestTooLargeError(
                    f"request body too large ({length} > {max_bytes} bytes)"
                )
            return self.rfile.read(max(0, length))
        if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size_str = line.split(b";", 1)[0].strip()
                if not size_str:
                    break
                try:
                    size = int(size_str, 16)
                except ValueError:
                    break
                if size == 0:
                    self.rfile.readline()
                    break
                if max_bytes > 0 and total + size > max_bytes:
                    raise _RequestTooLargeError(
                        f"chunked request body exceeds {max_bytes} bytes"
                    )
                chunks.append(self.rfile.read(size))
                total += size
                self.rfile.readline()
            return b"".join(chunks)
        return b""

    def _handle_proxy(self, method: str) -> None:
        # Local proxy liveness probe (always bypasses concurrency cap)
        if method == "GET" and self.path == "/healthz":
            health: dict[str, Any] = {"status": "ok", "upstream": self.server.config.upstream_url}
            if self.server.config.model_upstreams:
                health["upstreams"] = dict(self.server.config.model_upstreams)
            self._send_json(200, health)
            return

        if not self.server._conn_sem.acquire(blocking=False):
            self._send_json(
                503,
                {"error": {"message": "proxy concurrency limit reached", "type": "service_unavailable"}},
            )
            return
        try:
            self._handle_proxy_inner(method)
        finally:
            self.server._conn_sem.release()

    def _handle_proxy_inner(self, method: str) -> None:
        path_only = self.path.split("?", 1)[0]
        auth_header = self.headers.get("Authorization")

        # Aggregate /v1/models when routing across multiple distinct upstreams
        if method == "GET" and path_only == "/v1/models" and len(self.server.all_upstreams) > 1:
            status, payload_obj = self.server.aggregate_models(auth_header=auth_header)
            self._send_json(status, payload_obj)
            return

        try:
            body = self._read_request_body() if method in ("POST", "PUT", "PATCH") else b""
        except _RequestTooLargeError as e:
            self._send_json(413, {"error": {"message": str(e), "type": "request_too_large"}})
            return

        extra_resp_headers: dict[str, str] = {}

        # Parse JSON body once for both model routing and chat windowing
        parsed_body: dict[str, Any] | None = None
        req_model: str | None = None
        if body:
            try:
                decoded = json.loads(body.decode("utf-8"))
                if isinstance(decoded, dict):
                    parsed_body = decoded
                    if decoded.get("model"):
                        req_model = str(decoded["model"])
            except Exception:
                pass
        upstream = self.server.resolve_upstream(req_model)

        # Intercept /v1/chat/completions to apply hysteresis sliding window + BM25 RAG
        if method == "POST" and path_only == "/v1/chat/completions" and parsed_body is not None:
            session_id = self.headers.get("X-Sapwood-Session-Id") or None
            body, extra_resp_headers = self._maybe_window_chat_request(
                body,
                upstream,
                parsed_body=parsed_body,
                auth_header=auth_header,
                session_id=session_id,
            )

        # Forward to upstream vLLM
        fwd_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in _HOP_BY_HOP or kl in ("host", "content-length"):
                continue
            fwd_headers[k] = v
        if body or method in ("POST", "PUT", "PATCH"):
            fwd_headers["Content-Length"] = str(len(body))

        conn = None
        try:
            conn = upstream.open_connection()
            conn.request(
                method,
                upstream._full_path(self.path),
                body=body if body else None,
                headers=fwd_headers,
            )
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type") or ""
            content_length = resp.getheader("Content-Length")
            no_body = method == "HEAD" or resp.status in (204, 304)
            is_streaming = (not no_body) and (
                "text/event-stream" in content_type.lower()
                or content_length is None
            )

            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in _HOP_BY_HOP:
                    continue
                if is_streaming and kl == "content-length":
                    continue
                self.send_header(k, v)
            for k, v in extra_resp_headers.items():
                self.send_header(k, v)

            if is_streaming:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(8192) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            elif no_body:
                resp.read()
                self.end_headers()
            else:
                data = resp.read()
                self.end_headers()
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-stream
            pass
        except Exception as e:
            log.warning("upstream request %s %s failed: %s", method, self.path, e)
            try:
                self._send_json(502, {"error": {"message": f"upstream vLLM error: {e}", "type": "bad_gateway"}})
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _maybe_window_chat_request(
        self,
        body: bytes,
        upstream: UpstreamClient | None = None,
        *,
        parsed_body: dict[str, Any] | None = None,
        auth_header: str | None = None,
        session_id: str | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        if parsed_body is not None:
            payload = parsed_body
        else:
            try:
                decoded = json.loads(body.decode("utf-8"))
            except Exception:
                return body, {}
            if not isinstance(decoded, dict):
                return body, {}
            payload = decoded
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return body, {}

        model = str(payload.get("model") or "")
        target_upstream = upstream if upstream is not None else self.server.resolve_upstream(model)
        tools = payload.get("tools")
        req_max_tokens = payload.get("max_completion_tokens")
        if req_max_tokens is None:
            req_max_tokens = payload.get("max_tokens")
        try:
            req_max_tokens_int = int(req_max_tokens) if req_max_tokens is not None else None
        except (TypeError, ValueError):
            req_max_tokens_int = None

        context_limit = target_upstream.get_context_limit(model, auth_header=auth_header)

        def _tok(msgs: list[dict[str, Any]]) -> int | None:
            return target_upstream.tokenize_messages(
                model, msgs, tools=tools, auth_header=auth_header
            )

        result = self.server.window_manager.apply(
            model=model,
            messages=messages,
            context_limit=context_limit,
            tools=tools,
            requested_max_tokens=req_max_tokens_int,
            tokenize_fn=_tok,
            session_id=session_id,
        )

        headers = {
            "X-Sapwood-Window-Applied": "true" if result.window_applied else "false",
            "X-Sapwood-Messages-Dropped": str(result.dropped_units),
            "X-Sapwood-Retrieved-Turns": str(result.retrieved_units),
            "X-Sapwood-Messages-Truncated": str(result.truncated_messages),
            "X-Sapwood-Input-Tokens": str(result.input_tokens),
            "X-Sapwood-Context-Limit": str(result.context_limit),
        }

        if not result.window_applied:
            return body, headers

        payload["messages"] = result.messages
        # Clamp max_tokens / max_completion_tokens if needed so prompt + max_tokens <= context_limit
        avail_out = max(16, result.context_limit - result.input_tokens - 16)
        if req_max_tokens_int is not None and req_max_tokens_int > avail_out:
            if "max_completion_tokens" in payload and payload["max_completion_tokens"] is not None:
                payload["max_completion_tokens"] = avail_out
            if "max_tokens" in payload and payload["max_tokens"] is not None:
                payload["max_tokens"] = avail_out

        log.info(
            "windowed chat request model=%s cut=%d retrieved=%d truncated=%d tokens=%d/%d",
            model, result.dropped_units, result.retrieved_units,
            result.truncated_messages, result.input_tokens, result.context_limit,
        )
        return json.dumps(payload, separators=(",", ":")).encode("utf-8"), headers

    def do_GET(self) -> None:
        self._handle_proxy("GET")

    def do_POST(self) -> None:
        self._handle_proxy("POST")

    def do_PUT(self) -> None:
        self._handle_proxy("PUT")

    def do_DELETE(self) -> None:
        self._handle_proxy("DELETE")

    def do_OPTIONS(self) -> None:
        self._handle_proxy("OPTIONS")

    def do_HEAD(self) -> None:
        self._handle_proxy("HEAD")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name, "").strip()
    return int(val) if val else default


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name, "").strip()
    return float(val) if val else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def _run_healthcheck(port: int) -> int:
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        resp.read()
        return 0 if resp.status == 200 else 1
    except Exception:
        return 1
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="sapwood-proxy",
        description="Hysteresis sliding-window + BM25 retrieval OpenAI proxy for vLLM + Sapwood",
    )
    p.add_argument("--host", default=os.environ.get("SAPWOOD_PROXY_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=_env_int("SAPWOOD_PROXY_PORT", 8000))
    p.add_argument(
        "--upstream",
        default=os.environ.get("SAPWOOD_PROXY_UPSTREAM", "http://vllm-inkling2:8000"),
        help="Default upstream vLLM OpenAI base URL",
    )
    p.add_argument(
        "--upstreams",
        default=os.environ.get("SAPWOOD_PROXY_UPSTREAMS", ""),
        help="Optional per-model upstreams (model=url,model2=url2 or JSON object)",
    )
    p.add_argument(
        "--max-context-tokens",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MAX_CONTEXT_TOKENS", 0),
        help="Override upstream model max_model_len (0 = auto-discover from /v1/models)",
    )
    p.add_argument(
        "--reserve-output-tokens",
        type=int,
        default=_env_int("SAPWOOD_PROXY_RESERVE_OUTPUT_TOKENS", 8192),
        help="Minimum output token headroom reserved below max_model_len",
    )
    p.add_argument(
        "--target-fill-ratio",
        type=float,
        default=_env_float("SAPWOOD_PROXY_TARGET_FILL_RATIO", 0.75),
        help="Low-water fill ratio after compaction (default 0.75 for prefix cache hysteresis)",
    )
    p.add_argument(
        "--min-recent-units",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MIN_RECENT_UNITS", 4),
        help="Minimum recent conversation units kept during compaction",
    )
    p.add_argument(
        "--rag-top-k",
        type=int,
        default=_env_int("SAPWOOD_PROXY_RAG_TOP_K", 4),
        help="Max dropped turns retrieved via BM25 (0 disables retrieval)",
    )
    p.add_argument(
        "--rag-budget-ratio",
        type=float,
        default=_env_float("SAPWOOD_PROXY_RAG_BUDGET_RATIO", 0.08),
        help="Fraction of input budget reserved for BM25 retrieved context",
    )
    p.add_argument(
        "--max-tool-output-tokens",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MAX_TOOL_OUTPUT_TOKENS", 0),
        help="Explicit token cap per role=tool message before middle-truncation (0 = auto via ratio)",
    )
    p.add_argument(
        "--max-tool-output-ratio",
        type=float,
        default=_env_float("SAPWOOD_PROXY_MAX_TOOL_OUTPUT_RATIO", 0.35),
        help="Fraction of base input budget allowed per role=tool message (default 0.35, 0 disables proactive cap)",
    )
    p.add_argument(
        "--no-middle-truncation",
        action="store_true",
        default=not _env_bool("SAPWOOD_PROXY_MIDDLE_TRUNCATION", True),
        help="Disable middle-truncation of oversized individual messages",
    )
    p.add_argument(
        "--upstream-timeout",
        type=float,
        default=_env_float("SAPWOOD_PROXY_UPSTREAM_TIMEOUT", 600.0),
    )
    p.add_argument(
        "--max-request-body-bytes",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MAX_REQUEST_BODY_BYTES", 64 * 1024 * 1024),
        help="Maximum incoming HTTP request body size in bytes (0 disables; default 64 MiB)",
    )
    p.add_argument(
        "--max-connections",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MAX_CONNECTIONS", 256),
        help="Maximum concurrent client requests handled by proxy (default 256)",
    )
    p.add_argument(
        "--upstream-api-key",
        default=os.environ.get("SAPWOOD_PROXY_UPSTREAM_API_KEY") or None,
        help="Optional Bearer API key for upstream vLLM /v1/models and /tokenize calls",
    )
    p.add_argument(
        "--log-level",
        default=os.environ.get("SAPWOOD_PROXY_LOG_LEVEL", "INFO"),
    )
    p.add_argument(
        "--healthcheck",
        action="store_true",
        help="Probe local /healthz endpoint and exit 0/1",
    )
    args = p.parse_args(argv)

    if args.healthcheck:
        raise SystemExit(_run_healthcheck(args.port))

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = ProxyConfig(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream,
        model_upstreams=parse_model_upstreams(args.upstreams),
        max_context_tokens=args.max_context_tokens,
        reserve_output_tokens=args.reserve_output_tokens,
        target_fill_ratio=args.target_fill_ratio,
        min_recent_units=args.min_recent_units,
        rag_top_k=args.rag_top_k,
        rag_budget_ratio=args.rag_budget_ratio,
        enable_middle_truncation=not args.no_middle_truncation,
        max_tool_output_tokens=args.max_tool_output_tokens,
        max_tool_output_ratio=args.max_tool_output_ratio,
        upstream_timeout=args.upstream_timeout,
        max_request_body_bytes=args.max_request_body_bytes,
        max_connections=args.max_connections,
        upstream_api_key=args.upstream_api_key,
    )
    server = SapwoodProxyServer(cfg)

    def _handle_signal(signum: int, _frame: Any) -> None:
        log.info("received signal %s, shutting down sapwood-proxy", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    log.info(
        "sapwood-proxy listening on %s:%d -> default=%s routes=%s (target_fill=%.2f, rag_top_k=%d)",
        cfg.host, cfg.port, cfg.upstream_url, cfg.model_upstreams, cfg.target_fill_ratio, cfg.rag_top_k,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
