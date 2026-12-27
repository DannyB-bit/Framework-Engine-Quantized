#!/usr/bin/env python3
"""Tokenizer, prompt builder, and assistant parser for Muse-Glimmer-1.5-30B-Anywhere.

Uses Hugging Face `tokenizers` when installed for byte-exact parity with Meta's tokenizer.json,
falling back cleanly to FEQ's zero-dependency SimpleBPE implementation.

Copyright (c) 2026 TheAiCollective.art (Autonomous Recycled Tech). Apache-2.0.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from .qwen4_bpe import SimpleBPE

BOS_ID = 200000
EOS_ID = 200001
EOM_ID = 200007
EOT_ID = 200008
EOS_IDS = (EOS_ID, EOT_ID)

_REASONING_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=self<\|message\|>(.*?)<\|eom\|>",
    re.S,
)
_USER_MSG_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)",
    re.S,
)
_COMM_MSG_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=commentary<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
    re.S,
)
_BARE_MSG_RE = re.compile(
    r"(?:^|\s*to=user)<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)",
    re.S,
)


def find_tokenizer_json(weights_dir: Path | str) -> Path:
    weights_dir = Path(weights_dir)
    for cand in (
        weights_dir / "tokenizer.json",
        weights_dir.parent / "tokenizer.json",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Muse-Glimmer tokenizer.json not found in {weights_dir} or its parent directory.")


def detect_manifest(weights_dir: Path) -> tuple[dict | None, Path]:
    """Return (manifest_dict_or_None, resolved_weights_dir)."""
    for cand_dir in (weights_dir, weights_dir / "weights"):
        mpath = cand_dir / "manifest.json"
        if mpath.is_file():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data, cand_dir
            except Exception:
                pass
    return None, weights_dir


def is_muse_glimmer_dir(weights_dir: Path) -> bool:
    man, _ = detect_manifest(weights_dir)
    return bool(man and man.get("arch") == "muse_glimmer_1_5_30b")


class MuseGlimmerTokenizer:
    """Unified tokenizer wrapper (HF `tokenizers` fast backend, else pure-Python SimpleBPE)."""

    def __init__(self, tok_path: Path) -> None:
        self.path = Path(tok_path)
        self._hf_tok = None
        self._py_tok: SimpleBPE | None = None
        try:
            from tokenizers import Tokenizer  # type: ignore

            self._hf_tok = Tokenizer.from_file(str(self.path))
        except Exception:
            self._py_tok = SimpleBPE(self.path)

    @property
    def backend(self) -> str:
        return "hf-tokenizers" if self._hf_tok is not None else "simple-bpe"

    def encode(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text, add_special_tokens=False).ids)
        assert self._py_tok is not None
        return self._py_tok.encode(text)

    def decode(self, ids: list[int]) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode(ids, skip_special_tokens=False)
        assert self._py_tok is not None
        return self._py_tok.decode(ids)


def _esc(val: str) -> str:
    return (
        val.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name=["\']([A-Za-z0-9_.-]+)["\']', re.I)
_COMPACT_CALL_RE = re.compile(r"\bto=([A-Za-z0-9_.-]+)\s*\(")
_ANY_RECIP_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=([A-Za-z0-9_.-]+)<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|end_of_text\|>|$)",
    re.S,
)


def _extract_tool_name(body: str) -> str:
    m = _ATEM_INVOKE_RE.search(body)
    if m:
        return m.group(1)
    m_c = _COMPACT_CALL_RE.search(body)
    if m_c:
        return m_c.group(1)
    m2 = re.search(r'<tool_output\s+name=["\']([A-Za-z0-9_.-]+)["\']', body, re.I)
    if m2:
        return m2.group(1)
    return "web_search"


def build_muse_glimmer_prompt(
    history: list[tuple[str, str]],
    *,
    system: str | None = None,
    think: bool = True,
) -> str:
    """Format multi-turn chat history matching Meta's Muse-Glimmer-1.5-30B chat_template.jinja."""
    parts: list[str] = ["<|begin_of_text|>"]
    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
        f"Current date: {date.today().isoformat()}.",
    ]
    sys_txt = system.strip() if (system and system.strip()) else ""
    if sys_txt:
        sys_parts.append(_esc(sys_txt))
    has_tools = bool(sys_txt and ("<atem:function_calls>" in sys_txt or "// Function schemas" in sys_txt))
    # Trained Meta reasoning_effort buckets: low=8, medium=32, high=256, xhigh=512
    sys_parts.append(f"Reasoning strength: {256 if think else 8}.")
    if has_tools:
        sys_parts.append(
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
            "including messages sent to the user before or between tool calls.\n"
            "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
            "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., web_search)\", \"user\"."
        )
    else:
        sys_parts.append(
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
            "including messages sent to the user before or between tool calls.\n"
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
            "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            "# Valid recipients: \"self\", \"commentary\", \"user\"."
        )
    parts.append("<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>")

    last_tool_name = "web_search"
    for role, content in history:
        r = role.strip().lower()
        body = _esc(str(content))
        if r == "user":
            parts.append(f"<|start|>user<|message|>{body}<|eot|>")
        elif r == "assistant":
            if "<atem:function_calls>" in body or _COMPACT_CALL_RE.search(body):
                tname = _extract_tool_name(body)
                last_tool_name = tname
                parts.append(f"<|start|>assistant to={tname}<|message|>{body}<|eot|>")
            else:
                parts.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")
        elif r == "tool":
            tname = _extract_tool_name(body) if "<tool_output" in body else last_tool_name
            inner = body if "<tool_output" in body else f'<tool_output name="{tname}">\n{body}\n</tool_output>'
            parts.append(f"<|start|>tool {tname}<|message|>{inner}<|eot|>")
        else:
            parts.append(f"<|start|>{r}<|message|>{body}<|eot|>")

    # Think ON uses full `to=self` private reasoning.
    # Think OFF without tools jumps straight into `to=user<|message|>` (4.8x faster).
    # Think OFF with tools uses `<|start|>assistant to=` so Muse chooses `web_search` vs `user` on token 1!
    if think:
        parts.append("<|start|>assistant")
    elif has_tools:
        parts.append("<|start|>assistant to=")
    else:
        parts.append("<|start|>assistant to=user<|message|>")
    return "".join(parts)


def build_muse_glimmer_prompt_ids(
    tok: MuseGlimmerTokenizer,
    history: list[tuple[str, str]],
    *,
    system: str | None = None,
    think: bool = True,
) -> list[int]:
    return tok.encode(build_muse_glimmer_prompt(history, system=system, think=think))


def split_muse_glimmer_output(raw: str) -> tuple[str, str]:
    """Split Muse-Glimmer assistant output into (content, reasoning)."""
    reasoning_parts = [m.strip() for m in _REASONING_RE.findall(raw) if m.strip()]
    m_user = _USER_MSG_RE.search(raw)
    if "<atem:function_calls>" in raw:
        # Preserve tool invocation blocks while stripping any recipient header
        content = raw
        m_tool = re.search(r"(<atem:function_calls>[\s\S]*?</atem:function_calls>)", raw)
        if m_tool:
            content = m_tool.group(1).strip()
        else:
            content = re.sub(r"^(?:<\|start\|>assistant\s+)?to=[A-Za-z0-9_.-]+<\|message\|>", "", raw).strip()
    elif m_user:
        content = m_user.group(1).strip()
    else:
        m_comm = _COMM_MSG_RE.search(raw)
        if m_comm:
            content = m_comm.group(1).strip()
        elif "to=self<|message|>" in raw and "<|eom|>" not in raw:
            idx = raw.find("to=self<|message|>")
            rem = raw[idx + len("to=self<|message|>"):]
            for tok_s in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|begin_of_text|>"):
                rem = rem.replace(tok_s, "")
            if rem.strip():
                reasoning_parts.append(rem.strip())
            content = raw[:idx].strip()
        else:
            # Handle arbitrary `to=<recipient><|message|>` or bare completion after `to=` prefill
            m_any = next((m for m in _ANY_RECIP_RE.finditer(raw) if m.group(1) != "self"), None)
            if m_any:
                content = m_any.group(2).strip()
            else:
                m_bare = _BARE_MSG_RE.search(raw)
                content = m_bare.group(1).strip() if m_bare else raw
    for tok_s in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|begin_of_text|>"):
        content = content.replace(tok_s, "")
    content = content.strip()
    content = re.sub(r"^(?:user|commentary|self|[a-z_][a-z0-9_.-]*)<\|message\|>", "", content).strip()
    for pfx in ("to=user<|message|>", "to=commentary<|message|>", "to=self<|message|>"):
        if content.startswith(pfx):
            content = content[len(pfx):].strip()
    return content, "\n\n".join(reasoning_parts)
