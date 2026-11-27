"""Deterministic citation verification and abstention enforcement."""

from __future__ import annotations

import re
from typing import Optional

from src.models import (
    ChatMessage,
    DeadlineItem,
    DecisionItem,
    EvidenceRef,
    OpenItem,
    ParsedChat,
    ProjectState,
    QAResponse,
    TaskItem,
)

ABSTENTION_ANSWER = "the chat doesn't say"

_BIDI_RE = re.compile(r"[\u200e\u200f\u202a-\u202e]+")
_WS_RE = re.compile(r"[\s\u00a0\u202f]+")

_ABSTENTION_EXACT = {
    "the chat doesn't say",
    "the chat does not say",
    "chat doesn't say",
    "chat does not say",
    "not mentioned",
    "not mentioned in the chat",
    "not stated in the chat",
    "cannot be determined",
    "cannot be determined from the chat",
    "insufficient information",
    "unknown",
    "n/a",
    "none",
}


def normalize_for_match(text: str) -> str:
    """Strip directional bidi marks and collapse whitespace (including NBSP/NNBSP)."""
    cleaned = _BIDI_RE.sub("", text)
    return _WS_RE.sub(" ", cleaned).strip()


def make_evidence_ref(msg: ChatMessage, quote: Optional[str] = None) -> EvidenceRef:
    """Construct an EvidenceRef directly from a factual ChatMessage."""
    if msg.msg_type in ("deleted", "media_omitted"):
        raise ValueError(f"Cannot build EvidenceRef from {msg.msg_type} message (id={msg.id})")
    if msg.sender is None or not msg.sender.strip():
        raise ValueError(f"Cannot build EvidenceRef without sender (id={msg.id})")

    selected_quote = (quote if quote is not None else msg.text).strip()
    if not selected_quote:
        selected_quote = msg.text.strip()
    if not selected_quote:
        raise ValueError(f"Cannot build EvidenceRef with empty quote (id={msg.id})")

    return EvidenceRef(
        line_start=msg.line_start,
        line_end=msg.line_end,
        timestamp=msg.timestamp_raw,
        sender=msg.sender,
        quote=selected_quote,
    )


def _find_matching_message(
    chat: ParsedChat, line_start: int, line_end: int
) -> Optional[ChatMessage]:
    for msg in chat.messages:
        if msg.line_start <= line_start and line_end <= msg.line_end:
            return msg
    return None


def verify_evidence_ref(
    ref: EvidenceRef,
    chat: ParsedChat,
    *,
    allow_system: bool = False,
) -> Optional[EvidenceRef]:
    """Deterministically verify an EvidenceRef against ParsedChat.messages."""
    if chat.total_lines <= 0:
        return None
    if ref.line_start < 1 or ref.line_end < ref.line_start or ref.line_end > chat.total_lines:
        return None

    msg = _find_matching_message(chat, ref.line_start, ref.line_end)
    if msg is None:
        return None

    if msg.msg_type in ("deleted", "media_omitted"):
        return None
    if msg.msg_type == "system" and not allow_system:
        return None

    ref_sender_norm = normalize_for_match(ref.sender).lower()
    if not ref_sender_norm:
        return None

    if msg.sender is None:
        if allow_system and ref_sender_norm in ("system", "system notice"):
            canonical_sender = "System"
        else:
            return None
    else:
        msg_sender_norm = normalize_for_match(msg.sender).lower()
        if ref_sender_norm != msg_sender_norm:
            return None
        canonical_sender = msg.sender

    ref_ts = normalize_for_match(ref.timestamp).lower()
    if not ref_ts:
        return None
    raw_ts = normalize_for_match(msg.timestamp_raw).lower()
    iso_ts = normalize_for_match(msg.timestamp_iso).lower() if msg.timestamp_iso else None
    if ref_ts != raw_ts and (iso_ts is None or ref_ts != iso_ts):
        return None

    norm_quote = normalize_for_match(ref.quote)
    if not norm_quote:
        return None
    norm_text = normalize_for_match(msg.text)
    norm_raw = normalize_for_match(msg.raw_text)

    if len(norm_quote) < 2 and norm_quote != norm_text:
        return None
    if norm_quote not in norm_text and norm_quote not in norm_raw:
        return None

    return EvidenceRef(
        line_start=msg.line_start,
        line_end=msg.line_end,
        timestamp=msg.timestamp_raw,
        sender=canonical_sender,
        quote=ref.quote.strip(),
    )


def _verify_and_dedup_refs(
    refs: list[EvidenceRef],
    chat: ParsedChat,
    *,
    allow_system: bool = False,
) -> list[EvidenceRef]:
    verified: list[EvidenceRef] = []
    seen: set[tuple[int, int, str, str]] = set()
    for ref in refs:
        checked = verify_evidence_ref(ref, chat, allow_system=allow_system)
        if checked is None:
            continue
        key = (
            checked.line_start,
            checked.line_end,
            checked.sender.lower(),
            normalize_for_match(checked.quote).lower(),
        )
        if key not in seen:
            seen.add(key)
            verified.append(checked)
    return verified


def _is_abstention_text(answer: str) -> bool:
    norm = normalize_for_match(answer).lower().rstrip(".!")
    if not norm:
        return True
    if norm in _ABSTENTION_EXACT:
        return True
    if ABSTENTION_ANSWER in norm and len(norm) <= 60:
        return True
    return False


def verify_qa_response(response: QAResponse, chat: ParsedChat) -> QAResponse:
    """Verify QAResponse citations and enforce abstention when ungrounded."""
    verified_refs = _verify_and_dedup_refs(response.evidence, chat, allow_system=False)

    if response.abstained or _is_abstention_text(response.answer) or not verified_refs:
        return QAResponse(
            question=response.question,
            answer=ABSTENTION_ANSWER,
            abstained=True,
            evidence=[],
            confidence="low",
            mode=response.mode,
        )

    return QAResponse(
        question=response.question,
        answer=response.answer.strip(),
        abstained=False,
        evidence=verified_refs,
        confidence=response.confidence,
        mode=response.mode,
    )


def verify_project_state(state: ProjectState, chat: ParsedChat) -> ProjectState:
    """Verify EvidenceRefs on every ProjectState item and drop ungrounded items."""
    decisions: list[DecisionItem] = []
    for item in state.decisions:
        refs = _verify_and_dedup_refs(item.evidence, chat, allow_system=False)
        if refs:
            decisions.append(item.model_copy(update={"evidence": refs}))

    tasks: list[TaskItem] = []
    for item in state.tasks:
        refs = _verify_and_dedup_refs(item.evidence, chat, allow_system=False)
        if refs:
            tasks.append(item.model_copy(update={"evidence": refs}))

    open_items: list[OpenItem] = []
    for item in state.open_items:
        refs = _verify_and_dedup_refs(item.evidence, chat, allow_system=False)
        if refs:
            open_items.append(item.model_copy(update={"evidence": refs}))

    deadlines: list[DeadlineItem] = []
    for item in state.deadlines:
        refs = _verify_and_dedup_refs(item.evidence, chat, allow_system=False)
        if refs:
            deadlines.append(item.model_copy(update={"evidence": refs}))

    return ProjectState(
        source_name=state.source_name,
        mode=state.mode,
        decisions=decisions,
        tasks=tasks,
        open_items=open_items,
        deadlines=deadlines,
    )
