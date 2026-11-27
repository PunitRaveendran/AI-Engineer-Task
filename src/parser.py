"""Format-tolerant WhatsApp chat export parser.

Supports Android dash exports, iOS bracketed exports, 12-hour and 24-hour
clocks, 2-digit and 4-digit years, narrow no-break spaces, directional bidi
marks, UTF-8/UTF-16 BOMs, CRLF/LF normalization, multi-line messages with
exact 1-based line spans, two-pass DMY/MDY disambiguation, system notices,
media/deleted markers, and edited message stripping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from src.models import ChatMessage, ParsedChat

_BIDI_CHARS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
_BIDI_STRIP_RE = re.compile(r"[\u200e\u200f\u202a-\u202e]+")

_DATE_PART = r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
_TIME_PART = r"\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f\u00a0]*(?:[AaPp]\.?[Mm]\.?))?"

_ANDROID_HEADER_RE = re.compile(
    rf"^(?P<timestamp>(?P<date>{_DATE_PART}),?\s+(?P<time>{_TIME_PART}))\s+-(?:\s+(?P<rest>.*)|(?P<rest_empty>))$"
)
_IOS_HEADER_RE = re.compile(
    rf"^\[(?P<timestamp>(?P<date>{_DATE_PART}),?\s+(?P<time>{_TIME_PART}))\](?:\s+(?P<rest>.*)|(?P<rest_empty>))$"
)

_TIME_COMPONENTS_RE = re.compile(
    r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?(?:[\s\u202f\u00a0]*(?P<ampm>[AaPp]\.?[Mm]\.?))?$"
)

_EDIT_TAG_RE = re.compile(
    r"[\u200e\u200f\u202a-\u202e]*<\s*This message was edited\s*>[\u200e\u200f\u202a-\u202e]*",
    re.IGNORECASE,
)
_EDIT_TAG_WITH_SPACES_RE = re.compile(
    r"[ \t]*[\u200e\u200f\u202a-\u202e]*<\s*This message was edited\s*>[\u200e\u200f\u202a-\u202e]*[ \t]*",
    re.IGNORECASE,
)

_DELETED_RE = re.compile(
    r"^(?:this message was deleted|you deleted this message)\.?$",
    re.IGNORECASE,
)
_MEDIA_OMITTED_RE = re.compile(
    r"^(?:<(?:media|image|video|audio|sticker|gif|document|contact card|location) omitted>"
    r"|(?:image|video|audio|sticker|gif|document|contact card|location) omitted"
    r"|<attached:\s*.+>)$",
    re.IGNORECASE,
)
_FILE_ATTACHED_RE = re.compile(r"^.+\(file attached\)$", re.IGNORECASE)

_SYSTEM_LEFT_RE = re.compile(
    r"(?:"
    r"^Messages and calls are end-to-end encrypted\b"
    r"|^Your security code with\b"
    r"|^Waiting for this message\b"
    r"|^Missed (?:voice|video) call\b"
    r"|\bcreated (?:this )?group\b"
    r"|\bchanged (?:the |this )?(?:subject|group(?:'s)?(?: name| icon| description| settings)?)\b"
    r"|\bdeleted (?:this )?group(?:'s)? (?:icon|description)\b"
    r"|\bjoined using\b"
    r"|\b(?:added|removed)\s+\""
    r"|\bturned (?:on|off) disappearing\b"
    r"|\bupdated the message timer\b"
    r"|\bpinned a message\b"
    r")",
    re.IGNORECASE,
)

_IOS_GROUP_BANNER_RE = re.compile(
    r"^(?:"
    r"Messages and calls are end-to-end encrypted\b"
    r"|Your security code with\b"
    r"|Waiting for this message\b"
    r"|.+\bcreated (?:this )?group\b"
    r"|.+\bchanged (?:the |this )?(?:subject|group(?:'s)?(?: name| icon| description| settings)?)\b"
    r"|.+\bdeleted (?:this )?group(?:'s)? (?:icon|description)\b"
    r"|.+\badded (?:you|.+$)"
    r"|.+\bremoved (?:you|.+$)"
    r"|.+\bleft\.?$"
    r"|.+\bjoined using\b"
    r"|You're now an admin\b"
    r"|.+\bis no longer an admin\b"
    r"|.+\bturned (?:on|off) disappearing\b"
    r"|.+\bpinned a message\b"
    r")",
    re.IGNORECASE,
)

_MAX_ORPHAN_LINE_WARNINGS = 10


@dataclass
class _DateParts:
    p1: int
    p2: int
    p3: int
    ymd_first: bool


@dataclass
class _TimeParts:
    hour24: int
    minute: int
    second: int


@dataclass
class _PendingMessage:
    line_start: int
    timestamp_raw: str
    date_parts: _DateParts
    time_parts: _TimeParts
    rest: str
    raw_lines: list[str] = field(default_factory=list)
    continuation_lines: list[str] = field(default_factory=list)


def _strip_bidi(value: str) -> str:
    return _BIDI_STRIP_RE.sub("", value)


def _parse_date_bounds(date_str: str) -> Optional[_DateParts]:
    parts = re.split(r"[-/.]", date_str)
    if len(parts) != 3:
        return None
    raw_p1, raw_p2, raw_p3 = parts
    try:
        p1, p2, p3 = int(raw_p1), int(raw_p2), int(raw_p3)
    except ValueError:
        return None

    if len(raw_p1) == 4:
        # YYYY-MM-DD
        if not (1900 <= p1 <= 2199 and 1 <= p2 <= 12 and 1 <= p3 <= 31):
            return None
        return _DateParts(p1=p1, p2=p2, p3=p3, ymd_first=True)

    # DD/MM/YY(YY) or MM/DD/YY(YY)
    if not (1 <= p1 <= 31 and 1 <= p2 <= 31):
        return None
    if p1 > 12 and p2 > 12:
        return None
    if len(raw_p3) == 2:
        year = 2000 + p3 if p3 <= 68 else 1900 + p3
    elif len(raw_p3) == 4 and 1900 <= p3 <= 2199:
        year = p3
    else:
        return None
    return _DateParts(p1=p1, p2=p2, p3=year, ymd_first=False)


def _parse_time_bounds(time_str: str) -> Optional[_TimeParts]:
    match = _TIME_COMPONENTS_RE.match(time_str.strip())
    if not match:
        return None
    hour = int(match.group("hour"))
    minute = int(match.group("minute"))
    second = int(match.group("second") or 0)
    ampm_raw = match.group("ampm")

    if not (0 <= minute <= 59 and 0 <= second <= 59):
        return None

    if ampm_raw is not None:
        if not (1 <= hour <= 12):
            return None
        ampm = ampm_raw.replace(".", "").strip().lower()
        if ampm == "am":
            hour24 = 0 if hour == 12 else hour
        else:
            hour24 = 12 if hour == 12 else hour + 12
    else:
        if not (0 <= hour <= 23):
            return None
        hour24 = hour

    return _TimeParts(hour24=hour24, minute=minute, second=second)


def _match_header(line: str) -> Optional[tuple[str, _DateParts, _TimeParts, str]]:
    probe = line.lstrip(_BIDI_CHARS)
    match = _ANDROID_HEADER_RE.match(probe) or _IOS_HEADER_RE.match(probe)
    if not match:
        return None

    date_parts = _parse_date_bounds(match.group("date"))
    if date_parts is None:
        return None
    time_parts = _parse_time_bounds(match.group("time"))
    if time_parts is None:
        return None

    timestamp_raw = match.group("timestamp")
    rest = match.group("rest")
    if rest is None:
        rest = ""
    return timestamp_raw, date_parts, time_parts, rest


def _build_datetime(
    date_parts: _DateParts,
    time_parts: _TimeParts,
    order: Literal["DMY", "MDY"],
) -> Optional[datetime]:
    if date_parts.ymd_first:
        year, month, day = date_parts.p1, date_parts.p2, date_parts.p3
    elif order == "DMY":
        day, month, year = date_parts.p1, date_parts.p2, date_parts.p3
    else:
        month, day, year = date_parts.p1, date_parts.p2, date_parts.p3

    try:
        return datetime(year, month, day, time_parts.hour24, time_parts.minute, time_parts.second)
    except ValueError:
        return None


def _count_inversions(pending: list[_PendingMessage], order: Literal["DMY", "MDY"]) -> int:
    prev: Optional[datetime] = None
    inversions = 0
    for item in pending:
        dt = _build_datetime(item.date_parts, item.time_parts, order)
        if dt is None:
            continue
        if prev is not None and dt < prev:
            inversions += 1
        prev = dt
    return inversions


def _infer_date_order(
    pending: list[_PendingMessage], warnings: list[str]
) -> tuple[Literal["DMY", "MDY"], bool]:
    dmy_only = 0
    mdy_only = 0
    for item in pending:
        dp = item.date_parts
        if dp.ymd_first:
            continue
        if dp.p1 > 12 and dp.p2 <= 12:
            dmy_only += 1
        elif dp.p2 > 12 and dp.p1 <= 12:
            mdy_only += 1

    if mdy_only > 0 and dmy_only == 0:
        return "MDY", False
    if dmy_only > 0 and mdy_only == 0:
        return "DMY", False
    if dmy_only > 0 and mdy_only > 0:
        warnings.append("Mixed DD/MM and MM/DD date formats detected; defaulting to DD/MM.")
        return "DMY", True

    # All numeric dates have both p1 <= 12 and p2 <= 12; use chronological monotonicity tie-breaker.
    dmy_inversions = _count_inversions(pending, "DMY")
    mdy_inversions = _count_inversions(pending, "MDY")
    if mdy_inversions < dmy_inversions:
        return "MDY", False
    return "DMY", False


def _trim_trailing_blank_lines(item: _PendingMessage) -> None:
    while len(item.raw_lines) > 1 and item.raw_lines[-1].strip() == "":
        item.raw_lines.pop()
        if item.continuation_lines:
            item.continuation_lines.pop()


def _clean_body_and_detect_edit(body_lines: list[str]) -> tuple[str, bool]:
    is_edited = False
    cleaned_lines: list[str] = []

    for line in body_lines:
        if _EDIT_TAG_RE.search(line):
            is_edited = True
            # Replace edit tag, preserving single separating space if surrounded by content on both sides.
            def _repl(match: re.Match[str]) -> str:
                start, end = match.span()
                has_before = start > 0 and line[:start].strip() != ""
                has_after = end < len(line) and line[end:].strip() != ""
                return " " if (has_before and has_after) else ""

            stripped_line = _EDIT_TAG_WITH_SPACES_RE.sub(_repl, line).rstrip()
            if stripped_line == "":
                # Entire line was the edit marker (e.g., trailing "<This message was edited>").
                continue
            cleaned_lines.append(stripped_line)
        else:
            cleaned_lines.append(line.rstrip())

    text = "\n".join(cleaned_lines).strip("\n")
    text = text.strip(_BIDI_CHARS).strip()
    return text, is_edited


def _classify_non_system_body(text: str) -> Literal["user", "media_omitted", "deleted"]:
    probe = _strip_bidi(text).strip()
    if _DELETED_RE.match(probe):
        return "deleted"
    if _MEDIA_OMITTED_RE.match(probe):
        return "media_omitted"
    if "\n" not in probe and _FILE_ATTACHED_RE.match(probe):
        return "media_omitted"
    return "user"


def _split_sender_and_body(
    rest: str, continuation_lines: list[str]
) -> tuple[Optional[str], list[str], bool]:
    """Return (sender, body_lines, is_system)."""
    rest_clean = rest.strip(_BIDI_CHARS)

    has_colon_space = ": " in rest_clean
    has_trailing_colon = rest_clean.endswith(":") and not has_colon_space

    if not has_colon_space and not has_trailing_colon:
        return None, [rest_clean, *continuation_lines], True

    if has_colon_space:
        cand_sender_raw, first_body_raw = rest_clean.split(": ", 1)
    else:
        cand_sender_raw, first_body_raw = rest_clean[:-1], ""

    cand_sender = _strip_bidi(cand_sender_raw).strip()

    # Empty sender (e.g., ": text") -> treat as system notice.
    if cand_sender == "":
        return None, [rest_clean, *continuation_lines], True

    # Guard against colons inside system notices (e.g., Alice changed the subject from "A: B" to "C: D").
    if _SYSTEM_LEFT_RE.search(cand_sender):
        return None, [rest_clean, *continuation_lines], True

    # Guard against iOS group-prefixed system banners:
    # e.g. "[ts] Group Name: \u200eMessages and calls are end-to-end encrypted..."
    first_body_stripped = _strip_bidi(first_body_raw).lstrip()
    starts_with_bidi = len(first_body_raw) > 0 and first_body_raw[0] in _BIDI_CHARS
    if first_body_stripped.startswith(
        (
            "Messages and calls are end-to-end encrypted",
            "Your security code with ",
            "Waiting for this message",
        )
    ) or (starts_with_bidi and _IOS_GROUP_BANNER_RE.match(first_body_stripped)):
        return None, [first_body_stripped, *continuation_lines], True

    return cand_sender, [first_body_raw, *continuation_lines], False


def _finalize_message(
    msg_id: int,
    item: _PendingMessage,
    date_order: Literal["DMY", "MDY"],
    mixed_dates: bool,
    warnings: list[str],
) -> ChatMessage:
    line_end = item.line_start + len(item.raw_lines) - 1
    raw_text = "\n".join(item.raw_lines)

    dt = _build_datetime(item.date_parts, item.time_parts, date_order)
    if dt is None and mixed_dates:
        alt_order: Literal["DMY", "MDY"] = "MDY" if date_order == "DMY" else "DMY"
        dt = _build_datetime(item.date_parts, item.time_parts, alt_order)

    if dt is None:
        timestamp_iso: Optional[str] = None
        warnings.append(
            f"Line {item.line_start}: invalid calendar date/time in timestamp '{item.timestamp_raw}'"
        )
    else:
        timestamp_iso = dt.strftime("%Y-%m-%dT%H:%M:%S")

    sender, body_lines, is_system = _split_sender_and_body(
        item.rest, item.continuation_lines
    )

    if is_system:
        text, is_edited = _clean_body_and_detect_edit(body_lines)
        # Senderless deleted notices (e.g. "This message was deleted") still classify as "deleted".
        if _DELETED_RE.match(_strip_bidi(text).strip()):
            msg_type: Literal["user", "system", "media_omitted", "deleted"] = "deleted"
        else:
            msg_type = "system"
        return ChatMessage(
            id=msg_id,
            line_start=item.line_start,
            line_end=line_end,
            timestamp_raw=item.timestamp_raw,
            timestamp_iso=timestamp_iso,
            sender=None,
            text=text,
            raw_text=raw_text,
            msg_type=msg_type,
            is_edited=is_edited,
        )

    text, is_edited = _clean_body_and_detect_edit(body_lines)
    msg_type = _classify_non_system_body(text)

    return ChatMessage(
        id=msg_id,
        line_start=item.line_start,
        line_end=line_end,
        timestamp_raw=item.timestamp_raw,
        timestamp_iso=timestamp_iso,
        sender=sender,
        text=text,
        raw_text=raw_text,
        msg_type=msg_type,
        is_edited=is_edited,
    )


def parse_chat_text(text: str, source_name: str = "chat.txt") -> ParsedChat:
    """Parse raw WhatsApp export text into a normalized ParsedChat model."""
    cleaned_input = text.lstrip("\ufeff")
    normalized = cleaned_input.replace("\r\n", "\n").replace("\r", "\n")

    if normalized == "":
        lines: list[str] = []
    elif normalized.endswith("\n"):
        lines = normalized[:-1].split("\n")
    else:
        lines = normalized.split("\n")

    total_lines = len(lines)
    warnings: list[str] = []

    if total_lines == 0:
        warnings.append("Chat input is empty; no messages found.")
        return ParsedChat(
            source_name=source_name,
            messages=[],
            participants=[],
            total_lines=0,
            parse_warnings=warnings,
        )

    pending_messages: list[_PendingMessage] = []
    active: Optional[_PendingMessage] = None
    orphan_count = 0

    for line_no, line in enumerate(lines, start=1):
        header = _match_header(line)
        if header is not None:
            if active is not None:
                _trim_trailing_blank_lines(active)
                pending_messages.append(active)
            timestamp_raw, date_parts, time_parts, rest = header
            active = _PendingMessage(
                line_start=line_no,
                timestamp_raw=timestamp_raw,
                date_parts=date_parts,
                time_parts=time_parts,
                rest=rest,
                raw_lines=[line],
                continuation_lines=[],
            )
        else:
            if active is not None:
                active.raw_lines.append(line)
                active.continuation_lines.append(line)
            elif line.strip() != "":
                orphan_count += 1
                if orphan_count <= _MAX_ORPHAN_LINE_WARNINGS:
                    warnings.append(
                        f"Line {line_no}: unmatched content before first message header"
                    )

    if orphan_count > _MAX_ORPHAN_LINE_WARNINGS:
        warnings.append(
            f"... and {orphan_count - _MAX_ORPHAN_LINE_WARNINGS} additional unmatched lines before first message header"
        )

    if active is not None:
        _trim_trailing_blank_lines(active)
        pending_messages.append(active)

    if not pending_messages:
        warnings.append("No valid WhatsApp messages found in input.")
        return ParsedChat(
            source_name=source_name,
            messages=[],
            participants=[],
            total_lines=total_lines,
            parse_warnings=warnings,
        )

    date_order, mixed_dates = _infer_date_order(pending_messages, warnings)

    messages: list[ChatMessage] = []
    participants: list[str] = []
    seen_participants: set[str] = set()

    for idx, item in enumerate(pending_messages):
        msg = _finalize_message(idx, item, date_order, mixed_dates, warnings)
        messages.append(msg)
        if msg.sender is not None and msg.sender not in seen_participants:
            seen_participants.add(msg.sender)
            participants.append(msg.sender)

    return ParsedChat(
        source_name=source_name,
        messages=messages,
        participants=participants,
        total_lines=total_lines,
        parse_warnings=warnings,
    )


def parse_chat_file(path: str | Path) -> ParsedChat:
    """Read and parse a WhatsApp chat export file from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Chat file not found: {p}")
    if p.is_dir():
        raise IsADirectoryError(f"Expected a file, got directory: {p}")

    raw_bytes = p.read_bytes()
    decode_warnings: list[str] = []

    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = raw_bytes.decode("utf-16")
            decode_warnings.append("File was UTF-16 encoded; decoded to text.")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8", errors="replace")
            decode_warnings.append(
                "File contained invalid UTF-16 bytes; decoded with replacement characters."
            )
    else:
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8", errors="replace")
            decode_warnings.append(
                "File contained non-UTF-8 bytes; decoded with replacement characters."
            )

    source_name = p.name or str(p)
    parsed = parse_chat_text(text, source_name=source_name)
    if decode_warnings:
        parsed.parse_warnings = decode_warnings + parsed.parse_warnings
    return parsed
