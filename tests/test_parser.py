"""Unit and integration tests for the format-tolerant WhatsApp parser (src/parser.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.parser import parse_chat_file, parse_chat_text  # noqa: E402

DATA_CHAT_PATH = ROOT_DIR / "data" / "team_chat.txt"


def test_parse_real_team_chat_invariants() -> None:
    chat = parse_chat_file(DATA_CHAT_PATH)

    assert chat.source_name == "team_chat.txt"
    assert chat.total_lines == 107
    assert len(chat.messages) == 102
    assert chat.participants == ["Aarav", "Priya", "Rohan", "Meera", "Kabir"]
    assert chat.parse_warnings == []

    assert [m.id for m in chat.messages] == list(range(102))

    # Every message has valid ISO timestamp, non-decreasing order, and exact raw line span.
    timestamps = [m.timestamp_iso for m in chat.messages]
    assert all(ts is not None for ts in timestamps)
    assert timestamps == sorted(timestamps)  # type: ignore[type-var]
    assert chat.messages[0].timestamp_iso == "2026-10-03T21:14:00"
    assert chat.messages[-1].timestamp_iso == "2026-11-12T20:13:00"

    for msg in chat.messages:
        assert msg.line_end - msg.line_start + 1 == len(msg.raw_text.split("\n"))
        assert msg.timestamp_raw in msg.raw_text


def test_parse_real_team_chat_classifications_and_multiline() -> None:
    chat = parse_chat_file(DATA_CHAT_PATH)

    system_msgs = [m for m in chat.messages if m.msg_type == "system"]
    media_msgs = [m for m in chat.messages if m.msg_type == "media_omitted"]
    deleted_msgs = [m for m in chat.messages if m.msg_type == "deleted"]
    user_msgs = [m for m in chat.messages if m.msg_type == "user"]

    assert len(system_msgs) == 3
    assert [m.id for m in system_msgs] == [0, 1, 2]
    assert all(m.sender is None for m in system_msgs)

    assert len(media_msgs) == 4
    assert [m.id for m in media_msgs] == [23, 40, 55, 98]
    assert [m.line_start for m in media_msgs] == [29, 46, 61, 104]
    assert all(m.sender is not None for m in media_msgs)

    assert len(deleted_msgs) == 1
    assert deleted_msgs[0].id == 41
    assert deleted_msgs[0].line_start == 47
    assert deleted_msgs[0].sender == "Aarav"

    assert len(user_msgs) == 94

    # Multi-line message spanning lines 17..22
    multi = chat.messages[16]
    assert multi.line_start == 17
    assert multi.line_end == 22
    assert multi.sender == "Aarav"
    assert multi.timestamp_iso == "2026-10-05T20:02:00"
    assert "Task split karte hain:" in multi.text
    assert "Main - deployment" in multi.text

    # Edited message on line 41
    edited = chat.messages[35]
    assert edited.line_start == 41
    assert edited.line_end == 41
    assert edited.sender == "Meera"
    assert edited.is_edited is True
    assert edited.text == "Rs 800 theek hai. 5 log hain, split kar lenge"
    assert "<This message was edited>" in edited.raw_text

    # Internal colons preserved intact
    assert "Reminder: report due" in chat.messages[27].text
    assert "final decision: no Razorpay, UPI QR manual" in chat.messages[50].text
    assert "ok agenda: search kaun karega + deployment status" in chat.messages[96].text


def test_android_2digit_and_4digit_year_12h() -> None:
    raw = (
        "15/03/26, 12:05 AM - Elena: Midnight check\n"
        "15/03/2026, 12:05 PM - Marcus: Noon check\n"
        "15/03/2026, 1:09 pm - Zoya: Afternoon lowercase\n"
        "15/03/26 9:30 a.m. - Elena: Dotted am without comma\n"
        "15/03/26, 11:45 p.m. - Marcus: Dotted pm\n"
    )
    chat = parse_chat_text(raw)
    assert chat.parse_warnings == []
    assert [m.timestamp_iso for m in chat.messages] == [
        "2026-03-15T00:05:00",
        "2026-03-15T12:05:00",
        "2026-03-15T13:09:00",
        "2026-03-15T09:30:00",
        "2026-03-15T23:45:00",
    ]
    assert [m.sender for m in chat.messages] == ["Elena", "Marcus", "Zoya", "Elena", "Marcus"]


def test_android_24h_hhmm_and_hhmmss() -> None:
    raw = (
        "21/04/26, 00:05 - Elena: Early\n"
        "21/04/2026, 09:30:45 - Marcus: With seconds\n"
        "2026-04-21, 23:59:59 - Zoya: ISO date header\n"
    )
    chat = parse_chat_text(raw)
    assert chat.parse_warnings == []
    assert [m.timestamp_iso for m in chat.messages] == [
        "2026-04-21T00:05:00",
        "2026-04-21T09:30:45",
        "2026-04-21T23:59:59",
    ]


def test_ios_bracketed_24h_and_12h() -> None:
    raw = (
        "[18/05/26, 08:15:30] Elena: Morning 24h\n"
        "[18/05/2026, 9:05:12 PM] Marcus: Evening 12h\n"
        "[18/05/26 11:40 AM] Zoya: No comma\n"
    )
    chat = parse_chat_text(raw)
    assert chat.parse_warnings == []
    assert [m.timestamp_raw for m in chat.messages] == [
        "18/05/26, 08:15:30",
        "18/05/2026, 9:05:12 PM",
        "18/05/26 11:40 AM",
    ]
    assert [m.timestamp_iso for m in chat.messages] == [
        "2026-05-18T08:15:30",
        "2026-05-18T21:05:12",
        "2026-05-18T11:40:00",
    ]
    assert [m.text for m in chat.messages] == ["Morning 24h", "Evening 12h", "No comma"]


def test_narrow_nbsp_and_nbsp_before_ampm() -> None:
    raw = (
        "19/06/26, 9:14\u202fPM - Elena: Narrow NBSP Android\n"
        "19/06/26, 10:05\u00a0am - Marcus: NBSP lowercase Android\n"
        "[19/06/26, 11:20:05\u202fPM] Zoya: Narrow NBSP iOS\n"
        "[19/06/26, 12:00:00\u00a0PM] Elena: NBSP iOS\n"
    )
    chat = parse_chat_text(raw)
    assert chat.parse_warnings == []
    assert [m.timestamp_iso for m in chat.messages] == [
        "2026-06-19T21:14:00",
        "2026-06-19T10:05:00",
        "2026-06-19T23:20:05",
        "2026-06-19T12:00:00",
    ]
    for msg in chat.messages:
        assert msg.timestamp_raw in msg.raw_text


@pytest.mark.parametrize("with_bom", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("trailing_nl", [True, False])
def test_bom_crlf_and_trailing_newline_variants(
    with_bom: bool, newline: str, trailing_nl: bool
) -> None:
    lines = [
        "14/07/26, 9:00 AM - Elena: First line",
        "14/07/26, 9:01 AM - Marcus: Second line",
        "continued line",
    ]
    raw = newline.join(lines) + (newline if trailing_nl else "")
    if with_bom:
        raw = "\ufeff" + raw

    chat = parse_chat_text(raw)
    assert chat.total_lines == 3
    assert len(chat.messages) == 2
    assert chat.participants == ["Elena", "Marcus"]
    assert chat.messages[0].line_start == 1
    assert chat.messages[0].line_end == 1
    assert chat.messages[1].line_start == 2
    assert chat.messages[1].line_end == 3
    assert chat.messages[1].text == "Second line\ncontinued line"


def test_unicode_line_separator_u2028_does_not_split_total_lines() -> None:
    raw = "14/07/26, 9:00 AM - Elena: Hello\u2028world\n14/07/26, 9:01 AM - Marcus: Ok\n"
    chat = parse_chat_text(raw)
    assert chat.total_lines == 2
    assert len(chat.messages) == 2
    assert chat.messages[0].line_start == 1
    assert chat.messages[0].line_end == 1


def test_bidi_lrm_rlm_marks_on_headers_senders_and_notices() -> None:
    raw = (
        "\u200e[15/08/26, 9:00:00 AM] \u200fElena\u200e: Normal text\n"
        "\u200f[15/08/26, 9:01:00 AM] Marcus: \u200eimage omitted\n"
        "\u200e15/08/26, 9:02 AM - \u200eZoya\u200f: \u200eThis message was deleted\n"
        "15/08/26, 9:03 AM - Elena: Updated text \u200e<This message was edited>\u200f\n"
    )
    chat = parse_chat_text(raw)
    assert chat.participants == ["Elena", "Marcus", "Zoya"]
    assert [m.msg_type for m in chat.messages] == ["user", "media_omitted", "deleted", "user"]
    assert chat.messages[0].sender == "Elena"
    assert chat.messages[1].sender == "Marcus"
    assert chat.messages[2].sender == "Zoya"
    assert chat.messages[3].is_edited is True
    assert chat.messages[3].text == "Updated text"


def test_colons_inside_message_body_preserved() -> None:
    raw = (
        "22/08/26, 10:30 AM - Elena: Reminder: API: v2 at 10:30: bring keys\n"
        "22/08/26, 10:31 AM - Marcus: Key:\n"
        "22/08/26, 10:31 AM - Marcus:\n"
        "22/08/26, 10:32 AM - Bob \"Bobby\" Jones: Quote in name: works\n"
    )
    chat = parse_chat_text(raw)
    assert chat.messages[0].sender == "Elena"
    assert chat.messages[0].text == "Reminder: API: v2 at 10:30: bring keys"
    assert chat.messages[1].sender == "Marcus"
    assert chat.messages[1].text == "Key:"
    assert chat.messages[2].sender == "Marcus"
    assert chat.messages[2].text == ""
    assert chat.messages[3].sender == 'Bob "Bobby" Jones'
    assert chat.messages[3].text == "Quote in name: works"


def test_colons_inside_system_notices_not_split_as_sender() -> None:
    raw = (
        '23/08/26, 8:00 AM - Elena changed the subject from "A: B" to "C: D"\n'
        '23/08/26, 8:01 AM - Elena created group "Project: Alpha"\n'
        "23/08/26, 8:02 AM - Elena changed the group description: new rules\n"
        "23/08/26, 8:03 AM - Messages and calls are end-to-end encrypted. Note: tap to learn more.\n"
    )
    chat = parse_chat_text(raw)
    assert chat.participants == []
    assert len(chat.messages) == 4
    assert all(m.msg_type == "system" and m.sender is None for m in chat.messages)


def test_ios_group_prefixed_system_banners() -> None:
    raw = (
        "[03/10/26, 9:14:00 PM] Study Group: \u200eMessages and calls are end-to-end encrypted. No one outside of this chat can read them.\n"
        "[03/10/26, 9:14:01 PM] Study Group: \u200eElena created this group\n"
        "[03/10/26, 9:15:00 PM] Elena: Hey everyone\n"
    )
    chat = parse_chat_text(raw)
    assert chat.messages[0].msg_type == "system"
    assert chat.messages[0].sender is None
    assert chat.messages[1].msg_type == "system"
    assert chat.messages[1].sender is None
    assert chat.messages[2].msg_type == "user"
    assert chat.messages[2].sender == "Elena"
    assert chat.participants == ["Elena"]
    assert "Study Group" not in chat.participants


def test_multiline_with_internal_blank_lines_and_trailing_blank_trim() -> None:
    raw = (
        "25/08/26, 9:00 AM - Elena: Line 1\n"
        "\n"
        "Line 3\n"
        "\n"
        "25/08/26, 9:05 AM - Marcus: Next message\n"
        "\n"
    )
    chat = parse_chat_text(raw)
    assert chat.total_lines == 6
    assert len(chat.messages) == 2

    first = chat.messages[0]
    assert first.line_start == 1
    assert first.line_end == 3
    assert first.text == "Line 1\n\nLine 3"
    assert first.line_end - first.line_start + 1 == len(first.raw_text.split("\n"))

    second = chat.messages[1]
    assert second.line_start == 5
    assert second.line_end == 5
    assert second.text == "Next message"


def test_datelike_prefixes_in_pasted_continuation_lines() -> None:
    raw = (
        "26/08/26, 11:00 AM - Elena: Schedule notes:\n"
        "06/10/26 is the deadline\n"
        "10/11/26 - phase 2\n"
        "[12/11/26] notes\n"
        "99/99/26, 25:99 - fake: msg\n"
        "10/10/26, 14:99 - badminute: msg\n"
        "10/10/26, 13:00 PM - badampm: msg\n"
        "26/08/26, 11:05 AM - Marcus: Got it\n"
    )
    chat = parse_chat_text(raw)
    assert len(chat.messages) == 2
    assert chat.messages[0].line_start == 1
    assert chat.messages[0].line_end == 7
    assert "99/99/26, 25:99 - fake: msg" in chat.messages[0].text
    assert chat.messages[1].line_start == 8
    assert chat.messages[1].sender == "Marcus"


@pytest.mark.parametrize(
    "marker",
    [
        "<Media omitted>",
        "<media omitted>",
        "image omitted",
        "video omitted",
        "audio omitted",
        "document omitted",
        "sticker omitted",
        "GIF omitted",
        "\u200eimage omitted",
    ],
)
def test_media_omitted_and_ios_omitted_variants(marker: str) -> None:
    raw = f"27/08/26, 12:00 PM - Elena: {marker}\n"
    chat = parse_chat_text(raw)
    assert len(chat.messages) == 1
    assert chat.messages[0].msg_type == "media_omitted"
    assert chat.messages[0].sender == "Elena"


def test_file_attached_standalone_vs_captioned_and_quoted_markers() -> None:
    raw = (
        "28/08/26, 1:00 PM - Elena: IMG-20261009-WA0001.jpg (file attached)\n"
        "28/08/26, 1:01 PM - Marcus: <attached: 00001-doc.pdf>\n"
        "28/08/26, 1:02 PM - Zoya: IMG-01.jpg (file attached)\n"
        "Receipt Rs 500\n"
        "28/08/26, 1:03 PM - Elena: Why did you write <Media omitted> or This message was deleted?\n"
    )
    chat = parse_chat_text(raw)
    assert [m.msg_type for m in chat.messages] == [
        "media_omitted",
        "media_omitted",
        "user",
        "user",
    ]
    assert "Receipt Rs 500" in chat.messages[2].text


def test_deleted_message_variants() -> None:
    raw = (
        "29/08/26, 2:00 PM - Elena: This message was deleted\n"
        "29/08/26, 2:01 PM - Marcus: You deleted this message\n"
        "29/08/26, 2:02 PM - Zoya: \u200eThis message was deleted.\n"
        "29/08/26, 2:03 PM - This message was deleted\n"
    )
    chat = parse_chat_text(raw)
    assert [m.msg_type for m in chat.messages] == ["deleted", "deleted", "deleted", "deleted"]
    assert [m.sender for m in chat.messages] == ["Elena", "Marcus", "Zoya", None]


def test_edited_marker_edge_positions() -> None:
    raw = (
        "30/08/26, 3:00 PM - Elena: hello <This message was edited>\n"
        "30/08/26, 3:01 PM - Marcus: line1\n"
        "line2 <This message was edited>\n"
        "30/08/26, 3:02 PM - Zoya: line1\n"
        "line2\n"
        "<This message was edited>\n"
        "30/08/26, 3:03 PM - Elena: <This message was edited> middle <This message was edited> end\n"
    )
    chat = parse_chat_text(raw)
    assert all(m.is_edited is True for m in chat.messages)
    assert chat.messages[0].text == "hello"
    assert chat.messages[1].text == "line1\nline2"
    assert chat.messages[2].text == "line1\nline2"
    assert chat.messages[3].text == "middle end"
    for msg in chat.messages:
        assert "<This message was edited>" not in msg.text
        assert "<This message was edited>" in msg.raw_text


def test_empty_whitespace_and_no_headers_inputs() -> None:
    empty = parse_chat_text("")
    assert empty.total_lines == 0
    assert empty.messages == []
    assert empty.participants == []
    assert len(empty.parse_warnings) >= 1

    ws = parse_chat_text("  \n\n")
    assert ws.total_lines == 2
    assert ws.messages == []
    assert len(ws.parse_warnings) >= 1

    prose = parse_chat_text("just some text\nmore text\n")
    assert prose.total_lines == 2
    assert prose.messages == []
    assert len(prose.parse_warnings) >= 1


def test_leading_orphan_lines_before_first_header() -> None:
    raw = (
        "Exported from chat app\n"
        "Header note\n"
        "14/09/26, 9:00 AM - Elena: Real first message\n"
    )
    chat = parse_chat_text(raw)
    assert chat.total_lines == 3
    assert len(chat.messages) == 1
    assert chat.messages[0].id == 0
    assert chat.messages[0].line_start == 3
    assert chat.messages[0].line_end == 3
    assert len(chat.parse_warnings) >= 2
    assert "Line 1" in chat.parse_warnings[0]


def test_invalid_calendar_date_graceful_iso_none() -> None:
    raw = "31/02/26, 10:00 AM - Elena: Leap test\n"
    chat = parse_chat_text(raw)
    assert len(chat.messages) == 1
    assert chat.messages[0].timestamp_iso is None
    assert chat.messages[0].text == "Leap test"
    assert len(chat.parse_warnings) >= 1


def test_mmdd_vs_ddmm_chat_level_detection_and_monotonic_tiebreaker() -> None:
    mdy_chat = parse_chat_text(
        "10/03/26, 9:00 PM - Elena: Start\n"
        "10/24/26, 9:05 PM - Marcus: Later\n"
    )
    assert mdy_chat.messages[0].timestamp_iso == "2026-10-03T21:00:00"
    assert mdy_chat.messages[1].timestamp_iso == "2026-10-24T21:05:00"

    dmy_chat = parse_chat_text(
        "03/10/26, 9:00 PM - Elena: Start\n"
        "24/10/26, 9:05 PM - Marcus: Later\n"
    )
    assert dmy_chat.messages[0].timestamp_iso == "2026-10-03T21:00:00"
    assert dmy_chat.messages[1].timestamp_iso == "2026-10-24T21:05:00"

    # All dates <= 12: MDY is chronologically monotonic (Jan 10 -> Jan 11 -> Feb 01), DMY has an inversion.
    tiebreak_mdy = parse_chat_text(
        "01/10/26, 9:00 AM - Elena: First\n"
        "01/11/26, 9:00 AM - Marcus: Second\n"
        "02/01/26, 9:00 AM - Zoya: Third\n"
    )
    assert [m.timestamp_iso for m in tiebreak_mdy.messages] == [
        "2026-01-10T09:00:00",
        "2026-01-11T09:00:00",
        "2026-02-01T09:00:00",
    ]

    # Completely ambiguous and monotonic under both -> defaults to DMY.
    tied_default_dmy = parse_chat_text(
        "01/02/26, 9:00 AM - Elena: One\n"
        "03/04/26, 9:00 AM - Marcus: Two\n"
    )
    assert [m.timestamp_iso for m in tied_default_dmy.messages] == [
        "2026-02-01T09:00:00",
        "2026-04-03T09:00:00",
    ]


def test_participants_deterministic_first_seen_order() -> None:
    raw = (
        "15/09/26, 9:00 AM - Elena created group \"Test\"\n"
        "15/09/26, 9:01 AM - Zoya: Hi\n"
        "15/09/26, 9:02 AM - Elena: Hello\n"
        "15/09/26, 9:03 AM - Zoya: How are you?\n"
        "15/09/26, 9:04 AM - Marcus: Great\n"
    )
    chat = parse_chat_text(raw)
    assert chat.participants == ["Zoya", "Elena", "Marcus"]


def test_parse_chat_file_success_str_and_path_and_bom_and_utf16(tmp_path: Path) -> None:
    sample_text = "16/09/26, 9:00 AM - Elena: Hello\n16/09/26, 9:05 AM - Marcus: World\n"
    utf8_file = tmp_path / "export_utf8.txt"
    utf8_file.write_bytes(b"\xef\xbb\xbf" + sample_text.replace("\n", "\r\n").encode("utf-8"))

    from_path = parse_chat_file(utf8_file)
    from_str = parse_chat_file(str(utf8_file))
    assert from_path == from_str
    assert from_path.source_name == "export_utf8.txt"
    assert from_path.parse_warnings == []
    assert len(from_path.messages) == 2

    utf16_file = tmp_path / "export_utf16.txt"
    utf16_file.write_bytes(sample_text.encode("utf-16"))
    from_utf16 = parse_chat_file(utf16_file)
    assert from_utf16.source_name == "export_utf16.txt"
    assert len(from_utf16.messages) == 2
    assert any("UTF-16" in w for w in from_utf16.parse_warnings)


def test_parse_chat_file_missing_and_directory_errors(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError):
        parse_chat_file(missing)

    with pytest.raises(IsADirectoryError):
        parse_chat_file(tmp_path)


def test_parse_chat_file_non_utf8_graceful_fallback(tmp_path: Path) -> None:
    bad_file = tmp_path / "latin_bad.txt"
    bad_file.write_bytes(b"01/02/26, 9:00 AM - Elena: caf\xe9\xff\n")

    chat = parse_chat_file(bad_file)
    assert chat.source_name == "latin_bad.txt"
    assert len(chat.messages) == 1
    assert chat.messages[0].sender == "Elena"
    assert "caf" in chat.messages[0].text
    assert any("non-UTF-8" in w for w in chat.parse_warnings)


def test_parser_has_zero_hardcoded_team_chat_strings() -> None:
    parser_source = (ROOT_DIR / "src" / "parser.py").read_text(encoding="utf-8")
    forbidden = [
        "Aarav",
        "Priya",
        "Rohan",
        "Meera",
        "Kabir",
        "CampusCart",
        "Razorpay",
        "GoDaddy",
        "Namecheap",
    ]
    for token in forbidden:
        assert token not in parser_source, f"Forbidden hardcoded token {token!r} in src/parser.py"

    # Also verify general-purpose parsing on a completely unseen synthetic Hinglish/English chat.
    unseen = (
        "14/10/26, 8:00 PM - Elena: Project kick-off karte hain\n"
        "14/10/26, 8:02 PM - Marcus: Stack FastAPI + SQLite rakhte hain\n"
        "14/10/26, 8:05 PM - Zoya: Done, kal prototype push karungi\n"
    )
    chat = parse_chat_text(unseen, source_name="unseen.txt")
    assert chat.participants == ["Elena", "Marcus", "Zoya"]
    assert len(chat.messages) == 3
    assert chat.parse_warnings == []
