"""Unit tests for core Pydantic v2 data contracts in src/models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import (  # noqa: E402
    ChatMessage,
    DeadlineItem,
    DecisionItem,
    EvidenceRef,
    LoadPathRequest,
    OpenItem,
    ParsedChat,
    ParsedChatSummary,
    ProjectState,
    QARequest,
    QAResponse,
    TaskItem,
)


def _sample_evidence() -> EvidenceRef:
    return EvidenceRef(
        line_start=10,
        line_end=11,
        timestamp="01/01/26, 10:00 AM",
        sender="Alice",
        quote="We will use PostgreSQL.",
    )


def test_chat_message_all_types_and_defaults() -> None:
    user_msg = ChatMessage(
        id=0,
        line_start=1,
        line_end=1,
        timestamp_raw="01/01/26, 9:00 AM",
        timestamp_iso="2026-01-01T09:00:00",
        sender="Alice",
        text="Hello team",
        raw_text="01/01/26, 9:00 AM - Alice: Hello team",
        msg_type="user",
        is_edited=True,
    )
    assert user_msg.is_edited is True
    assert user_msg.sender == "Alice"

    for kind in ("system", "media_omitted", "deleted"):
        msg = ChatMessage(
            id=1,
            line_start=2,
            line_end=2,
            timestamp_raw="01/01/26, 9:01 AM",
            text="",
            raw_text="01/01/26, 9:01 AM - Notice",
            msg_type=kind,
        )
        assert msg.msg_type == kind
        assert msg.is_edited is False
        assert msg.sender is None
        assert msg.timestamp_iso is None


def test_parsed_chat_and_summary_creation() -> None:
    msg = ChatMessage(
        id=0,
        line_start=1,
        line_end=3,
        timestamp_raw="01/01/26, 9:00 AM",
        sender="Alice",
        text="Line 1\nLine 2",
        raw_text="raw",
        msg_type="user",
    )
    chat = ParsedChat(
        source_name="sample.txt",
        messages=[msg],
        participants=["Alice"],
        total_lines=3,
    )
    assert chat.parse_warnings == []

    summary = ParsedChatSummary.from_parsed_chat(chat)
    assert summary.source_name == "sample.txt"
    assert summary.message_count == 1
    assert summary.participants == ["Alice"]
    assert summary.total_lines == 3
    assert summary.parse_warnings == []


def test_qa_state_and_request_models_valid() -> None:
    ev = _sample_evidence()
    answered = QAResponse(
        question="Which DB?",
        answer="PostgreSQL.",
        abstained=False,
        evidence=[ev],
        confidence="high",
        mode="offline",
    )
    abstained = QAResponse(
        question="What is the budget?",
        answer="the chat doesn't say",
        abstained=True,
        evidence=[],
        confidence="low",
        mode="llm",
    )
    assert answered.abstained is False
    assert abstained.abstained is True
    assert abstained.answer == "the chat doesn't say"

    decision = DecisionItem(
        topic="Database",
        current_decision="PostgreSQL",
        status="decided",
        history=["SQLite"],
        evidence=[ev],
    )
    task = TaskItem(
        task="API setup",
        owner=None,
        status="unassigned",
    )
    assert task.notes == ""
    assert task.evidence == []

    open_item = OpenItem(
        item="Pick hosting region",
        category="undecided",
        due_date="2026-02-01",
    )
    deadline = DeadlineItem(
        label="Beta launch",
        current_date="2026-02-15",
        previous_dates=["2026-02-10"],
    )
    state = ProjectState(
        source_name="sample.txt",
        mode="offline",
        decisions=[decision],
        tasks=[task],
        open_items=[open_item],
        deadlines=[deadline],
    )
    assert state.decisions[0].topic == "Database"

    load_req = LoadPathRequest(path="sample.txt")
    assert load_req.path == "sample.txt"

    # QARequest intentionally permits blank strings so FastAPI can return HTTP 400.
    assert QARequest(question="").question == ""
    assert QARequest(question="   ").question == "   "


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": -1, "line_start": 1, "line_end": 1, "msg_type": "user"},
        {"id": 0, "line_start": 0, "line_end": 1, "msg_type": "user"},
        {"id": 0, "line_start": 5, "line_end": 4, "msg_type": "user"},
        {"id": 0, "line_start": 1, "line_end": 1, "msg_type": "unknown"},
    ],
)
def test_chat_message_validation_errors(kwargs: dict) -> None:
    base = {
        "timestamp_raw": "01/01/26, 9:00 AM",
        "text": "hi",
        "raw_text": "hi",
    }
    base.update(kwargs)
    with pytest.raises(ValidationError):
        ChatMessage(**base)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"line_start": 0, "line_end": 1},
        {"line_start": 4, "line_end": 3},
    ],
)
def test_evidence_ref_line_span_validation_errors(kwargs: dict) -> None:
    base = {
        "timestamp": "01/01/26, 9:00 AM",
        "sender": "Alice",
        "quote": "hi",
    }
    base.update(kwargs)
    with pytest.raises(ValidationError):
        EvidenceRef(**base)


def test_literal_and_missing_field_validation_errors() -> None:
    with pytest.raises(ValidationError):
        QAResponse(
            question="Q",
            answer="A",
            abstained=False,
            evidence=[],
            confidence="certain",
            mode="offline",
        )
    with pytest.raises(ValidationError):
        QAResponse(
            question="Q",
            answer="A",
            abstained=False,
            evidence=[],
            confidence="high",
            mode="cloud",
        )
    with pytest.raises(ValidationError):
        DecisionItem(topic="T", current_decision="D", status="rejected")
    with pytest.raises(ValidationError):
        TaskItem(task="T", status="blocked")
    with pytest.raises(ValidationError):
        OpenItem(item="I", category="other")
    with pytest.raises(ValidationError):
        ProjectState(source_name="s.txt", mode="local")

    # Missing required fields
    with pytest.raises(ValidationError):
        ChatMessage(
            id=0,
            line_start=1,
            line_end=1,
            timestamp_raw="t",
            raw_text="r",
            msg_type="user",
        )
    with pytest.raises(ValidationError):
        QAResponse(
            question="Q",
            answer="A",
            abstained=False,
            confidence="high",
            mode="offline",
        )
    with pytest.raises(ValidationError):
        EvidenceRef(line_start=1, line_end=1, timestamp="t", sender="Alice")


def test_mutable_default_isolation_and_summary_copy() -> None:
    c1 = ParsedChat(source_name="a.txt", messages=[], participants=["Alice"], total_lines=0)
    c2 = ParsedChat(source_name="b.txt", messages=[], participants=["Bob"], total_lines=0)
    c1.parse_warnings.append("warn")
    assert c2.parse_warnings == []

    summary = ParsedChatSummary.from_parsed_chat(c1)
    summary.participants.append("Charlie")
    summary.parse_warnings.append("extra")
    assert c1.participants == ["Alice"]
    assert c1.parse_warnings == ["warn"]

    d1 = DecisionItem(topic="T", current_decision="D", status="decided")
    d2 = DecisionItem(topic="T", current_decision="D", status="decided")
    d1.history.append("old")
    d1.evidence.append(_sample_evidence())
    assert d2.history == []
    assert d2.evidence == []

    t1 = TaskItem(task="A", status="pending")
    t2 = TaskItem(task="B", status="pending")
    t1.evidence.append(_sample_evidence())
    assert t2.evidence == []

    o1 = OpenItem(item="X", category="unassigned")
    o2 = OpenItem(item="Y", category="unassigned")
    o1.evidence.append(_sample_evidence())
    assert o2.evidence == []

    dl1 = DeadlineItem(label="D1", current_date="2026-03-01")
    dl2 = DeadlineItem(label="D2", current_date="2026-04-01")
    dl1.previous_dates.append("2026-02-01")
    dl1.evidence.append(_sample_evidence())
    assert dl2.previous_dates == []
    assert dl2.evidence == []

    s1 = ProjectState(source_name="a.txt", mode="offline")
    s2 = ProjectState(source_name="b.txt", mode="offline")
    s1.decisions.append(d1)
    s1.tasks.append(t1)
    s1.open_items.append(o1)
    s1.deadlines.append(dl1)
    assert s2.decisions == []
    assert s2.tasks == []
    assert s2.open_items == []
    assert s2.deadlines == []


def test_json_and_dict_round_trips() -> None:
    ev = _sample_evidence()
    chat = ParsedChat(
        source_name="chat.txt",
        messages=[
            ChatMessage(
                id=0,
                line_start=1,
                line_end=1,
                timestamp_raw="01/01/26, 10:00 AM",
                timestamp_iso="2026-01-01T10:00:00",
                sender="Alice",
                text="We will use PostgreSQL.",
                raw_text="01/01/26, 10:00 AM - Alice: We will use PostgreSQL.",
                msg_type="user",
            )
        ],
        participants=["Alice"],
        total_lines=1,
        parse_warnings=[],
    )
    assert ParsedChat.model_validate(chat.model_dump()) == chat
    assert ParsedChat.model_validate_json(chat.model_dump_json()) == chat

    qa = QAResponse(
        question="Which DB?",
        answer="PostgreSQL.",
        abstained=False,
        evidence=[ev],
        confidence="high",
        mode="offline",
    )
    assert QAResponse.model_validate(qa.model_dump()) == qa
    assert QAResponse.model_validate_json(qa.model_dump_json()) == qa

    state = ProjectState(
        source_name="chat.txt",
        mode="offline",
        decisions=[
            DecisionItem(
                topic="Database",
                current_decision="PostgreSQL",
                status="decided",
                history=["SQLite"],
                evidence=[ev],
            )
        ],
        tasks=[
            TaskItem(
                task="Schema",
                owner="Alice",
                status="in_progress",
                notes="Started",
                evidence=[ev],
            )
        ],
        open_items=[
            OpenItem(
                item="Search feature",
                category="unassigned",
                due_date=None,
                evidence=[ev],
            )
        ],
        deadlines=[
            DeadlineItem(
                label="Demo",
                current_date="2026-02-01",
                previous_dates=["2026-02-05"],
                evidence=[ev],
            )
        ],
    )
    assert ProjectState.model_validate(state.model_dump()) == state
    assert ProjectState.model_validate_json(state.model_dump_json()) == state
