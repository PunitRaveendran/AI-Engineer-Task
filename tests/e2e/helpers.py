from __future__ import annotations

import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _norm_ws(text: str) -> str:
    cleaned = text.replace("\ufeff", "").replace("\u200e", "").replace("\u202f", " ").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def validate_health(data: Any) -> None:
    assert isinstance(data, dict), f"Expected dict for /api/health, got {type(data)}"
    assert data.get("status") == "ok", f"Unexpected health status: {data}"
    assert data.get("mode") in ("llm", "offline"), f"Unexpected mode: {data}"
    assert isinstance(data.get("active_chat"), str) and data["active_chat"].strip() != "", (
        f"Invalid active_chat: {data}"
    )
    assert _is_int(data.get("message_count")) and data["message_count"] >= 0, (
        f"Invalid message_count: {data}"
    )


def validate_parsed_chat(data: Any) -> None:
    assert isinstance(data, dict), f"Expected dict for ParsedChat, got {type(data)}"
    assert isinstance(data.get("source_name"), str) and data["source_name"].strip() != ""
    participants = data.get("participants")
    assert isinstance(participants, list)
    assert all(isinstance(p, str) and p.strip() != "" for p in participants), (
        f"Invalid participants: {participants}"
    )
    assert len(set(participants)) == len(participants), f"Duplicate participants: {participants}"

    total_lines = data.get("total_lines")
    assert _is_int(total_lines) and total_lines >= 0
    assert isinstance(data.get("parse_warnings"), list)
    assert all(isinstance(w, str) for w in data["parse_warnings"])

    messages = data.get("messages")
    assert isinstance(messages, list)
    prev_line_start = 0
    for idx, msg in enumerate(messages):
        assert isinstance(msg, dict)
        assert msg.get("id") == idx, f"Expected id={idx}, got {msg.get('id')}"
        ls = msg.get("line_start")
        le = msg.get("line_end")
        assert _is_int(ls) and _is_int(le)
        assert 1 <= ls <= le <= total_lines, f"Invalid line span {ls}..{le} (total_lines={total_lines})"
        assert ls > prev_line_start, f"line_start not strictly increasing: {prev_line_start} -> {ls}"
        prev_line_start = ls

        assert isinstance(msg.get("timestamp_raw"), str) and msg["timestamp_raw"].strip() != ""
        ts_iso = msg.get("timestamp_iso")
        assert ts_iso is None or isinstance(ts_iso, str)
        msg_type = msg.get("msg_type")
        assert msg_type in ("user", "system", "media_omitted", "deleted"), f"Bad msg_type: {msg_type}"

        sender = msg.get("sender")
        if msg_type == "system":
            assert sender is None or isinstance(sender, str)
        else:
            assert isinstance(sender, str) and sender.strip() != "", f"Missing sender on {msg}"

        assert isinstance(msg.get("text"), str)
        assert isinstance(msg.get("raw_text"), str)
        assert isinstance(msg.get("is_edited"), bool)


def validate_evidence_ref(ev: Any, parsed_chat: dict[str, Any]) -> None:
    assert isinstance(ev, dict), f"Expected dict EvidenceRef, got {type(ev)}"
    total_lines = parsed_chat["total_lines"]
    ls = ev.get("line_start")
    le = ev.get("line_end")
    assert _is_int(ls) and _is_int(le), f"Non-integer line bounds in {ev}"
    assert 1 <= ls <= le <= total_lines, (
        f"EvidenceRef span {ls}..{le} out of bounds 1..{total_lines}: {ev}"
    )
    assert isinstance(ev.get("timestamp"), str) and ev["timestamp"].strip() != "", f"Missing timestamp: {ev}"
    assert isinstance(ev.get("sender"), str) and ev["sender"].strip() != "", f"Missing sender: {ev}"
    assert isinstance(ev.get("quote"), str) and ev["quote"].strip() != "", f"Missing quote: {ev}"

    overlapping = [
        m for m in parsed_chat["messages"]
        if m["line_start"] <= le and m["line_end"] >= ls
    ]
    assert overlapping, f"No message overlaps EvidenceRef {ev}"

    ev_sender = _norm_ws(ev["sender"])
    ev_ts = _norm_ws(ev["timestamp"])
    ev_quote = _norm_ws(ev["quote"])

    grounded = False
    for m in overlapping:
        if m["msg_type"] in ("deleted", "media_omitted"):
            continue
        if m["sender"] is not None:
            m_sender = _norm_ws(m["sender"])
            if ev_sender != m_sender and ev_sender not in m_sender and m_sender not in ev_sender:
                continue
        m_ts_raw = _norm_ws(m["timestamp_raw"])
        m_ts_iso = _norm_ws(m["timestamp_iso"]) if m.get("timestamp_iso") else ""
        if ev_ts != m_ts_raw and ev_ts not in m_ts_raw and m_ts_raw not in ev_ts:
            if not (m_ts_iso and (ev_ts == m_ts_iso or ev_ts in m_ts_iso or m_ts_iso in ev_ts)):
                continue
        m_text = _norm_ws(m["text"])
        m_raw = _norm_ws(m["raw_text"])
        if ev_quote in m_text or ev_quote in m_raw or (m_text and m_text in ev_quote):
            grounded = True
            break

    assert grounded, (
        f"EvidenceRef {ev} not grounded in any valid overlapping message: {overlapping}"
    )


def validate_qa_response(data: Any, parsed_chat: dict[str, Any]) -> None:
    assert isinstance(data, dict), f"Expected dict QAResponse, got {type(data)}"
    assert isinstance(data.get("question"), str)
    assert isinstance(data.get("answer"), str) and data["answer"].strip() != ""
    assert isinstance(data.get("abstained"), bool)
    assert isinstance(data.get("evidence"), list)
    assert data.get("confidence") in ("high", "medium", "low"), f"Invalid confidence: {data}"
    assert data.get("mode") in ("llm", "offline"), f"Invalid mode: {data}"

    normalized_answer = data["answer"].strip().lower()
    if data["abstained"]:
        assert normalized_answer == "the chat doesn't say", (
            f"Abstained response must answer 'the chat doesn't say', got {data['answer']!r}"
        )
        for ev in data["evidence"]:
            validate_evidence_ref(ev, parsed_chat)
    else:
        assert normalized_answer != "the chat doesn't say", (
            "Non-abstained response returned abstention text"
        )
        assert len(data["evidence"]) >= 1, f"Non-abstained QAResponse missing evidence: {data}"
        for ev in data["evidence"]:
            validate_evidence_ref(ev, parsed_chat)


def _validate_state_structure(data: Any, parsed_chat: dict[str, Any] | None = None) -> None:
    assert isinstance(data, dict), f"Expected dict ProjectState, got {type(data)}"
    assert isinstance(data.get("source_name"), str) and data["source_name"].strip() != ""
    assert data.get("mode") in ("llm", "offline")

    decisions = data.get("decisions")
    tasks = data.get("tasks")
    open_items = data.get("open_items")
    deadlines = data.get("deadlines")
    assert isinstance(decisions, list)
    assert isinstance(tasks, list)
    assert isinstance(open_items, list)
    assert isinstance(deadlines, list)

    for d in decisions:
        assert isinstance(d, dict)
        assert isinstance(d.get("topic"), str) and d["topic"].strip() != ""
        assert isinstance(d.get("current_decision"), str) and d["current_decision"].strip() != ""
        assert d.get("status") in ("decided", "tentative", "open")
        assert isinstance(d.get("history"), list) and all(isinstance(h, str) for h in d["history"])
        assert isinstance(d.get("evidence"), list)
        if parsed_chat is not None:
            for ev in d["evidence"]:
                validate_evidence_ref(ev, parsed_chat)

    for t in tasks:
        assert isinstance(t, dict)
        assert isinstance(t.get("task"), str) and t["task"].strip() != ""
        assert t.get("owner") is None or isinstance(t["owner"], str)
        assert t.get("status") in ("done", "in_progress", "pending", "unassigned")
        assert isinstance(t.get("notes"), str)
        assert isinstance(t.get("evidence"), list)
        if parsed_chat is not None:
            for ev in t["evidence"]:
                validate_evidence_ref(ev, parsed_chat)

    for o in open_items:
        assert isinstance(o, dict)
        assert isinstance(o.get("item"), str) and o["item"].strip() != ""
        assert o.get("category") in ("unassigned", "undecided", "upcoming_event")
        assert o.get("due_date") is None or isinstance(o["due_date"], str)
        assert isinstance(o.get("evidence"), list)
        if parsed_chat is not None:
            for ev in o["evidence"]:
                validate_evidence_ref(ev, parsed_chat)

    for dl in deadlines:
        assert isinstance(dl, dict)
        assert isinstance(dl.get("label"), str) and dl["label"].strip() != ""
        assert isinstance(dl.get("current_date"), str) and dl["current_date"].strip() != ""
        assert isinstance(dl.get("previous_dates"), list) and all(isinstance(p, str) for p in dl["previous_dates"])
        assert isinstance(dl.get("evidence"), list)
        if parsed_chat is not None:
            for ev in dl["evidence"]:
                validate_evidence_ref(ev, parsed_chat)


def validate_project_state(data: Any, parsed_chat: dict[str, Any]) -> None:
    _validate_state_structure(data, parsed_chat=parsed_chat)


def validate_load_or_upload_response(data: Any) -> None:
    assert isinstance(data, dict), f"Expected dict load/upload response, got {type(data)}"
    assert "chat" in data and "state" in data, f"Missing 'chat' or 'state' keys: {data.keys()}"
    chat = data["chat"]
    assert isinstance(chat, dict)
    assert isinstance(chat.get("source_name"), str) and chat["source_name"].strip() != ""
    assert isinstance(chat.get("participants"), list)
    assert _is_int(chat.get("total_lines")) and chat["total_lines"] >= 0
    if "message_count" in chat:
        assert _is_int(chat["message_count"]) and chat["message_count"] >= 0
    elif "messages" in chat:
        assert isinstance(chat["messages"], list)
    else:
        raise AssertionError(f"ParsedChatSummary missing message_count/messages: {chat}")

    state = data["state"]
    _validate_state_structure(state, parsed_chat=None)
    assert state["source_name"] == chat["source_name"], (
        f"State source_name {state['source_name']!r} != chat source_name {chat['source_name']!r}"
    )
