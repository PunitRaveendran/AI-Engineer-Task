"""Comprehensive unit and integration tests for M3 reasoning pipeline."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm_client import LLMClient, LLMConfig, get_active_mode  # noqa: E402
from src.models import (  # noqa: E402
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
from src.parser import parse_chat_file, parse_chat_text  # noqa: E402
from src.qa_engine import answer_question  # noqa: E402
from src.retriever import (  # noqa: E402
    format_message_for_prompt,
    format_transcript,
    get_factual_messages,
    normalize_hinglish_tokens,
    retrieve_context,
    score_messages,
)
from src.state_extractor import extract_project_state  # noqa: E402
from src.verifier import (  # noqa: E402
    ABSTENTION_ANSWER,
    make_evidence_ref,
    verify_evidence_ref,
    verify_project_state,
    verify_qa_response,
)

TEAM_CHAT_PATH = ROOT_DIR / "data" / "team_chat.txt"


def _mock_openai_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


# ---------------------------------------------------------------------------
# 1. LLMClient & .env Config Tests
# ---------------------------------------------------------------------------


def test_llm_config_from_env_and_mode_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("LLM_PROVIDER", "LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)

    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    cfg = LLMConfig.from_env(empty_env)
    assert cfg.provider == "auto"
    assert cfg.api_key is None
    assert get_active_mode(cfg) == "offline"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=auto\n"
        "LLM_API_KEY=sk-test-12345\n"
        "LLM_BASE_URL=https://example.invalid/v1\n"
        "LLM_MODEL=gpt-4o-mini\n",
        encoding="utf-8",
    )
    cfg_key = LLMConfig.from_env(env_file)
    assert cfg_key.api_key == "sk-test-12345"
    assert cfg_key.base_url == "https://example.invalid/v1"
    assert get_active_mode(cfg_key) == "llm"

    # override=False: existing process env takes precedence over .env
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    cfg_override = LLMConfig.from_env(env_file)
    assert cfg_override.provider == "offline"
    assert get_active_mode(cfg_override) == "offline"

    # OPENAI_API_KEY fallback when LLM_API_KEY is unset
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fallback")
    cfg_openai_key = LLMConfig.from_env(empty_env)
    assert cfg_openai_key.api_key == "sk-openai-fallback"
    assert get_active_mode(cfg_openai_key) == "llm"


def test_llm_client_complete_json_fenced_retry_and_fallback() -> None:
    # 1. Valid fenced JSON
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _mock_openai_response(
        '```json\n{"ok": true, "value": 42}\n```'
    )
    client = LLMClient(
        config=LLMConfig(provider="auto", api_key="sk-secret-key"),
        client=mock_sdk,
    )
    assert client.get_active_mode() == "llm"
    out = client.complete_json("sys", "usr")
    assert out == {"ok": True, "value": 42}
    assert client.last_error is None

    # 2. BadRequestError mentioning response_format retries once without response_format
    class BadRequestError(Exception):
        pass

    mock_retry_sdk = MagicMock()
    mock_retry_sdk.chat.completions.create.side_effect = [
        BadRequestError("response_format json_object is not supported by this model"),
        _mock_openai_response('{"retried": true}'),
    ]
    retry_client = LLMClient(
        config=LLMConfig(provider="openai", api_key="sk-secret-key"),
        client=mock_retry_sdk,
    )
    out_retry = retry_client.complete_json("sys", "usr")
    assert out_retry == {"retried": True}
    assert mock_retry_sdk.chat.completions.create.call_count == 2
    second_kwargs = mock_retry_sdk.chat.completions.create.call_args_list[1].kwargs
    assert "response_format" not in second_kwargs

    # 3. Runtime/network error returns None and sanitizes API key in last_error
    mock_err_sdk = MagicMock()
    mock_err_sdk.chat.completions.create.side_effect = RuntimeError(
        "Auth failed for sk-secret-key"
    )
    err_client = LLMClient(
        config=LLMConfig(provider="openai", api_key="sk-secret-key"),
        client=mock_err_sdk,
    )
    assert err_client.complete_json("sys", "usr") is None
    assert err_client.last_error is not None
    assert "sk-secret-key" not in err_client.last_error
    assert "[REDACTED]" in err_client.last_error

    # 4. Malformed JSON returns None gracefully
    mock_bad_json = MagicMock()
    mock_bad_json.chat.completions.create.return_value = _mock_openai_response(
        "not json at all"
    )
    bad_json_client = LLMClient(
        config=LLMConfig(provider="openai", api_key="sk-secret-key"),
        client=mock_bad_json,
    )
    assert bad_json_client.complete_json("sys", "usr") is None
    assert bad_json_client.last_error is not None


# ---------------------------------------------------------------------------
# 2. Retriever Tests
# ---------------------------------------------------------------------------


def test_retriever_filtering_formatting_and_budget_windowing() -> None:
    raw = (
        "01/02/26, 9:00 AM - Messages and calls are end-to-end encrypted.\n"
        "01/02/26, 9:01 AM - Alice: <Media omitted>\n"
        "01/02/26, 9:02 AM - Bob: This message was deleted\n"
        "01/02/26, 9:03 AM - Alice: Cache layer ke liye Redis rakhte hain?\n"
        "01/02/26, 9:04 AM - Bob: haan Redis final\n"
        "01/02/26, 9:05 AM - Carol: unrelated chatter about lunch and snacks\n"
        "01/02/26, 9:06 AM - Dave: more unrelated chatter about weekend movies\n"
        "01/02/26, 9:07 AM - Carol: extra noise message about weather today\n"
    )
    chat = parse_chat_text(raw, source_name="cache_chat.txt")
    factual = get_factual_messages(chat)
    assert len(factual) == 5
    assert all(m.msg_type == "user" for m in factual)

    formatted = format_message_for_prompt(factual[0])
    assert formatted == "[L4-L4] 01/02/26, 9:03 AM - Alice: Cache layer ke liye Redis rakhte hain?"
    assert "[L4-L4]" in format_transcript(factual)

    # Small budget triggers top-k + neighbor windowing
    res = retrieve_context(chat, "Cache decision kya hua?", max_chars=220, top_k=1, window_radius=1)
    assert res.used_full_context is False
    ids = [m.id for m in res.messages]
    assert ids == sorted(ids)
    assert factual[0].id in ids
    assert factual[1].id in ids  # short confirmation "haan Redis final" linked!

    # Full context when within budget
    full_res = retrieve_context(chat, "Cache", max_chars=10000)
    assert full_res.used_full_context is True
    assert len(full_res.messages) == 5


def test_hinglish_normalization_preserves_negations_and_interrogatives() -> None:
    tokens = normalize_hinglish_tokens("Auth kaun kar raha hai abhi, khatam nahi hua?")
    assert "who" in tokens
    assert "done" in tokens
    assert "not" in tokens
    assert "nahi" in tokens
    assert "kaun" in tokens

    # Empty corpus / punctuation-only scoring safety
    empty_scores = score_messages([], "who")
    assert empty_scores == {}


# ---------------------------------------------------------------------------
# 3. Verifier Tests
# ---------------------------------------------------------------------------


def test_verifier_blocks_invalid_deleted_media_system_and_hallucinations() -> None:
    raw = (
        "01/02/26, 9:00 AM - Messages and calls are end-to-end encrypted.\n"
        "01/02/26, 9:01 AM - Alice: <Media omitted>\n"
        "01/02/26, 9:02 AM - Bob: This message was deleted\n"
        "01/02/26, 9:03 AM - Alice: Line one\nLine two <This message was edited>\n"
    )
    chat = parse_chat_text(raw, source_name="verify.txt")
    sys_msg, media_msg, del_msg, user_msg = chat.messages
    assert sys_msg.sender is None

    # Valid multi-line & NBSP timestamp normalization
    valid_ref = EvidenceRef(
        line_start=4,
        line_end=5,
        timestamp="01/02/26,\u202f9:03\u00a0AM",
        sender="alice",
        quote="Line one Line two",
    )
    verified = verify_evidence_ref(valid_ref, chat)
    assert verified is not None
    assert verified.sender == "Alice"
    assert verified.timestamp == "01/02/26, 9:03 AM"

    # Rejects out-of-range, wrong sender, wrong timestamp, non-verbatim quote
    assert verify_evidence_ref(valid_ref.model_copy(update={"line_end": 99}), chat) is None
    assert verify_evidence_ref(valid_ref.model_copy(update={"sender": "Bob"}), chat) is None
    assert verify_evidence_ref(valid_ref.model_copy(update={"timestamp": "01/02/26, 9:04 AM"}), chat) is None
    assert verify_evidence_ref(valid_ref.model_copy(update={"quote": "invented text"}), chat) is None

    # Rejects deleted, media_omitted, and system (without allow_system) cleanly with no AttributeError
    assert verify_evidence_ref(
        EvidenceRef(
            line_start=media_msg.line_start,
            line_end=media_msg.line_end,
            timestamp=media_msg.timestamp_raw,
            sender="Alice",
            quote="<Media omitted>",
        ),
        chat,
    ) is None
    assert verify_evidence_ref(
        EvidenceRef(
            line_start=del_msg.line_start,
            line_end=del_msg.line_end,
            timestamp=del_msg.timestamp_raw,
            sender="Bob",
            quote="This message was deleted",
        ),
        chat,
    ) is None
    assert verify_evidence_ref(
        EvidenceRef(
            line_start=sys_msg.line_start,
            line_end=sys_msg.line_end,
            timestamp=sys_msg.timestamp_raw,
            sender="System",
            quote="Messages and calls",
        ),
        chat,
        allow_system=False,
    ) is None
    allowed_sys = verify_evidence_ref(
        EvidenceRef(
            line_start=sys_msg.line_start,
            line_end=sys_msg.line_end,
            timestamp=sys_msg.timestamp_raw,
            sender="System",
            quote="Messages and calls",
        ),
        chat,
        allow_system=True,
    )
    assert allowed_sys is not None and allowed_sys.sender == "System"

    # verify_qa_response forces ABSTENTION_ANSWER when evidence empties
    bad_qa = QAResponse(
        question="What was deleted?",
        answer="It was a password.",
        abstained=False,
        evidence=[
            EvidenceRef(
                line_start=3,
                line_end=3,
                timestamp="01/02/26, 9:02 AM",
                sender="Bob",
                quote="This message was deleted",
            )
        ],
        confidence="high",
        mode="llm",
    )
    enforced = verify_qa_response(bad_qa, chat)
    assert enforced.abstained is True
    assert enforced.answer == ABSTENTION_ANSWER
    assert enforced.evidence == []
    assert enforced.confidence == "low"

    # verify_project_state drops items without verified evidence
    valid_ev = make_evidence_ref(user_msg)
    bad_ev = EvidenceRef(line_start=99, line_end=99, timestamp="bad", sender="Nobody", quote="fake")
    raw_state = ProjectState(
        source_name="verify.txt",
        mode="offline",
        decisions=[
            DecisionItem(topic="Good", current_decision="A", status="decided", evidence=[valid_ev]),
            DecisionItem(topic="Fake", current_decision="B", status="decided", evidence=[bad_ev]),
        ],
        tasks=[
            TaskItem(task="Real", owner="Alice", status="done", evidence=[valid_ev]),
            TaskItem(task="Ghost", owner="Bob", status="done", evidence=[]),
        ],
        open_items=[OpenItem(item="Fake open", category="undecided", evidence=[bad_ev])],
        deadlines=[DeadlineItem(label="Fake dl", current_date="10 Jan", evidence=[bad_ev])],
    )
    verified_state = verify_project_state(raw_state, chat)
    assert len(verified_state.decisions) == 1
    assert verified_state.decisions[0].topic == "Good"
    assert len(verified_state.tasks) == 1
    assert verified_state.tasks[0].task == "Real"
    assert verified_state.open_items == []
    assert verified_state.deadlines == []


# ---------------------------------------------------------------------------
# 4. Offline Q&A & Abstention Traps on data/team_chat.txt
# ---------------------------------------------------------------------------


def test_offline_qa_on_team_chat_and_abstention_traps() -> None:
    chat = parse_chat_file(TEAM_CHAT_PATH)
    offline_client = LLMClient(config=LLMConfig(provider="offline"))

    # Payment reversal -> Razorpay test mode
    q_pay = answer_question(chat, "What is the final decision on payments?", llm_client=offline_client)
    assert q_pay.abstained is False
    assert q_pay.mode == "offline"
    assert "razorpay" in q_pay.answer.lower()
    assert len(q_pay.evidence) >= 1

    # Hinglish deployment owner ("Main - deployment") -> Aarav
    q_deploy = answer_question(chat, "Deployment kaun kar raha hai?", llm_client=offline_client)
    assert q_deploy.abstained is False
    assert "aarav" in q_deploy.answer.lower()
    assert len(q_deploy.evidence) >= 1

    # Auth handoff -> Kabir
    q_auth = answer_question(chat, "Who owns auth currently?", llm_client=offline_client)
    assert q_auth.abstained is False
    assert "kabir" in q_auth.answer.lower()
    assert len(q_auth.evidence) >= 1

    # Demo deadline -> 26 Nov; Report deadline -> 23 Nov
    q_demo = answer_question(chat, "When is demo day?", llm_client=offline_client)
    assert q_demo.abstained is False
    assert "26 nov" in q_demo.answer.lower()

    q_report = answer_question(chat, "Report deadline kab hai?", llm_client=offline_client)
    assert q_report.abstained is False
    assert "23 nov" in q_report.answer.lower()

    # Unassigned search
    q_search = answer_question(chat, "What task is still unassigned?", llm_client=offline_client)
    assert q_search.abstained is False
    assert "search" in q_search.answer.lower()

    # Domain registrar -> Namecheap / Rs 650
    q_domain = answer_question(chat, "Which domain registrar did they use and for how much?", llm_client=offline_client)
    assert q_domain.abstained is False
    assert "namecheap" in q_domain.answer.lower()
    assert "650" in q_domain.answer

    # Database & participant task lookup
    q_db = answer_question(chat, "What database are they using?", llm_client=offline_client)
    assert q_db.abstained is False
    assert "postgres" in q_db.answer.lower()

    q_aarav = answer_question(chat, "What is Aarav working on?", llm_client=offline_client)
    assert q_aarav.abstained is False
    assert "deploy" in q_aarav.answer.lower()

    # Traps -> "the chat doesn't say"
    traps = [
        "",
        "   ",
        "Who is the project mentor?",
        "What is the total project budget?",
        "What was in the deleted message?",
        "What was shown on the receipt?",
        "What did the schema diagram look like?",
        "Which logo option was finalized?",
        "Logo decide hua kya?",
    ]
    for trap in traps:
        resp = answer_question(chat, trap, llm_client=offline_client)
        assert resp.abstained is True, f"Expected abstention for trap {trap!r}, got {resp.answer!r}"
        assert resp.answer == ABSTENTION_ANSWER
        assert resp.evidence == []
        assert resp.confidence == "low"


# ---------------------------------------------------------------------------
# 5. Mocked LLM Q&A & Hallucination Blocking
# ---------------------------------------------------------------------------


def test_llm_qa_grounded_hallucination_blocking_and_fallback() -> None:
    chat = parse_chat_file(TEAM_CHAT_PATH)

    # Grounded LLM citation passes verification
    mock_ok = MagicMock()
    mock_ok.chat.completions.create.return_value = _mock_openai_response(
        '{"abstained": false, "answer": "Namecheap at Rs 650.", "confidence": "high", '
        '"citations": [{"line_start": 43, "line_end": 43, "timestamp": "16/10/26, 9:41 PM", '
        '"sender": "Aarav", "quote": "Namecheap pe Rs 650"}]}'
    )
    ok_client = LLMClient(config=LLMConfig(provider="openai", api_key="sk-test"), client=mock_ok)
    res_ok = answer_question(chat, "Where did they buy the domain?", llm_client=ok_client)
    assert res_ok.mode == "llm"
    assert res_ok.abstained is False
    assert res_ok.answer == "Namecheap at Rs 650."
    assert len(res_ok.evidence) == 1
    assert res_ok.evidence[0].line_start == 43

    # Hallucinated / deleted citation is blocked by verifier -> forced abstention
    mock_bad = MagicMock()
    mock_bad.chat.completions.create.return_value = _mock_openai_response(
        '{"abstained": false, "answer": "Invented secret.", "confidence": "high", '
        '"citations": [{"line_start": 47, "line_end": 47, "timestamp": "16/10/26, 9:55 PM", '
        '"sender": "Aarav", "quote": "This message was deleted"}]}'
    )
    bad_client = LLMClient(config=LLMConfig(provider="openai", api_key="sk-test"), client=mock_bad)
    res_bad = answer_question(chat, "What was deleted?", llm_client=bad_client)
    assert res_bad.abstained is True
    assert res_bad.answer == ABSTENTION_ANSWER
    assert res_bad.evidence == []

    # LLM failure falls back cleanly to offline pipeline
    mock_fail = MagicMock()
    mock_fail.chat.completions.create.side_effect = TimeoutError("upstream timeout")
    fail_client = LLMClient(config=LLMConfig(provider="openai", api_key="sk-test"), client=mock_fail)
    res_fb = answer_question(chat, "When is demo day?", llm_client=fail_client)
    assert res_fb.mode == "offline"
    assert res_fb.abstained is False
    assert "26 nov" in res_fb.answer.lower()


# ---------------------------------------------------------------------------
# 6. extract_project_state on data/team_chat.txt + >=2 Unseen Synthetic Chats
# ---------------------------------------------------------------------------


def test_extract_project_state_on_team_chat() -> None:
    chat = parse_chat_file(TEAM_CHAT_PATH)
    offline_client = LLMClient(config=LLMConfig(provider="offline"))
    state = extract_project_state(chat, llm_client=offline_client)

    assert state.mode == "offline"
    assert state.source_name == "team_chat.txt"

    # Payment decision reversed back to Razorpay test mode with history
    pay_decs = [d for d in state.decisions if "razorpay" in d.current_decision.lower() or "payment" in d.topic.lower()]
    assert pay_decs, f"Missing payment decision in {state.decisions}"
    assert any(d.status == "decided" and "razorpay" in d.current_decision.lower() for d in pay_decs)
    assert any(len(d.history) >= 1 for d in pay_decs)

    # Tasks: Aarav owns deployment, Kabir owns auth & chat & payments, search is unassigned, tests pending
    tasks_by_name = {t.task.lower(): t for t in state.tasks}
    assert any("deploy" in k and t.owner == "Aarav" for k, t in tasks_by_name.items())
    assert any("auth" in k and t.owner == "Kabir" and t.status == "done" for k, t in tasks_by_name.items())
    assert any("search" in k and t.owner is None and t.status == "unassigned" for k, t in tasks_by_name.items())
    assert any("test" in k and t.status == "pending" for k, t in tasks_by_name.items())

    # Open items include unassigned search
    assert any(oi.category == "unassigned" and "search" in oi.item.lower() for oi in state.open_items)

    # Deadlines: Demo day -> 26 Nov (with 4 Dec, 27 Nov in previous_dates); Report -> 23 Nov
    demo_dls = [dl for dl in state.deadlines if "demo" in dl.label.lower()]
    assert demo_dls, f"Missing demo deadline in {state.deadlines}"
    assert "26 nov" in demo_dls[0].current_date.lower()
    prev_joined = " ".join(demo_dls[0].previous_dates).lower()
    assert "4 dec" in prev_joined and "27 nov" in prev_joined

    report_dls = [dl for dl in state.deadlines if "report" in dl.label.lower()]
    assert report_dls and "23 nov" in report_dls[0].current_date.lower()


def test_generalization_on_unseen_synthetic_chats() -> None:
    # Synthetic Chat 1: iOS format, completely unseen participants/topics, reversed decision, handoff, shifted deadline
    ios_chat_text = (
        "[14/03/26, 10:00:00] Elena: Let's kick off ClimateTrack.\n"
        "[14/03/26, 10:02:00] Marcus: For telemetry queue, use RabbitMQ. final\n"
        "[14/03/26, 10:05:00] Elena: Task split:\n"
        "Marcus - sensor ingestion\n"
        "Main - alert engine\n"
        "Sana - dashboard charts\n"
        "[14/03/26, 10:06:00] Marcus: ok\n"
        "[15/03/26, 14:00:00] Sana: Audit milestone 12 Apr\n"
        "[16/03/26, 09:30:00] Marcus: RabbitMQ drop. NATS JetStream final\n"
        "[16/03/26, 09:35:00] Marcus: sensor ingestion Sana le sakta hai? I'm overloaded\n"
        "[16/03/26, 09:37:00] Sana: haan le leti hoon\n"
        "[17/03/26, 11:00:00] Elena: Audit milestone prepone kar diya. ab 08 Apr\n"
        "[17/03/26, 11:05:00] Sana: alert engine ka kya? abhi bhi pending\n"
    )
    chat1 = parse_chat_text(ios_chat_text, source_name="climatetrack_ios.txt")
    offline = LLMClient(config=LLMConfig(provider="offline"))

    state1 = extract_project_state(chat1, llm_client=offline)
    assert any("nats" in d.current_decision.lower() and any("rabbitmq" in h.lower() for h in d.history) for d in state1.decisions)
    assert any("alert" in t.task.lower() and t.owner == "Elena" for t in state1.tasks)
    assert any("ingestion" in t.task.lower() and t.owner == "Sana" for t in state1.tasks)
    audit_dl = [dl for dl in state1.deadlines if "audit" in dl.label.lower()]
    assert audit_dl and "08 apr" in audit_dl[0].current_date.lower()
    assert any("12 apr" in p.lower() for p in audit_dl[0].previous_dates)

    q1 = answer_question(chat1, "Which queue system is final?", llm_client=offline)
    assert not q1.abstained and "nats" in q1.answer.lower()
    q1_owner = answer_question(chat1, "Who owns alert engine?", llm_client=offline)
    assert not q1_owner.abstained and "elena" in q1_owner.answer.lower()
    q1_trap = answer_question(chat1, "What is the cloud monthly cost?", llm_client=offline)
    assert q1_trap.abstained and q1_trap.answer == ABSTENTION_ANSWER

    # Synthetic Chat 2: 24h Android format, Hinglish "Main", unassigned task, tentative/open visual, deleted/media traps
    android_24h_text = (
        "20/05/26, 18:10 - Vikram: Task split karte hain:\n"
        "Nisha - billing API\n"
        "Main - mobile sync\n"
        "20/05/26, 18:12 - Nisha: billing API done, merged\n"
        "20/05/26, 18:15 - Tarun: notification service koi aur le lo please\n"
        "20/05/26, 18:16 - Nisha: <Media omitted>\n"
        "20/05/26, 18:17 - Nisha: banner ke liye 2 options bheje hain\n"
        "20/05/26, 18:18 - Vikram: This message was deleted\n"
    )
    chat2 = parse_chat_text(android_24h_text, source_name="sync_24h.txt")
    state2 = extract_project_state(chat2, llm_client=offline)

    assert any("mobile sync" in t.task.lower() and t.owner == "Vikram" for t in state2.tasks)
    assert any("billing" in t.task.lower() and t.owner == "Nisha" and t.status == "done" for t in state2.tasks)
    assert any("notification" in t.task.lower() and t.status == "unassigned" and t.owner is None for t in state2.tasks)

    q2_banner = answer_question(chat2, "Which banner option was finalized?", llm_client=offline)
    assert q2_banner.abstained and q2_banner.answer == ABSTENTION_ANSWER
    q2_del = answer_question(chat2, "What was in the deleted message?", llm_client=offline)
    assert q2_del.abstained and q2_del.answer == ABSTENTION_ANSWER


def test_llm_extract_project_state_verification_and_fallback() -> None:
    chat = parse_chat_file(TEAM_CHAT_PATH)

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _mock_openai_response(
        '{"decisions": ['
        '{"topic": "Domain", "current_decision": "Namecheap", "status": "decided", "history": ["GoDaddy"], '
        '"evidence": [{"line_start": 43, "line_end": 43, "timestamp": "16/10/26, 9:41 PM", "sender": "Aarav", "quote": "Namecheap pe Rs 650"}]},'
        '{"topic": "Fake", "current_decision": "Hallucinated", "status": "decided", "history": [], '
        '"evidence": [{"line_start": 999, "line_end": 999, "timestamp": "bad", "sender": "Ghost", "quote": "nope"}]}'
        '], "tasks": [], "open_items": [], "deadlines": []}'
    )
    client = LLMClient(config=LLMConfig(provider="openai", api_key="sk-test"), client=mock_sdk)
    state = extract_project_state(chat, llm_client=client)
    assert state.mode == "llm"
    assert len(state.decisions) == 1
    assert state.decisions[0].topic == "Domain"

    # Error fallback
    mock_err = MagicMock()
    mock_err.chat.completions.create.side_effect = RuntimeError("down")
    err_client = LLMClient(config=LLMConfig(provider="openai", api_key="sk-test"), client=mock_err)
    fb_state = extract_project_state(chat, llm_client=err_client)
    assert fb_state.mode == "offline"
    assert len(fb_state.tasks) >= 3


# ---------------------------------------------------------------------------
# 7. Static AST/Regex Zero-Hardcoding Scan Across src/*.py
# ---------------------------------------------------------------------------


def test_zero_hardcoded_team_chat_tokens_in_src() -> None:
    forbidden_tokens = [
        "Aarav",
        "Priya",
        "Rohan",
        "Meera",
        "Kabir",
        "CampusCart",
        "Razorpay",
        "GoDaddy",
        "Namecheap",
        "Django",
        "Postgres",
        "Firebase",
        "SQLite",
        "Render",
        "Railway",
        "auth-wip",
        "26 Nov",
        "27 Nov",
        "23 Nov",
        "4 Dec",
        "1 Dec",
        "24 Nov",
        "15 Nov",
        "14 Nov",
        "Rs 650",
        "Rs 800",
    ]
    src_files = [
        ROOT_DIR / "src" / name
        for name in (
            "models.py",
            "parser.py",
            "llm_client.py",
            "retriever.py",
            "verifier.py",
            "qa_engine.py",
            "state_extractor.py",
        )
    ]
    assert all(p.exists() for p in src_files)

    for py_file in src_files:
        source = py_file.read_text(encoding="utf-8")
        # Raw substring scan
        for tok in forbidden_tokens:
            assert tok.lower() not in source.lower(), (
                f"Forbidden chat-specific token {tok!r} found in {py_file.name}"
            )
        # AST string-literal scan
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val_low = node.value.lower()
                for tok in forbidden_tokens:
                    assert tok.lower() not in val_low, (
                        f"Forbidden literal {tok!r} in AST of {py_file.name}: {node.value!r}"
                    )
