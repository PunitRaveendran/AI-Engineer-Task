from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .helpers import (
    E2E_FIXTURES_DIR,
    REPO_ROOT,
    validate_health,
    validate_load_or_upload_response,
    validate_parsed_chat,
    validate_project_state,
    validate_qa_response,
)

if TYPE_CHECKING:
    from .conftest import ServerHandle


def _ask(client: Any, question: str) -> dict[str, Any]:
    resp = client.post("/api/qa", json={"question": question})
    assert resp.status_code == 200, f"POST /api/qa failed ({resp.status_code}): {resp.text}"
    return resp.json()


# 1. CLI invalid chat path
def test_cli_invalid_chat_path_exits_nonzero(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_chat_file.txt"
    proc = subprocess.run(
        [sys.executable, "run.py", "--chat", str(missing), "--no-browser"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode != 0, "Expected non-zero exit code for missing --chat path"
    combined = (proc.stderr + "\n" + proc.stdout).strip()
    assert combined != "", "Expected readable error output on missing --chat path"
    assert any(tok in combined.lower() for tok in ("not found", "exist", "missing", "error", "no such")), (
        f"Error output did not mention missing file: {combined!r}"
    )


# 2. CLI default launch + /api/health + GET / UI + static assets
def test_cli_launch_default_and_health_ui(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory(omit_chat_flag=True)

    health_resp = handle.client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    validate_health(health)
    assert health["mode"] == "offline"
    assert health["message_count"] > 0
    assert "team_chat.txt" in health["active_chat"]

    ui_resp = handle.client.get("/")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers.get("content-type", "").lower()
    html = ui_resp.text
    assert len(html.strip()) > 100

    assets = re.findall(r"""(?:href|src)=["']([^"']*?/static/[^"']+)["']""", html)
    asset_texts: list[str] = []
    for asset_path in assets:
        asset_resp = handle.client.get(asset_path)
        assert asset_resp.status_code == 200, f"Static asset {asset_path} returned {asset_resp.status_code}"
        assert asset_resp.text.strip() != "", f"Static asset {asset_path} was empty"
        asset_texts.append(asset_resp.text)

    ui_bundle = (html + "\n" + "\n".join(asset_texts)).lower()
    assert any(k in ui_bundle for k in ("/api/qa", "q&amp;a", "q&a", "question", "qa")), (
        "Expected Q&A UI control/endpoint in index HTML or static assets"
    )
    assert any(k in ui_bundle for k in ("/api/state", "state")), (
        "Expected project state UI control/endpoint in index HTML or static assets"
    )
    assert any(k in ui_bundle for k in ("/api/upload", "upload", 'type="file"', "type='file'")), (
        "Expected file upload UI control/endpoint in index HTML or static assets"
    )


# 3. /api/messages parsing & classification on data/team_chat.txt
def test_messages_parsing_and_classification(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    resp = handle.client.get("/api/messages")
    assert resp.status_code == 200
    parsed = resp.json()
    validate_parsed_chat(parsed)

    assert parsed["total_lines"] == 107
    assert len(parsed["messages"]) > 80
    assert {"Aarav", "Priya", "Rohan", "Meera", "Kabir"}.issubset(set(parsed["participants"]))

    by_line = {m["line_start"]: m for m in parsed["messages"]}
    assert 17 in by_line
    multiline_msg = by_line[17]
    assert multiline_msg["line_end"] == 22
    assert multiline_msg["sender"] == "Aarav"
    assert multiline_msg["msg_type"] == "user"
    for expected_line in ("Rohan", "Priya", "Meera", "Kabir", "Main - deployment"):
        assert expected_line in multiline_msg["text"]

    for sys_line in (1, 2, 3):
        assert by_line[sys_line]["msg_type"] == "system"
        assert by_line[sys_line]["sender"] is None

    for media_line in (29, 46, 61, 104):
        assert by_line[media_line]["msg_type"] == "media_omitted"

    assert by_line[47]["msg_type"] == "deleted"

    edited_msg = by_line[41]
    assert edited_msg["is_edited"] is True
    assert "<This message was edited>" not in edited_msg["text"]


# 4. English and Hinglish Q&A with verified EvidenceRef
def test_qa_english_and_hinglish_with_evidence(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    parsed = handle.client.get("/api/messages").json()

    qa_en = _ask(handle.client, "What backend and frontend stack did the team choose?")
    validate_qa_response(qa_en, parsed)
    assert qa_en["abstained"] is False
    assert "django" in qa_en["answer"].lower()
    assert "react" in qa_en["answer"].lower()

    qa_hi = _ask(handle.client, "Domain kahan se kharida aur kitne ka pada?")
    validate_qa_response(qa_hi, parsed)
    assert qa_hi["abstained"] is False
    assert "namecheap" in qa_hi["answer"].lower()
    assert "650" in qa_hi["answer"]


# 5. Hinglish "Main" pronoun resolution & reversed decision
def test_qa_hinglish_main_and_reversed_decision(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    parsed = handle.client.get("/api/messages").json()

    qa_deploy = _ask(handle.client, "Who is responsible for deployment?")
    validate_qa_response(qa_deploy, parsed)
    assert qa_deploy["abstained"] is False
    assert "aarav" in qa_deploy["answer"].lower()

    qa_pay = _ask(handle.client, "What payment method are we currently using?")
    validate_qa_response(qa_pay, parsed)
    assert qa_pay["abstained"] is False
    assert "razorpay" in qa_pay["answer"].lower()


# 6. Strict abstention on missing, deleted, and media_omitted traps
def test_qa_abstention_missing_deleted_media(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    parsed = handle.client.get("/api/messages").json()

    traps = [
        "What is Priya's CGPA?",
        "What did Aarav write in his deleted message on 16 Oct?",
        "What domain registrar transaction ID is on Aarav's receipt image?",
    ]
    for question in traps:
        qa = _ask(handle.client, question)
        validate_qa_response(qa, parsed)
        assert qa["abstained"] is True, f"Expected abstention for {question!r}, got {qa}"
        assert qa["answer"].strip().lower() == "the chat doesn't say"


# 7. Blank/whitespace/malformed QA payloads
def test_qa_blank_question_returns_400(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()

    for blank in ("", "   \t\n  "):
        resp = handle.client.post("/api/qa", json={"question": blank})
        assert resp.status_code == 400, f"Expected 400 for {blank!r}, got {resp.status_code}: {resp.text}"

    missing_key = handle.client.post("/api/qa", json={})
    assert missing_key.status_code in (400, 422)

    bad_json = handle.client.post(
        "/api/qa",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code in (400, 422)
    assert handle.client.get("/api/health").status_code == 200


# 8. Project state extractor: decisions, tasks, open items, deadlines
def test_state_decisions_tasks_open_deadlines(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    parsed = handle.client.get("/api/messages").json()

    resp = handle.client.get("/api/state")
    assert resp.status_code == 200
    state = resp.json()
    validate_project_state(state, parsed)

    assert len(state["decisions"]) >= 1
    assert len(state["tasks"]) >= 1
    assert len(state["open_items"]) >= 1
    assert len(state["deadlines"]) >= 1

    payment_decisions = [
        d for d in state["decisions"]
        if "razorpay" in d["current_decision"].lower()
        or "payment" in d["topic"].lower()
    ]
    assert payment_decisions, f"Expected payment decision in {state['decisions']}"
    assert any("razorpay" in d["current_decision"].lower() for d in payment_decisions)
    assert any(len(d["history"]) >= 1 for d in payment_decisions)

    assert all((t["owner"] or "").strip().lower() != "main" for t in state["tasks"]), (
        f"Hinglish 'Main' leaked as literal owner in tasks: {state['tasks']}"
    )
    assert any(
        "deploy" in t["task"].lower() and (t["owner"] or "").lower() == "aarav"
        for t in state["tasks"]
    ), f"Expected Aarav as deployment owner in {state['tasks']}"
    assert any(
        "auth" in t["task"].lower() and (t["owner"] or "").lower() == "kabir"
        for t in state["tasks"]
    ), f"Expected Kabir as handoff auth owner in {state['tasks']}"

    unassigned_search = any(
        "search" in o["item"].lower() and o["category"] == "unassigned"
        for o in state["open_items"]
    ) or any(
        "search" in t["task"].lower() and t["status"] == "unassigned" and t["owner"] is None
        for t in state["tasks"]
    )
    assert unassigned_search, "Expected 'search' to be tracked as unassigned"

    demo_deadlines = [
        dl for dl in state["deadlines"]
        if "demo" in dl["label"].lower() or "26 nov" in dl["current_date"].lower()
    ]
    assert demo_deadlines, f"Expected demo day deadline in {state['deadlines']}"
    assert any("26 nov" in dl["current_date"].lower() for dl in demo_deadlines)
    assert any(len(dl["previous_dates"]) >= 1 for dl in demo_deadlines)


# 9. Unseen FinTech fixture (Android 12h + \u202f NBSP) via POST /api/upload
def test_upload_unseen_paypulse_u202f_qa_and_state(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    fixture = E2E_FIXTURES_DIR / "paypulse_u202f.txt"
    chat_bytes = fixture.read_bytes()

    up_resp = handle.client.post(
        "/api/upload",
        files={"file": ("paypulse_u202f.txt", chat_bytes, "text/plain; charset=utf-8")},
    )
    assert up_resp.status_code == 200, up_resp.text
    up_data = up_resp.json()
    validate_load_or_upload_response(up_data)

    health = handle.client.get("/api/health").json()
    validate_health(health)
    parsed = handle.client.get("/api/messages").json()
    validate_parsed_chat(parsed)
    assert health["message_count"] == len(parsed["messages"])
    assert set(parsed["participants"]) == {"Siddharth", "Neha", "Varun", "Tanya"}

    qa_db = _ask(handle.client, "Database kaunsa final hua?")
    validate_qa_response(qa_db, parsed)
    assert qa_db["abstained"] is False
    assert "postgres" in qa_db["answer"].lower()

    qa_pitch = _ask(handle.client, "Pitch deck kaun bana raha hai?")
    validate_qa_response(qa_pitch, parsed)
    assert qa_pitch["abstained"] is False
    assert "siddharth" in qa_pitch["answer"].lower()

    qa_kyc = _ask(handle.client, "Who owns KYC module now?")
    validate_qa_response(qa_kyc, parsed)
    assert qa_kyc["abstained"] is False
    assert "tanya" in qa_kyc["answer"].lower()

    for trap in ("What color is the wireframe button?", "What was the deleted API key?"):
        qa_trap = _ask(handle.client, trap)
        validate_qa_response(qa_trap, parsed)
        assert qa_trap["abstained"] is True
        assert qa_trap["answer"].strip().lower() == "the chat doesn't say"

    state = handle.client.get("/api/state").json()
    validate_project_state(state, parsed)
    assert any("postgres" in d["current_decision"].lower() for d in state["decisions"])
    assert any(
        "load testing" in o["item"].lower() and o["category"] == "unassigned"
        for o in state["open_items"]
    ) or any(
        "load testing" in t["task"].lower() and t["status"] == "unassigned"
        for t in state["tasks"]
    )
    assert any("21 nov" in dl["current_date"].lower() for dl in state["deadlines"])


# 10. Unseen College Fest fixture (iOS + UTF-8 BOM + CRLF + edited) via POST /api/upload
def test_upload_unseen_techutsav_ios_bom_crlf(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    fixture = E2E_FIXTURES_DIR / "techutsav_ios_bom.txt"
    chat_bytes = fixture.read_bytes()

    up_resp = handle.client.post(
        "/api/upload",
        files={"file": ("techutsav_ios_bom.txt", chat_bytes, "text/plain; charset=utf-8")},
    )
    assert up_resp.status_code == 200, up_resp.text
    validate_load_or_upload_response(up_resp.json())

    parsed = handle.client.get("/api/messages").json()
    validate_parsed_chat(parsed)
    assert set(parsed["participants"]) == {"Aisha", "Kunal", "Farhan", "Diya"}
    assert all("\ufeff" not in (m["sender"] or "") and "\r" not in m["text"] for m in parsed["messages"])
    edited_msgs = [m for m in parsed["messages"] if m["is_edited"]]
    assert len(edited_msgs) >= 1
    assert all("<This message was edited>" not in m["text"] for m in edited_msgs)

    qa_venue = _ask(handle.client, "Final venue kya decide hua?")
    validate_qa_response(qa_venue, parsed)
    assert qa_venue["abstained"] is False
    assert "open air theatre" in qa_venue["answer"].lower()

    qa_light = _ask(handle.client, "Stage lighting kaun handle kar raha hai?")
    validate_qa_response(qa_light, parsed)
    assert qa_light["abstained"] is False
    assert "farhan" in qa_light["answer"].lower()

    qa_dj = _ask(handle.client, "Who is the hired DJ?")
    validate_qa_response(qa_dj, parsed)
    assert qa_dj["abstained"] is True
    assert qa_dj["answer"].strip().lower() == "the chat doesn't say"

    state = handle.client.get("/api/state").json()
    validate_project_state(state, parsed)
    assert any(
        any(tok in dl["current_date"].lower() for tok in ("06 dec", "6 dec"))
        for dl in state["deadlines"]
    )
    assert any(
        "photography" in o["item"].lower() and o["category"] == "unassigned"
        for o in state["open_items"]
    ) or any(
        "photography" in t["task"].lower() and t["status"] == "unassigned"
        for t in state["tasks"]
    )


# 11. Unseen Robotics fixture (24h + 4-digit year + double reversal) via POST /api/load clears prior state
def test_load_unseen_roborover_24h_clears_prior_state(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    initial_health = handle.client.get("/api/health").json()
    validate_health(initial_health)

    fixture = E2E_FIXTURES_DIR / "roborover_24h.txt"
    load_resp = handle.client.post("/api/load", json={"path": str(fixture)})
    assert load_resp.status_code == 200, load_resp.text
    load_data = load_resp.json()
    validate_load_or_upload_response(load_data)

    health = handle.client.get("/api/health").json()
    validate_health(health)
    assert "roborover_24h.txt" in health["active_chat"]

    parsed = handle.client.get("/api/messages").json()
    validate_parsed_chat(parsed)
    assert set(parsed["participants"]) == {"Raghav", "Simran", "Harsh", "Nidhi"}
    assert health["message_count"] == len(parsed["messages"])

    qa_mcu = _ask(handle.client, "Which microcontroller are we using?")
    validate_qa_response(qa_mcu, parsed)
    assert qa_mcu["abstained"] is False
    assert "esp32-s3" in qa_mcu["answer"].lower()

    qa_lidar = _ask(handle.client, "Kya LIDAR driver complete ho gaya?")
    validate_qa_response(qa_lidar, parsed)
    assert qa_lidar["abstained"] is False
    assert any(
        tok in qa_lidar["answer"].lower()
        for tok in ("simran", "merged", "done", "ho gaya", "complete", "yes", "haan")
    )

    for trap in (
        "Which GPIO pin is UART TX?",
        "Who was the deleted battery vendor?",
        "Who is responsible for deployment?",
    ):
        qa_trap = _ask(handle.client, trap)
        validate_qa_response(qa_trap, parsed)
        assert qa_trap["abstained"] is True, f"Expected abstention/no state bleed for {trap!r}"
        assert qa_trap["answer"].strip().lower() == "the chat doesn't say"

    state = handle.client.get("/api/state").json()
    validate_project_state(state, parsed)
    assert any(
        "pcb soldering" in t["task"].lower() and (t["owner"] or "").lower() == "raghav"
        for t in state["tasks"]
    )
    assert any(
        "waterproof casing" in o["item"].lower() and o["category"] == "unassigned"
        for o in state["open_items"]
    ) or any(
        "waterproof casing" in t["task"].lower() and t["status"] == "unassigned"
        for t in state["tasks"]
    )


# 12. POST /api/load with missing file preserves active state
def test_load_missing_file_preserves_active_state(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()
    health_before = handle.client.get("/api/health").json()
    state_before = handle.client.get("/api/state").json()

    resp = handle.client.post("/api/load", json={"path": "does_not_exist_e2e_12345.txt"})
    assert resp.status_code in (400, 404), f"Expected 400/404 for missing file, got {resp.status_code}"

    assert handle.client.get("/api/health").json() == health_before
    assert handle.client.get("/api/state").json() == state_before


# 13. Empty and headerless file upload handled cleanly
def test_empty_file_upload_handled_cleanly(server_factory: Callable[..., ServerHandle]) -> None:
    handle = server_factory()

    empty_resp = handle.client.post(
        "/api/upload",
        files={"file": ("empty.txt", b"", "text/plain; charset=utf-8")},
    )
    assert empty_resp.status_code in (200, 400), f"Unexpected status {empty_resp.status_code}: {empty_resp.text}"
    if empty_resp.status_code == 200:
        validate_load_or_upload_response(empty_resp.json())
        parsed = handle.client.get("/api/messages").json()
        validate_parsed_chat(parsed)
        assert parsed["messages"] == []

    prose_resp = handle.client.post(
        "/api/upload",
        files={"file": ("headerless.txt", b"hello world\nno whatsapp timestamps here\n", "text/plain")},
    )
    assert prose_resp.status_code in (200, 400), f"Unexpected status {prose_resp.status_code}: {prose_resp.text}"
    assert handle.client.get("/api/health").status_code == 200


# 14. .env.example validation, .env untracked, and offline mode without secret leaks
def test_env_example_no_secrets_and_offline_mode(server_factory: Callable[..., ServerHandle]) -> None:
    env_example = REPO_ROOT / ".env.example"
    assert env_example.exists(), ".env.example missing at repo root"
    kv: dict[str, str] = {}
    for line in env_example.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        kv[k.strip()] = v.strip()

    for required_key in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        assert required_key in kv, f"Missing {required_key} in .env.example"
    assert kv["LLM_API_KEY"] == "", f".env.example must not contain a secret key: {kv['LLM_API_KEY']!r}"

    git_check = subprocess.run(
        ["git", "ls-files", ".env"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert git_check.returncode == 0
    assert git_check.stdout.strip() == "", ".env must never be tracked by git"

    canary = "sk-canary-e2e-secret-998877"
    handle = server_factory(
        extra_env={
            "LLM_PROVIDER": "offline",
            "LLM_API_KEY": canary,
            "OPENAI_API_KEY": canary,
        }
    )

    health = handle.client.get("/api/health").json()
    validate_health(health)
    assert health["mode"] == "offline"

    state = handle.client.get("/api/state").json()
    assert state["mode"] == "offline"

    qa = _ask(handle.client, "Where are we deploying the app?")
    assert qa["mode"] == "offline"

    ui_html = handle.client.get("/").text
    for payload_text in (
        handle.client.get("/api/health").text,
        handle.client.get("/api/state").text,
        str(qa),
        ui_html,
    ):
        assert canary not in payload_text, "Secret canary leaked into API/UI response!"
