"""Chronological Project State extractor (decisions, tasks, open items, deadlines)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from src.llm_client import LLMClient
from src.models import (
    ChatMessage,
    DeadlineItem,
    DecisionItem,
    EvidenceRef,
    OpenItem,
    ParsedChat,
    ProjectState,
    TaskItem,
)
from src.retriever import (
    format_transcript,
    get_factual_messages,
    normalize_hinglish_tokens,
    stem_token,
    tokenize_raw,
)
from src.verifier import make_evidence_ref, verify_project_state

# Purely general-purpose engineering/project concept synonyms (zero chat-specific entities).
CONCEPT_GROUPS: dict[str, str] = {}
for _canon, _members in {
    "deploy": ("deploy", "deployed", "deployment", "host", "hosting", "server", "cloud"),
    "database": ("db", "database", "sql", "schema", "table", "tables"),
    "auth": ("auth", "authentication", "login", "signup", "oauth", "jwt"),
    "payment": ("payment", "payments", "checkout", "billing", "pay", "webhook"),
    "ui": ("ui", "frontend", "interface", "page", "pages", "dashboard", "listing", "listings"),
    "backend": ("backend", "api", "endpoint"),
    "tests": ("test", "tests", "testing", "qa", "spec", "specs"),
    "report": ("report", "ppt", "slides", "deck", "doc", "docs", "documentation"),
    "meeting": ("meet", "meeting", "sync", "call"),
    "domain": ("domain", "dns", "registrar"),
    "logo": ("logo", "icon", "branding"),
    "search": ("search", "query"),
    "chat": ("chat", "messaging", "websocket", "websockets", "realtime"),
    "stack": ("stack", "framework", "tech"),
}.items():
    for _m in _members:
        CONCEPT_GROUPS[_m] = _canon

_FIRST_PERSON_RE = re.compile(r"^(?:main|me|i|myself|hum)$", re.IGNORECASE)
_TASK_SPLIT_LINE_RE = re.compile(r"^\s*(?P<assignee>[^-:\n]{1,40}?)\s*[-–:]\s*(?P<task>.+?)\s*$")
_SHORT_ACK_RE = re.compile(
    r"^(?:yes+|haan+|han+|ok(?:ay)?|done|agreed|deal|noted|perfect|sure|"
    r"theek hai|thik hai|\+1|haan shayad|maybe|i'?m in|coming|obviously)\b",
    re.IGNORECASE,
)
_SOCIAL_ONLY_RE = re.compile(
    r"^(?:good\s+(?:morning|night|evening|afternoon)|hi+|hello+|hey+|thanks?|thank you|bye|gm|gn)[\s\W]*$",
    re.IGNORECASE,
)

_DATE_RE = re.compile(
    r"\b(?:"
    r"(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{2,4})?)"
    r"|(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{2,4})?)"
    r"|(?:\d{4}-\d{1,2}-\d{1,2})"
    r"|(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)"
    r")\b",
    re.IGNORECASE,
)
_MONTH_ONLY_DAY_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*)\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm)\b")

_DECISION_FINAL_RE = re.compile(
    r"\b(?:final|finalise|finalize|finalized|decided|agreed|rakhte hain|rakho|"
    r"settle on|go with|go back to|wahi se leta|wahi use|done\.)\b",
    re.IGNORECASE,
)
_DECISION_REVERSE_RE = re.compile(
    r"\b(?:scrap|drop|dropped|instead of|ki zarurat nahi|mat lo|don't use|do not use|"
    r"wala scrap|no\s+[a-z0-9]+,\s*[a-z0-9]+)\b",
    re.IGNORECASE,
)
_DECISION_PROPOSAL_RE = re.compile(
    r"(?:\b(?:i say|we could use|pe check karo|better lag raha|se karungi|se karunga|"
    r"use karo|decide karo|options?\b|dikha raha|cheaper|sasta|lena hai)\b|"
    r"\b[a-z0-9+]+(?:\s+[a-z0-9+]+)?\s+(?:ya|or)\s+[a-z0-9+]+(?:\s+[a-z0-9+]+)?\?)",
    re.IGNORECASE,
)

_UNASSIGNED_RE = re.compile(
    r"(?:koi aur le lo|someone else take|koi nahi le raha|abhi bhi koi nahi le raha|"
    r"no one is taking|nobody is taking|kaun karega|who will (?:do|take)|unassigned)",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"(?:mushkil hoga|i'?m full|overloaded|can'?t take|cannot take|nahi kar paunga|"
    r"nahi kar paungi|nahi le sakta|nahi le sakti|won'?t be able)",
    re.IGNORECASE,
)
_NEGATED_PENDING_RE = re.compile(
    r"(?:nahi ho pay|nahi hua|nahi hui|abhi nahi|not done|not yet|pending|"
    r"bacha hai|baaki hai|baki hai|remaining|left to do|ab bhi pending|"
    r"kal pakka|kal raat tak|kar dunga|kar dungi|by this sunday|by tomorrow|"
    r"kal tak khatam|promise|tak ready)",
    re.IGNORECASE,
)
_COMPLETED_RE = re.compile(
    r"\b(?:done|completed|finished|merged|ready|khatam|ho gaya|ho chuka|ho chuki|live)\b",
    re.IGNORECASE,
)
_IN_PROGRESS_RE = re.compile(
    r"(?:\b(?:working|started|integrate kar diya|push kar diya|now doing)\b|"
    r"\b(?:pe|mein|me)\s+hoon\b|\bkar raha\b|\bkar rahi\b|\bkaam chal raha\b|\b\d{1,2}%)",
    re.IGNORECASE,
)

_LLM_STATE_SYSTEM_PROMPT = """You are extracting a strictly grounded, chronological "State of the Project" from a WhatsApp group chat transcript (English, Hinglish, or code-mixed).

Rules:
1. Read messages in chronological order ([Lstart-Lend] timestamp - sender: text).
2. Resolve Hinglish 1st-person "Main" ("I/me") to the message's sender.
3. Track decision reversals: keep the LATEST confirmed/tentative choice in current_decision, and put superseded choices in history. Do NOT mark unconfirmed preferences or visual options as "decided".
4. Track task ownership across splits, handoffs, drops, and refusals; set owner=null and status="unassigned" if dropped or unclaimed. Ignore sarcastic completion remarks. Negated/pending updates override earlier promises.
5. Track deadline shifts: put the latest date in current_date and earlier dates in previous_dates.
6. NEVER infer hidden facts from <Media omitted> or deleted messages.
7. Every item MUST have at least one evidence object with exact line_start, line_end, timestamp, sender, and a verbatim quote substring from that message.

Return ONLY valid JSON matching this schema:
{
  "decisions": [
    {
      "topic": "Short topic label",
      "current_decision": "Latest decision or open options",
      "status": "decided|tentative|open",
      "history": ["Superseded prior choice"],
      "evidence": [{"line_start": 1, "line_end": 1, "timestamp": "...", "sender": "...", "quote": "..."}]
    }
  ],
  "tasks": [
    {
      "task": "Task name",
      "owner": "Participant name or null",
      "status": "done|in_progress|pending|unassigned",
      "notes": "Latest status summary",
      "evidence": [{"line_start": 1, "line_end": 1, "timestamp": "...", "sender": "...", "quote": "..."}]
    }
  ],
  "open_items": [
    {
      "item": "Description",
      "category": "unassigned|undecided|upcoming_event",
      "due_date": null,
      "evidence": [{"line_start": 1, "line_end": 1, "timestamp": "...", "sender": "...", "quote": "..."}]
    }
  ],
  "deadlines": [
    {
      "label": "Milestone or event",
      "current_date": "Latest date",
      "previous_dates": ["Earlier date"],
      "evidence": [{"line_start": 1, "line_end": 1, "timestamp": "...", "sender": "...", "quote": "..."}]
    }
  ]
}"""


_DECISION_CLUSTER_NOISE: frozenset[str] = frozenset(
    {
        "final",
        "finalise",
        "finalize",
        "finalized",
        "decide",
        "decided",
        "decision",
        "agreed",
        "scrap",
        "drop",
        "dropped",
        "option",
        "options",
        "better",
        "check",
        "look",
        "take",
        "keep",
        "set",
        "schedule",
        "send",
        "sent",
        "liye",
        "hain",
        "hoon",
        "karte",
        "karo",
        "lena",
        "dikha",
        "cheaper",
        "cheap",
        "sasta",
        "cost",
        "price",
        "money",
        "rupees",
        "rs",
        "yes",
        "no",
        "not",
        "ok",
        "done",
        "still",
        "year",
        "project",
        "group",
        "idea",
        "think",
        "say",
        "use",
        "using",
        "instead",
        "back",
        "second",
        "first",
        "lag",
        "raha",
        "wahi",
        "leta",
        "karungi",
        "karunga",
        "rakhte",
        "rakho",
        "bheje",
        "bheja",
        "dekho",
        "dekhte",
        "fine",
        "nice",
        "good",
        "please",
        "abhi",
        "ab",
        "now",
        "currently",
        "same",
        "one",
        "need",
        "necessary",
        "work",
        "works",
        "working",
        "will",
        "do",
        "did",
        "built",
        "build",
        "create",
        "make",
    }
)
_CANONICAL_CATEGORIES: frozenset[str] = frozenset(CONCEPT_GROUPS.values())


def _concept_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in normalize_hinglish_tokens(text, include_stopwords=False):
        s = stem_token(tok)
        if s.startswith("sql") or tok.startswith("sql"):
            out.add("database")
        else:
            out.add(CONCEPT_GROUPS.get(s, CONCEPT_GROUPS.get(tok, s)))
    return out


def _decision_cluster_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in normalize_hinglish_tokens(text, include_stopwords=False):
        s = stem_token(tok)
        if s.startswith("sql") or tok.startswith("sql"):
            mapped = "database"
        else:
            mapped = CONCEPT_GROUPS.get(s, CONCEPT_GROUPS.get(tok, s))
        if tok in _DECISION_CLUSTER_NOISE or s in _DECISION_CLUSTER_NOISE or mapped in _DECISION_CLUSTER_NOISE:
            continue
        if mapped.isdigit() and len(mapped) <= 2:
            continue
        out.add(mapped)
    return out


def _resolve_participant(name: str, participants: list[str]) -> Optional[str]:
    cand = name.strip().lower()
    if not cand:
        return None
    for p in participants:
        if p.lower() == cand:
            return p
    for p in participants:
        first = p.strip().split()[0].lower()
        if first == cand:
            return p
    return None


def _find_mentioned_participants(text: str, participants: list[str]) -> list[str]:
    found: list[str] = []
    lower = text.lower()
    for p in participants:
        first = p.strip().split()[0].lower()
        if re.search(rf"\b{re.escape(first)}\b", lower):
            found.append(p)
    return found


def _has_media_or_deleted_between(chat: ParsedChat, prev_id: int, next_id: int) -> bool:
    return any(prev_id < m.id < next_id and m.msg_type in ("media_omitted", "deleted") for m in chat.messages)


def _split_plus_tasks(task_str: str) -> list[str]:
    """Split 'A + B' into ['A', 'B'] when '+' is outside parentheses and both sides are meaningful."""
    if "+" not in task_str:
        return [task_str.strip()]
    # Ignore '+' inside parentheses
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in task_str:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "+" and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return [task_str.strip()]
    # Only split if each part has >=1 word and isn't just a modifier like "filters" on "UI listing + filters"
    if all(len(tokenize_raw(p)) >= 1 for p in parts):
        return parts
    return [task_str.strip()]


@dataclass
class _DecisionRecord:
    topic: str
    current_decision: str
    status: str  # "decided" | "tentative" | "open"
    history: list[str] = field(default_factory=list)
    evidence: list[EvidenceRef] = field(default_factory=list)
    topic_tokens: set[str] = field(default_factory=set)
    option_tokens: set[str] = field(default_factory=set)
    last_msg_id: int = -1


@dataclass
class _TaskRecord:
    task: str
    owner: Optional[str]
    status: str  # "done" | "in_progress" | "pending" | "unassigned"
    notes: str
    evidence: list[EvidenceRef] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    last_msg_id: int = -1


@dataclass
class _DeadlineRecord:
    label: str
    current_date: str
    previous_dates: list[str] = field(default_factory=list)
    evidence: list[EvidenceRef] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    tentative: bool = False
    last_msg_id: int = -1


def _strip_clause_noise(text: str) -> str:
    cleaned = re.sub(
        r"\b(?:ok(?:ay)?|agreed|final(?: decision)?|decided|done|haan+|yes|perfect|so|toh|then|wait|really)\b[:.,!?]*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" .,:;-!?")


def _extract_decision_info(text: str) -> Optional[tuple[str, str, str, list[str]]]:
    """Return (topic_hint, choice, status, rejected_options) if text expresses a decision/proposal."""
    stripped = text.strip()
    if not stripped or _SOCIAL_ONLY_RE.match(stripped):
        return None
    # Skip pure date/deadline lines (handled by deadline tracker)
    if _DATE_RE.search(stripped) and not re.search(
        r"\b(?:use|stack|db|database|payment|deploy|hosting|domain|logo|framework|auth)\b",
        stripped,
        re.IGNORECASE,
    ):
        return None

    has_final = bool(_DECISION_FINAL_RE.search(stripped))
    has_reverse = bool(_DECISION_REVERSE_RE.search(stripped))
    has_proposal = bool(_DECISION_PROPOSAL_RE.search(stripped))
    if not (has_final or has_reverse or has_proposal):
        return None

    # Ignore pure task-split header lines, pure completion messages, or kickoff greetings
    if "task split" in stripped.lower():
        return None
    if re.search(r"\b(?:group bana|kick off|finalise karte hain)\b", stripped, re.IGNORECASE):
        return None
    if _UNASSIGNED_RE.search(stripped) or _REFUSAL_RE.search(stripped):
        return None

    rejected: list[str] = []
    # Capture explicit "drop X" / "X scrap" / "no X" / "don't use X"
    for pat in (
        re.compile(r"\b([A-Za-z0-9_+]+(?:\s+[A-Za-z0-9_+]+)?)\s+(?:wala\s+)?(?:drop|scrap)\b", re.IGNORECASE),
        re.compile(r"\b(?:drop|scrap|no|don't use|do not use)\s+([A-Za-z0-9_+]+(?:\s+[A-Za-z0-9_+]+)?)", re.IGNORECASE),
        re.compile(r"\b([A-Za-z0-9_+]+)\s+mat\s+lo\b", re.IGNORECASE),
        re.compile(r"\b([A-Za-z0-9_+]+(?:\s+[A-Za-z0-9_+]+)?)\s+ki\s+zarurat\s+nahi\b", re.IGNORECASE),
    ):
        for m in pat.finditer(stripped):
            cand = m.group(1).strip(" .,:;!?")
            if cand and cand.lower() not in {"final", "decision", "ok", "haan", "the", "a"}:
                rejected.append(cand)

    # Determine status
    is_question = stripped.endswith("?") or "?" in stripped
    is_uncertain = bool(re.search(r"\b(?:shayad|maybe|better lag raha|options?|baad mein|check karo)\b", stripped, re.IGNORECASE))
    if is_question and not has_final:
        status = "open"
    elif has_final and not is_question and not is_uncertain:
        status = "decided"
    elif is_uncertain or (has_proposal and not has_final):
        status = "tentative" if not re.search(r"\boptions?\b", stripped, re.IGNORECASE) else "open"
    else:
        status = "tentative"

    # Extract topic hint from leading keywords or concept words
    topic_hint = ""
    concepts = _concept_tokens(stripped)
    for key in ("stack", "database", "payment", "deploy", "domain", "logo", "auth", "ui", "backend", "search", "chat"):
        if key in concepts:
            topic_hint = key.capitalize()
            break

    # Extract concise choice by removing rejection clauses if positive choice remains
    clauses = [c.strip() for c in re.split(r"[.\n;]+", stripped) if c.strip()]
    pos_clauses: list[str] = []
    for cl in clauses:
        cl_low = cl.lower()
        if any(w in cl_low for w in ("scrap", "drop", "mat lo", "don't use", "do not use", "zarurat nahi", "bad news", "activate nahi")):
            # If clause has comma separating "no X, Y", take Y
            if "," in cl and re.search(r"\bno\s+", cl_low):
                after_comma = cl.split(",", 1)[1].strip()
                if after_comma:
                    pos_clauses.append(after_comma)
            continue
        pos_clauses.append(cl)

    choice_raw = ". ".join(pos_clauses) if pos_clauses else stripped
    choice = _strip_clause_noise(choice_raw)
    if not choice:
        choice = stripped

    if not topic_hint:
        # Take first 1-2 meaningful non-stopword nouns as topic hint
        words = [
            w
            for w in tokenize_raw(stripped)
            if w
            not in {
                "i",
                "we",
                "you",
                "ok",
                "yes",
                "haan",
                "no",
                "not",
                "don't",
                "dont",
                "final",
                "decided",
                "agreed",
                "use",
                "for",
                "ke",
                "liye",
                "pe",
                "se",
                "hai",
                "hain",
            }
        ]
        topic_hint = " ".join(words[:2]).title() if words else "General"

    return topic_hint, choice, status, rejected


def _extract_deadline_label(clause: str) -> str:
    no_date = _DATE_RE.sub(" ", clause)
    no_date = _TIME_RE.sub(" ", no_date)
    no_date = re.sub(
        r"\b(?:reminder|urgent|correction|sir se baat hui|notice mein typo tha|college ne|"
        r"prepone kar diya|postpone kar diya|preponed|postponed|shifted|moved|"
        r"deadline|due|days? before|ka|ki|ke|ko|ab|bhi|"
        r"change|changed|final|rakhte hain|kar raha hoon|tak ready|pe|on|at|the|is|was|for|by|"
        r"saturday|sunday|monday|tuesday|wednesday|thursday|friday|nahi|tha|na|mail aaya hai|abhi|haan|oh+|ok)\b",
        " ",
        no_date,
        flags=re.IGNORECASE,
    )
    label_words = [w for w in re.split(r"[\s,:()/?!]+", no_date) if w and len(w) >= 2]
    label = " ".join(label_words[:3]).strip()
    if not label and re.search(r"\bmeet(?:ing)?\b", clause, re.IGNORECASE):
        label = "Team meet"
    if not label and re.search(r"\bdeploy(?:ment)?\b", clause, re.IGNORECASE):
        label = "Deployment"
    return label


def _extract_deadline_clauses(text: str) -> list[tuple[str, str, list[str], bool]]:
    """Return list of (label_hint, date_str, negated_dates, is_tentative) from text."""
    results: list[tuple[str, str, list[str], bool]] = []
    # Split on newline, sentence punctuation, or 'so '/'toh ' conjunctions
    clauses = [c.strip() for c in re.split(r"[\n.;]+|\b(?:so|toh)\b", text, flags=re.IGNORECASE) if c.strip()]
    inherited_label = ""
    for cl in clauses:
        dates = _DATE_RE.findall(cl)
        label = _extract_deadline_label(cl)
        if not dates:
            if label and re.search(
                r"\b(?:deadline|prepone|postpone|shift|change|milestone|day|meet|meeting|demo|report|release|launch)\b",
                cl,
                re.IGNORECASE,
            ):
                inherited_label = label
            continue

        if not label and inherited_label:
            label = inherited_label
        elif label:
            inherited_label = label

        is_tentative = "?" in cl or bool(re.search(r"\b(?:shayad|maybe|might)\b", cl, re.IGNORECASE))
        negated: list[str] = []
        valid_dates: list[str] = []
        for d in dates:
            # Skip date if immediately followed by nahi / not / tha na / was
            after_pat = re.compile(rf"\b{re.escape(d)}\b(?:\s*\([^)]*\))?\s*,?\s*(?:nahi|not|tha\s+na|tha)\b", re.IGNORECASE)
            before_pat = re.compile(rf"\b(?:was|pehle|earlier)\s+{re.escape(d)}\b", re.IGNORECASE)
            if after_pat.search(cl) or before_pat.search(cl):
                negated.append(d)
            else:
                valid_dates.append(d)

        if not valid_dates and not negated:
            continue

        for vd in valid_dates:
            results.append((label, vd, negated, is_tentative))
        if not valid_dates and negated and label:
            # Only negated date mentioned without a replacement date in this clause
            results.append((label, "", negated, True))

    return results


def _extract_offline_state(chat: ParsedChat) -> ProjectState:
    factual = get_factual_messages(chat)
    participants = chat.participants

    decisions: list[_DecisionRecord] = []
    tasks: list[_TaskRecord] = []
    deadlines: list[_DeadlineRecord] = []
    open_events: list[OpenItem] = []

    last_split_msg_id: Optional[int] = None
    pending_delegation: Optional[tuple[str, str, int]] = None  # (task_name, target_owner, msg_id)
    last_decision_idx: Optional[int] = None
    last_deadline_idx: Optional[int] = None

    def _find_matching_task(clause: str) -> Optional[_TaskRecord]:
        c_concepts = _concept_tokens(clause)
        c_raw = {stem_token(t) for t in tokenize_raw(clause)}
        best: Optional[_TaskRecord] = None
        best_hits = 0
        for rec in tasks:
            hits = len(rec.tokens & (c_concepts | c_raw))
            if hits > best_hits:
                best_hits = hits
                best = rec
        return best if best_hits >= 1 else None

    def _upsert_task(
        task_name: str,
        owner: Optional[str],
        status: str,
        notes: str,
        msg: ChatMessage,
    ) -> _TaskRecord:
        existing = _find_matching_task(task_name)
        ev = make_evidence_ref(msg)
        if existing is not None:
            if owner is not None or status == "unassigned":
                existing.owner = owner
            existing.status = status
            existing.notes = notes
            existing.evidence.append(ev)
            existing.last_msg_id = msg.id
            return existing
        rec = _TaskRecord(
            task=task_name.strip(),
            owner=owner,
            status=status,
            notes=notes,
            evidence=[ev],
            tokens=_concept_tokens(task_name) | {stem_token(t) for t in tokenize_raw(task_name)},
            last_msg_id=msg.id,
        )
        tasks.append(rec)
        return rec

    for msg_pos, msg in enumerate(factual):
        text = msg.text.strip()
        sender = msg.sender or ""
        if not text or not sender:
            continue

        # 1. Check multi-line task splits
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        split_entries: list[tuple[Optional[str], str]] = []
        for ln in lines:
            m = _TASK_SPLIT_LINE_RE.match(ln)
            if not m:
                continue
            raw_assignee = m.group("assignee").strip()
            raw_task = m.group("task").strip()
            if len(raw_assignee.split()) > 3 or not raw_task:
                continue
            if _FIRST_PERSON_RE.match(raw_assignee):
                resolved_owner: Optional[str] = sender
            else:
                resolved_owner = _resolve_participant(raw_assignee, participants)
            if resolved_owner is not None:
                split_entries.append((resolved_owner, raw_task))

        if len(split_entries) >= 2:
            last_split_msg_id = msg.id
            ev = make_evidence_ref(msg)
            for owner_name, raw_task in split_entries:
                for sub_task in _split_plus_tasks(raw_task):
                    _upsert_task(
                        sub_task,
                        owner=owner_name,
                        status="pending",
                        notes=f"Assigned to {owner_name}",
                        msg=msg,
                    )
            continue

        # 2. Check short confirmations/acknowledgements
        tokens = tokenize_raw(text)
        is_short_ack = len(tokens) <= 7 and bool(_SHORT_ACK_RE.match(text))
        if is_short_ack:
            # Skip treating immediate post-task-split "done"/"ok" as task completion
            if last_split_msg_id is not None and 0 < msg.id - last_split_msg_id <= 4:
                continue
            # Check pending delegation confirmation
            if (
                pending_delegation is not None
                and msg.id - pending_delegation[2] <= 4
                and sender == pending_delegation[1]
                and not _REFUSAL_RE.search(text)
            ):
                p_task, p_owner, _ = pending_delegation
                _upsert_task(p_task, owner=p_owner, status="in_progress", notes=text, msg=msg)
                pending_delegation = None
                continue
            # Check tentative/open deadline confirmation (e.g. "haan shayad" / "yes.")
            if last_deadline_idx is not None and msg.id - deadlines[last_deadline_idx].last_msg_id <= 2:
                dl = deadlines[last_deadline_idx]
                if not re.search(r"\b(?:shayad|maybe)\b", text, re.IGNORECASE):
                    dl.tentative = False
                dl.evidence.append(make_evidence_ref(msg))
                dl.last_msg_id = msg.id
                continue
            # Check tentative/open decision confirmation
            if last_decision_idx is not None:
                d_rec = decisions[last_decision_idx]
                addressed_earlier_person = any(
                    0 < msg.id - m.id <= 3
                    and m.msg_type == "user"
                    and _find_mentioned_participants(m.text, [sender])
                    for m in factual
                )
                if (
                    msg.id - d_rec.last_msg_id <= 3
                    and not addressed_earlier_person
                    and not _has_media_or_deleted_between(chat, d_rec.last_msg_id, msg.id)
                    and d_rec.status != "decided"
                ):
                    if re.search(r"\b(?:shayad|maybe)\b", text, re.IGNORECASE):
                        d_rec.status = "tentative"
                    else:
                        d_rec.status = "decided"
                        clarified = _strip_clause_noise(text)
                        if clarified and len(tokenize_raw(clarified)) >= 1:
                            d_rec.current_decision = clarified
                            d_rec.option_tokens |= _decision_cluster_tokens(clarified)
                    d_rec.evidence.append(make_evidence_ref(msg))
                    d_rec.last_msg_id = msg.id
                    continue

        # 3. Deadlines & scheduled events
        dl_clauses = _extract_deadline_clauses(text)
        if dl_clauses:
            for label_hint, date_str, negated_dates, is_tentative in dl_clauses:
                l_tokens = _concept_tokens(label_hint) | {stem_token(w) for w in tokenize_raw(label_hint)}
                matched_dl: Optional[_DeadlineRecord] = None
                if l_tokens:
                    best_hits = 0
                    for idx, rec in enumerate(deadlines):
                        hits = len(rec.tokens & l_tokens)
                        if hits > best_hits:
                            best_hits = hits
                            matched_dl = rec
                elif last_deadline_idx is not None and msg.id - deadlines[last_deadline_idx].last_msg_id <= 3:
                    matched_dl = deadlines[last_deadline_idx]

                ev = make_evidence_ref(msg)
                clean_label = (
                    matched_dl.label
                    if matched_dl is not None
                    else (label_hint.title() if label_hint else "Milestone")
                )
                if matched_dl is not None:
                    for neg in negated_dates:
                        if neg != matched_dl.current_date and neg not in matched_dl.previous_dates:
                            matched_dl.previous_dates.append(neg)
                    if date_str and date_str != matched_dl.current_date:
                        if matched_dl.current_date and matched_dl.current_date not in matched_dl.previous_dates:
                            matched_dl.previous_dates.append(matched_dl.current_date)
                        matched_dl.current_date = date_str
                    matched_dl.tentative = is_tentative
                    matched_dl.evidence.append(ev)
                    matched_dl.last_msg_id = msg.id
                    last_deadline_idx = deadlines.index(matched_dl)
                elif date_str:
                    rec = _DeadlineRecord(
                        label=clean_label,
                        current_date=date_str,
                        previous_dates=list(negated_dates),
                        evidence=[ev],
                        tokens=l_tokens,
                        tentative=is_tentative,
                        last_msg_id=msg.id,
                    )
                    deadlines.append(rec)
                    last_deadline_idx = len(deadlines) - 1

                if date_str and re.search(r"\b(?:meet|meeting|sync|call|demo)\b", clean_label, re.IGNORECASE):
                    time_m = _TIME_RE.search(text)
                    due_str = f"{date_str}, {time_m.group(0)}" if time_m else date_str
                    updated_ev = False
                    for idx_oe, oi in enumerate(open_events):
                        if oi.category == "upcoming_event" and clean_label.lower() == oi.item.lower():
                            open_events[idx_oe] = OpenItem(
                                item=clean_label,
                                category="upcoming_event",
                                due_date=due_str,
                                evidence=[ev],
                            )
                            updated_ev = True
                            break
                    if not updated_ev:
                        open_events.append(
                            OpenItem(
                                item=clean_label,
                                category="upcoming_event",
                                due_date=due_str,
                                evidence=[ev],
                            )
                        )

        # 4. Decisions & reversals
        dec_info = _extract_decision_info(text)
        if dec_info is not None:
            # Skip "ParticipantA ya ParticipantB?" task-delegation questions
            mentioned_here = _find_mentioned_participants(text, participants)
            if len(mentioned_here) >= 2 and "?" in text and re.search(r"\b(?:ya|or)\b", text, re.IGNORECASE):
                dec_info = None
        if dec_info is not None:
            topic_hint, choice, status, rejected = dec_info
            # Check if message is actually an open/tentative visual media reference
            has_adj_media = any(
                abs(m.id - msg.id) <= 2 and m.msg_type == "media_omitted" for m in chat.messages
            )
            if has_adj_media and re.search(r"\b(?:options?|better lag raha|screenshot|diagram)\b", text, re.IGNORECASE):
                status = "open"

            msg_concepts = _decision_cluster_tokens(f"{topic_hint} {choice} {' '.join(rejected)}")
            hint_cat = topic_hint.lower() if topic_hint.lower() in _CANONICAL_CATEGORIES else None
            matched_dec_idx: Optional[int] = None
            best_score = 0
            for idx, d_rec in enumerate(decisions):
                rec_cat = d_rec.topic.lower() if d_rec.topic.lower() in _CANONICAL_CATEGORIES else None
                option_overlap = len(d_rec.option_tokens & msg_concepts)
                if hint_cat and rec_cat and hint_cat != rec_cat and option_overlap < 2:
                    continue
                overlap = len((d_rec.topic_tokens | d_rec.option_tokens) & msg_concepts)
                if overlap > best_score:
                    best_score = overlap
                    matched_dec_idx = idx
            if matched_dec_idx is None and last_decision_idx is not None:
                prev_d = decisions[last_decision_idx]
                if msg.id - prev_d.last_msg_id <= 3 and (
                    (has_adj_media and prev_d.status == "open")
                    or (hint_cat is None and re.search(r"\b(?:cheaper|sasta|pe check karo|wahi se|better lag raha)\b", text, re.IGNORECASE))
                ):
                    matched_dec_idx = last_decision_idx

            ev = make_evidence_ref(msg)
            if matched_dec_idx is not None:
                d_rec = decisions[matched_dec_idx]
                old_choice = d_rec.current_decision
                new_tokens = _decision_cluster_tokens(choice)
                old_tokens = _decision_cluster_tokens(old_choice)
                jaccard = len(new_tokens & old_tokens) / max(1, len(new_tokens | old_tokens))
                for rej in rejected:
                    if rej not in d_rec.history and rej.lower() != choice.lower():
                        d_rec.history.append(rej)
                if jaccard < 0.55 and old_choice.lower() != choice.lower():
                    if old_choice not in d_rec.history and not any(old_choice.lower() in h.lower() for h in d_rec.history):
                        d_rec.history.append(old_choice)
                d_rec.current_decision = choice
                # Don't downgrade a confirmed decision unless explicitly reversed/reopened
                if status == "decided" or rejected or re.search(r"\b(?:go back|instead|scrap|drop)\b", text, re.IGNORECASE):
                    d_rec.status = status
                elif d_rec.status != "decided":
                    d_rec.status = status
                d_rec.option_tokens |= _decision_cluster_tokens(f"{choice} {' '.join(rejected)}")
                d_rec.evidence.append(ev)
                d_rec.last_msg_id = msg.id
                last_decision_idx = matched_dec_idx
            else:
                rec = _DecisionRecord(
                    topic=topic_hint,
                    current_decision=choice,
                    status=status,
                    history=list(rejected),
                    evidence=[ev],
                    topic_tokens=_decision_cluster_tokens(topic_hint),
                    option_tokens=_decision_cluster_tokens(f"{choice} {' '.join(rejected)}"),
                    last_msg_id=msg.id,
                )
                decisions.append(rec)
                last_decision_idx = len(decisions) - 1

        # 5. Task handoffs, drops, refusals, & status updates (clause-by-clause)
        # Skip sarcasm ("kal tak" 🙄 or Sure <Name>, "kal tak")
        if "🙄" in text or re.search(r'\bsure\b.*["\']', text, re.IGNORECASE):
            continue

        clauses = [c.strip() for c in re.split(r"(?<=[.!?;\n])\s+|\n+|,\s*(?=(?:[a-z]+\s+\d{1,2}%|[A-Z][a-z]+\s+(?:tum|you)\b))", text) if c.strip()]
        for cl in clauses:
            # Handle drop / unassigned
            if _UNASSIGNED_RE.search(cl):
                matched = _find_matching_task(cl)
                if matched is not None:
                    matched.owner = None
                    matched.status = "unassigned"
                    matched.notes = cl
                    matched.evidence.append(make_evidence_ref(msg))
                    matched.last_msg_id = msg.id
                else:
                    # Extract task name before "koi aur le lo" / "ka kya"
                    subj = re.sub(
                        r"(?:koi aur le lo|someone else take|abhi bhi koi nahi le raha|koi nahi le raha|"
                        r"kaun karega|ka kya\??|please|great\.?)",
                        "",
                        cl,
                        flags=re.IGNORECASE,
                    ).strip(" .,:;-!?")
                    if subj:
                        _upsert_task(subj, owner=None, status="unassigned", notes=cl, msg=msg)
                continue

            # Handle refusal (never assign to refuser)
            if _REFUSAL_RE.search(cl):
                matched = _find_matching_task(cl)
                if matched is not None:
                    matched.notes = cl
                    matched.evidence.append(make_evidence_ref(msg))
                    matched.last_msg_id = msg.id
                if pending_delegation is not None and pending_delegation[1] == sender:
                    pending_delegation = None
                continue

            # Check delegation ask ("<task> <Participant> le sakta hai?" or "<Participant> tum kar sakti ho?")
            mentioned = [p for p in _find_mentioned_participants(cl, participants) if p != sender]
            if "?" in cl and mentioned and re.search(r"\b(?:le sakta|le sakti|kar sakta|kar sakti|can you)\b", cl, re.IGNORECASE):
                matched = _find_matching_task(cl)
                t_name = matched.task if matched else cl
                pending_delegation = (t_name, mentioned[0], msg.id)
                continue

            # Check explicit assignment to another participant ("<Participant> you do the X and the Y" / "<Participant> tum X pe focus karo")
            if mentioned and re.search(r"\b(?:you do|tum\s+.+\b(?:focus|karo|handle))\b", cl, re.IGNORECASE):
                target = mentioned[0]
                m_you_do = re.search(r"\byou do\s+(?:the\s+)?(.+?)(?:\s+then)?$", cl, re.IGNORECASE)
                if m_you_do:
                    raw_assigned = m_you_do.group(1)
                    sub_parts = re.split(r"\s+(?:and|\+|aur)\s+(?:the\s+)?", raw_assigned, flags=re.IGNORECASE)
                    for sp in sub_parts:
                        sp_clean = sp.strip(" .,:;-!?")
                        if sp_clean:
                            _upsert_task(sp_clean, owner=target, status="pending", notes=cl, msg=msg)
                    continue
                matched = _find_matching_task(cl)
                if matched is not None:
                    matched.owner = target
                    matched.notes = cl
                    matched.evidence.append(make_evidence_ref(msg))
                    matched.last_msg_id = msg.id
                    continue

            # Check self-takeover / ownership claim
            self_claim = False
            m_claim = re.search(
                r"(?:^|\b)(?:main|i'll|i will|i am|i'm|maine)\s+(?:take|handle|do|kar lunga|kar lungi|le leta hoon|le leti hoon)?\s*(.+)",
                cl,
                re.IGNORECASE,
            )
            if re.search(
                r"\b(?:ab mere paas|mere paas hai|main kar lunga|main kar lungi|bhi le leta hoon|"
                r"le leta hoon|le leti hoon|i'll take|i will take|se karungi|se karunga|pe hoon|mein hoon)\b",
                cl,
                re.IGNORECASE,
            ):
                self_claim = True

            # Check compound "ab to X, Y, Z sab mere paas hai"
            if re.search(r"\bsab\s+mere\s+paas\b", cl, re.IGNORECASE):
                for rec in tasks:
                    if rec.tokens & _concept_tokens(cl):
                        rec.owner = sender
                        rec.evidence.append(make_evidence_ref(msg))
                        rec.last_msg_id = msg.id
                continue

            matched = _find_matching_task(cl)

            # Determine status signal in this clause (negation-first!)
            new_status: Optional[str] = None
            if _NEGATED_PENDING_RE.search(cl):
                new_status = "pending"
                if _IN_PROGRESS_RE.search(cl):
                    new_status = "in_progress"
            elif _COMPLETED_RE.search(cl) and not re.search(r"\b(?:first version|v1|abhi nahi)\b", cl, re.IGNORECASE):
                new_status = "done"
            elif _IN_PROGRESS_RE.search(cl):
                new_status = "in_progress"

            if self_claim:
                if matched is not None:
                    matched.owner = sender
                    if new_status is not None:
                        matched.status = new_status
                    elif matched.status == "unassigned":
                        matched.status = "in_progress"
                    matched.notes = cl
                    matched.evidence.append(make_evidence_ref(msg))
                    matched.last_msg_id = msg.id
                elif m_claim:
                    cand_task = re.sub(
                        r"\b(?:fully|karunga|karungi|lunga|lungi|leta hoon|leti hoon|pe hoon|mein hoon|se|ab|mere paas|hai)\b",
                        "",
                        m_claim.group(1),
                        flags=re.IGNORECASE,
                    ).strip(" .,:;-!?")
                    if cand_task and len(tokenize_raw(cand_task)) <= 6:
                        _upsert_task(cand_task, owner=sender, status=new_status or "in_progress", notes=cl, msg=msg)
                continue

            # Explicit "<Task> = <Participant>" or "<Task> <Participant> ke paas" or standalone status update
            if matched is not None and new_status is not None:
                matched.status = new_status
                matched.notes = cl
                matched.evidence.append(make_evidence_ref(msg))
                matched.last_msg_id = msg.id
            elif new_status == "in_progress":
                m_now = re.search(r"\b(?:now doing|working on)\s+(.+)$", cl, re.IGNORECASE)
                if m_now:
                    _upsert_task(m_now.group(1), owner=sender, status="in_progress", notes=cl, msg=msg)

    # Build final ProjectState models
    decision_items = [
        DecisionItem(
            topic=d.topic,
            current_decision=d.current_decision,
            status=d.status,  # type: ignore[arg-type]
            history=d.history,
            evidence=d.evidence,
        )
        for d in decisions
    ]
    task_items = [
        TaskItem(
            task=t.task,
            owner=t.owner,
            status=t.status,  # type: ignore[arg-type]
            notes=t.notes,
            evidence=t.evidence,
        )
        for t in tasks
    ]
    open_items: list[OpenItem] = []
    for t in task_items:
        if t.status == "unassigned":
            open_items.append(
                OpenItem(
                    item=f"Unassigned task: {t.task}",
                    category="unassigned",
                    due_date=None,
                    evidence=t.evidence,
                )
            )
    for d in decision_items:
        if d.status in ("open", "tentative"):
            open_items.append(
                OpenItem(
                    item=f"Undecided ({d.topic}): {d.current_decision}",
                    category="undecided",
                    due_date=None,
                    evidence=d.evidence,
                )
            )
    open_items.extend(open_events)

    deadline_items = [
        DeadlineItem(
            label=dl.label,
            current_date=dl.current_date,
            previous_dates=dl.previous_dates,
            evidence=dl.evidence,
        )
        for dl in deadlines
        if dl.current_date
    ]

    state = ProjectState(
        source_name=chat.source_name,
        mode="offline",
        decisions=decision_items,
        tasks=task_items,
        open_items=open_items,
        deadlines=deadline_items,
    )
    return verify_project_state(state, chat)


def _parse_evidence_list(raw_list: Any) -> list[EvidenceRef]:
    if not isinstance(raw_list, list):
        return []
    refs: list[EvidenceRef] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        try:
            refs.append(
                EvidenceRef(
                    line_start=int(item["line_start"]),
                    line_end=int(item["line_end"]),
                    timestamp=str(item["timestamp"]),
                    sender=str(item["sender"]),
                    quote=str(item["quote"]),
                )
            )
        except Exception:
            continue
    return refs


def _extract_llm_state(chat: ParsedChat, client: LLMClient) -> Optional[ProjectState]:
    factual = get_factual_messages(chat)
    if not factual:
        return ProjectState(source_name=chat.source_name, mode="llm")

    transcript = format_transcript(factual)
    if len(transcript) > 24000:
        # Keep chronological head + tail within budget if very large chat
        half = 11500
        transcript = transcript[:half] + "\n...\n" + transcript[-half:]

    user_prompt = f"Chat source: {chat.source_name}\n\nTranscript:\n{transcript}"
    raw = client.complete_json(_LLM_STATE_SYSTEM_PROMPT, user_prompt, max_tokens=2200)
    if raw is None:
        return None

    decisions: list[DecisionItem] = []
    for item in raw.get("decisions", []) if isinstance(raw.get("decisions"), list) else []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "open")).lower()
        if status not in ("decided", "tentative", "open"):
            status = "open"
        decisions.append(
            DecisionItem(
                topic=str(item.get("topic", "Decision")),
                current_decision=str(item.get("current_decision", "")),
                status=status,  # type: ignore[arg-type]
                history=[str(h) for h in item.get("history", []) if h] if isinstance(item.get("history"), list) else [],
                evidence=_parse_evidence_list(item.get("evidence")),
            )
        )

    tasks: list[TaskItem] = []
    for item in raw.get("tasks", []) if isinstance(raw.get("tasks"), list) else []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "pending")).lower()
        if status not in ("done", "in_progress", "pending", "unassigned"):
            status = "pending"
        owner_raw = item.get("owner")
        owner = str(owner_raw).strip() if isinstance(owner_raw, str) and owner_raw.strip() else None
        tasks.append(
            TaskItem(
                task=str(item.get("task", "Task")),
                owner=owner,
                status=status,  # type: ignore[arg-type]
                notes=str(item.get("notes", "")),
                evidence=_parse_evidence_list(item.get("evidence")),
            )
        )

    open_items: list[OpenItem] = []
    for item in raw.get("open_items", []) if isinstance(raw.get("open_items"), list) else []:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category", "undecided")).lower()
        if category not in ("unassigned", "undecided", "upcoming_event"):
            category = "undecided"
        due = item.get("due_date")
        due_str = str(due).strip() if isinstance(due, str) and due.strip() else None
        open_items.append(
            OpenItem(
                item=str(item.get("item", "Open item")),
                category=category,  # type: ignore[arg-type]
                due_date=due_str,
                evidence=_parse_evidence_list(item.get("evidence")),
            )
        )

    deadlines: list[DeadlineItem] = []
    for item in raw.get("deadlines", []) if isinstance(raw.get("deadlines"), list) else []:
        if not isinstance(item, dict):
            continue
        curr = str(item.get("current_date", "")).strip()
        if not curr:
            continue
        prev = [str(p) for p in item.get("previous_dates", []) if p] if isinstance(item.get("previous_dates"), list) else []
        deadlines.append(
            DeadlineItem(
                label=str(item.get("label", "Deadline")),
                current_date=curr,
                previous_dates=prev,
                evidence=_parse_evidence_list(item.get("evidence")),
            )
        )

    candidate = ProjectState(
        source_name=chat.source_name,
        mode="llm",
        decisions=decisions,
        tasks=tasks,
        open_items=open_items,
        deadlines=deadlines,
    )
    return verify_project_state(candidate, chat)


def extract_project_state(
    chat: ParsedChat,
    llm_client: Optional[LLMClient] = None,
) -> ProjectState:
    """Extract chronological ProjectState using LLM when active, or offline tracker."""
    client = llm_client if llm_client is not None else LLMClient()
    if client.get_active_mode() == "llm":
        llm_state = _extract_llm_state(chat, client)
        if llm_state is not None:
            return llm_state
    return _extract_offline_state(chat)
