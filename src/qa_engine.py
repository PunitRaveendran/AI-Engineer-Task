"""Evidence-grounded Q&A engine supporting LLM and offline Hinglish/English modes."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from src.llm_client import LLMClient
from src.models import ChatMessage, EvidenceRef, ParsedChat, ProjectState, QAResponse
from src.retriever import (
    INTERROGATIVE_TOKENS,
    NEGATION_TOKENS,
    STOPWORDS,
    normalize_hinglish_tokens,
    retrieve_context,
    stem_token,
    tokenize_raw,
)
from src.state_extractor import CONCEPT_GROUPS, _extract_offline_state
from src.verifier import ABSTENTION_ANSWER, make_evidence_ref, verify_qa_response

_LLM_QA_SYSTEM_PROMPT = """You are answering a question about a WhatsApp group chat (English, Hinglish, or code-mixed) using ONLY the provided chronological transcript.

Rules:
1. Prefer the LATEST confirmed decision, owner, deadline, or status in the chat unless the question specifically asks for earlier history.
2. Resolve Hinglish 1st-person "Main" ("I/me") to the message's sender.
3. NEVER invent facts, and NEVER infer hidden content from <Media omitted> or deleted messages.
4. If the chat does not clearly answer the question (or only shows unconfirmed preferences/options for a question asking what was finalized), abstain: set "abstained": true, "answer": "the chat doesn't say", "citations": [].
5. Every citation MUST use exact line_start, line_end, timestamp, sender, and a verbatim substring quote from that message.

Return ONLY valid JSON:
{
  "abstained": false,
  "answer": "Concise direct answer",
  "confidence": "high|medium|low",
  "citations": [
    {
      "line_start": 1,
      "line_end": 1,
      "timestamp": "...",
      "sender": "...",
      "quote": "exact verbatim substring"
    }
  ]
}"""

_INTENT_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "tell",
        "say",
        "does",
        "did",
        "will",
        "was",
        "were",
        "are",
        "is",
        "currently",
        "now",
        "abhi",
        "actually",
        "still",
        "being",
        "used",
        "use",
        "final",
        "finalized",
        "finalise",
        "finalize",
        "decide",
        "deciding",
        "decided",
        "decision",
        "decisions",
        "chosen",
        "choose",
        "pick",
        "picked",
        "owner",
        "own",
        "owns",
        "owned",
        "assigned",
        "responsible",
        "handling",
        "handle",
        "doing",
        "working",
        "work",
        "kaam",
        "taking",
        "took",
        "make",
        "made",
        "build",
        "built",
        "bana",
        "banaya",
        "banane",
        "banao",
        "called",
        "named",
        "status",
        "progress",
        "deadline",
        "deadlines",
        "date",
        "dates",
        "due",
        "scheduled",
        "schedule",
        "task",
        "tasks",
        "item",
        "items",
        "project",
        "team",
        "chat",
        "option",
        "options",
        "exact",
        "total",
        "much",
        "many",
        "cost",
        "price",
        "kitna",
        "kitne",
        "happened",
        "hua",
        "hui",
        "hue",
        "hoga",
        "hogi",
        "hona",
        "about",
        "latest",
        "current",
        "original",
        "originally",
        "previous",
        "previously",
        "earlier",
        "initially",
        "using",
        "switch",
        "switched",
        "reason",
        "going",
        "come",
        "coming",
        "went",
        "with",
        "from",
        "buy",
        "bought",
        "kharida",
        "kharidi",
        "pada",
        "padi",
        "unassigned",
        "open",
        "undecided",
        "pending",
        "left",
        "remaining",
        "done",
        "complete",
        "completing",
        "completed",
        "finished",
        "ready",
        "khatam",
        "bacha",
        "baaki",
        "baki",
        "koi",
        "nahi",
        "karna",
        "karne",
        "kiya",
        "kare",
        "karenge",
        "karunga",
        "karungi",
        "sakta",
        "sakti",
        "sakte",
        "chahiye",
        "anything",
        "something",
        "someone",
        "nobody",
    }
)

_GENERIC_CATEGORY_TOKENS: frozenset[str] = frozenset(
    {
        "system",
        "tool",
        "tools",
        "platform",
        "service",
        "services",
        "registrar",
        "vendor",
        "provider",
        "module",
        "component",
        "feature",
        "features",
        "method",
        "approach",
        "person",
        "member",
        "details",
        "info",
        "information",
        "way",
        "kind",
        "type",
    }
)

_DELETED_QUERY_RE = re.compile(r"\b(?:deleted|delete|hataya)\b", re.IGNORECASE)
_VISUAL_QUERY_RE = re.compile(
    r"\b(?:screenshot|image|photo|picture|receipt|diagram|logo|file|attachment|"
    r"attached|look like|colors?|visual)\b",
    re.IGNORECASE,
)
_FINALIZED_QUERY_RE = re.compile(
    r"\b(?:final|finalized|finalise|finalize|decided|chosen|choose|picked|settled|agreed|confirmed)\b",
    re.IGNORECASE,
)
_PROJECT_OVERVIEW_RE = re.compile(
    r"\b(?:what|kya)\b.*\b(?:project|idea|app|group|building|making|bana)\b|"
    r"\b(?:project|idea)\b.*\b(?:what|kya|about)\b",
    re.IGNORECASE,
)


def _abstained_response(question: str, mode: Literal["llm", "offline"]) -> QAResponse:
    return QAResponse(
        question=question,
        answer=ABSTENTION_ANSWER,
        abstained=True,
        evidence=[],
        confidence="low",
        mode=mode,
    )


def _classify_intent(question: str) -> str:
    tokens = set(tokenize_raw(question))
    norm_tokens = set(normalize_hinglish_tokens(question, include_stopwords=True))
    all_toks = tokens | norm_tokens

    if all_toks & {"unassigned", "undecided", "unresolved"} or (
        ("open" in all_toks or "nobody" in all_toks or "left" in all_toks)
        and bool(all_toks & {"what", "which", "any", "kya", "kaunsa", "task", "tasks", "item", "items"})
    ):
        return "OPEN"
    if all_toks & {"who", "kaun", "kon", "kisne", "kisko", "owner", "responsible", "assigned"}:
        return "WHO_OWNS"
    if all_toks & {"when", "kab", "deadline", "due", "preponed", "postponed", "shifted"}:
        return "DEADLINE"
    if all_toks & {"status", "progress", "khatam", "bacha", "baaki", "baki", "done", "completed", "finished", "ready"} or (
        "pending" in all_toks and not (all_toks & {"what", "which"})
    ):
        return "STATUS"
    if all_toks & {"decision", "decided", "final", "finalized", "finalise", "finalize", "chosen", "choose"} or (
        bool(all_toks & {"which", "kaunsa", "kaunsi"})
    ):
        return "DECISION"
    return "FACT_OR_REASON"


def _extract_focus_terms(question: str) -> list[str]:
    raw = tokenize_raw(question)
    focus: list[str] = []
    for tok in raw:
        if tok in STOPWORDS or tok in INTERROGATIVE_TOKENS or tok in NEGATION_TOKENS:
            continue
        if tok in _INTENT_FILLER_TOKENS:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok not in focus:
            focus.append(tok)
    return focus


def _msg_concept_set(msg: ChatMessage) -> set[str]:
    toks = normalize_hinglish_tokens(f"{msg.sender or ''} {msg.text}", include_stopwords=True)
    out: set[str] = set()
    for t in toks:
        s = stem_token(t)
        out.add(t)
        out.add(s)
        if t.startswith("sql") or s.startswith("sql"):
            out.add("database")
        if s in CONCEPT_GROUPS:
            out.add(CONCEPT_GROUPS[s])
        if t in CONCEPT_GROUPS:
            out.add(CONCEPT_GROUPS[t])
    return out


def _term_concept_set(term: str) -> set[str]:
    toks = normalize_hinglish_tokens(term, include_stopwords=True)
    out: set[str] = set()
    for t in toks:
        s = stem_token(t)
        out.add(t)
        out.add(s)
        if s in CONCEPT_GROUPS:
            out.add(CONCEPT_GROUPS[s])
        if t in CONCEPT_GROUPS:
            out.add(CONCEPT_GROUPS[t])
    return out


def _is_broad_state_query(question: str, intent: str, focus_terms: list[str]) -> bool:
    if intent == "OPEN" and len(focus_terms) <= 1:
        return True
    q_low = question.lower()
    if intent in ("DECISION", "DEADLINE", "STATUS") and not focus_terms:
        return True
    if re.search(r"\b(?:all|summary|overall|state of the project)\b", q_low):
        return True
    return False


def _passes_grounding_guard(
    question: str,
    intent: str,
    focus_terms: list[str],
    factual_messages: list[ChatMessage],
    chat: ParsedChat,
    state: ProjectState,
) -> bool:
    """Return False when question targets deleted/omitted media or unstated facts."""
    # 1. Deleted message trap
    if _DELETED_QUERY_RE.search(question):
        has_deleted_msg = any(m.msg_type == "deleted" for m in chat.messages)
        factual_mentions_deleted = any(
            re.search(r"\bdeleted\b", m.text, re.IGNORECASE) for m in factual_messages
        )
        if has_deleted_msg or not factual_mentions_deleted:
            return False

    # 2. Visual / attachment trap (e.g. receipt contents, diagram contents, logo finalization)
    if _VISUAL_QUERY_RE.search(question):
        q_concepts = _term_concept_set(question)
        # Check if there is a finalized decision on this visual topic (e.g. if a logo WAS actually decided in text)
        matching_decisions = [
            d for d in state.decisions if (_term_concept_set(d.topic) | _term_concept_set(d.current_decision)) & q_concepts
        ]
        if matching_decisions and all(d.status in ("open", "tentative") for d in matching_decisions):
            return False
        # If asking what is IN/ON a screenshot/receipt/diagram/photo/file, and there's media_omitted nearby
        if re.search(r"\b(?:what|show|shown|contents?|amount|colors?|look like|which)\b", question, re.IGNORECASE):
            has_media = any(m.msg_type == "media_omitted" for m in chat.messages)
            # Only allow if a factual message explicitly states a non-deictic concrete decision or fact
            if has_media and not any(d.status == "decided" for d in matching_decisions):
                return False

    # 3. Lexical / concept grounding check for focus terms
    if _is_broad_state_query(question, intent, focus_terms):
        return True
    if not focus_terms:
        return True

    corpus_concepts: set[str] = set()
    for m in factual_messages:
        corpus_concepts |= _msg_concept_set(m)

    matched_terms = 0
    for term in focus_terms:
        t_concepts = _term_concept_set(term)
        if t_concepts & corpus_concepts:
            matched_terms += 1

    if matched_terms == 0:
        return False
    # If there are multiple focus terms and a distinguishing non-category noun (len >= 4) has zero corpus presence,
    # reject as unstated; ignore generic category words like "system"/"registrar" when the core topic matched.
    if len(focus_terms) >= 2 and matched_terms < len(focus_terms):
        missing_long = [
            t
            for t in focus_terms
            if len(t) >= 4
            and t not in _GENERIC_CATEGORY_TOKENS
            and not (_term_concept_set(t) & corpus_concepts)
        ]
        if missing_long:
            return False

    return True


def _resolve_main_pronoun(text: str, sender: str) -> str:
    return re.sub(r"\bmain\b", sender, text, flags=re.IGNORECASE)


def _match_state_answer(
    question: str,
    intent: str,
    focus_terms: list[str],
    state: ProjectState,
    chat: ParsedChat,
) -> Optional[QAResponse]:
    q_concepts: set[str] = set()
    for ft in focus_terms:
        q_concepts |= _term_concept_set(ft)

    # Guard 3: Unfinalized decision trap
    if intent == "DECISION" and _FINALIZED_QUERY_RE.search(question) and q_concepts:
        best_dec = None
        best_hits = 0
        for d in state.decisions:
            hits = len((_term_concept_set(d.topic) | _term_concept_set(d.current_decision)) & q_concepts)
            if hits > best_hits:
                best_hits = hits
                best_dec = d
        if best_dec is not None and best_dec.status in ("open", "tentative"):
            return _abstained_response(question, "offline")

    if intent == "OPEN":
        items = state.open_items
        q_low = question.lower()
        if "unassigned" in q_low or "koi nahi" in q_low:
            filtered = [oi for oi in items if oi.category == "unassigned"]
            if filtered:
                items = filtered
        elif "undecided" in q_low:
            filtered = [oi for oi in items if oi.category == "undecided"]
            if filtered:
                items = filtered
        if q_concepts:
            matched = [oi for oi in items if _term_concept_set(oi.item) & q_concepts]
            if matched:
                items = matched
        if items:
            summary = "; ".join(oi.item for oi in items[:5])
            refs = [ref for oi in items[:4] for ref in oi.evidence[:1]]
            return QAResponse(
                question=question,
                answer=summary,
                abstained=False,
                evidence=refs,
                confidence="high",
                mode="offline",
            )

    if intent == "WHO_OWNS" and q_concepts:
        best_task = None
        best_hits = 0
        for t in state.tasks:
            hits = len(_term_concept_set(t.task) & q_concepts)
            if hits > best_hits:
                best_hits = hits
                best_task = t
        if best_task is not None and best_hits >= 1:
            if best_task.owner:
                ans = f"{best_task.owner} owns {best_task.task} (status: {best_task.status})."
            else:
                ans = f"Nobody is assigned to {best_task.task}; it is currently unassigned."
            return QAResponse(
                question=question,
                answer=ans,
                abstained=False,
                evidence=best_task.evidence[-2:],
                confidence="high",
                mode="offline",
            )

    if intent == "STATUS" and q_concepts:
        best_task = None
        best_hits = 0
        for t in state.tasks:
            hits = len(_term_concept_set(t.task) & q_concepts)
            if hits > best_hits:
                best_hits = hits
                best_task = t
        if best_task is not None and best_hits >= 1:
            owner_txt = best_task.owner or "unassigned"
            note_txt = f" — {best_task.notes}" if best_task.notes else ""
            ans = f"{best_task.task} ({owner_txt}): {best_task.status}{note_txt}"
            return QAResponse(
                question=question,
                answer=ans,
                abstained=False,
                evidence=best_task.evidence[-2:],
                confidence="high",
                mode="offline",
            )

    if intent == "DEADLINE":
        best_dl = None
        best_hits = 0
        if q_concepts:
            for dl in state.deadlines:
                hits = len(_term_concept_set(dl.label) & q_concepts)
                if hits > best_hits:
                    best_hits = hits
                    best_dl = dl
        elif state.deadlines:
            best_dl = state.deadlines[0]
            best_hits = 1
        if best_dl is not None and best_hits >= 1:
            if best_dl.previous_dates:
                ans = f"{best_dl.label}: {best_dl.current_date} (previously: {', '.join(best_dl.previous_dates)})."
            else:
                ans = f"{best_dl.label}: {best_dl.current_date}."
            return QAResponse(
                question=question,
                answer=ans,
                abstained=False,
                evidence=best_dl.evidence[-2:],
                confidence="high",
                mode="offline",
            )

    q_toks = set(normalize_hinglish_tokens(question, include_stopwords=True))
    is_why_or_earlier = bool(q_toks & {"why", "kyun", "kyu", "reason", "earlier", "before", "pehle", "previous", "originally"})

    if intent == "FACT_OR_REASON" and not is_why_or_earlier and q_concepts:
        # Check if asking what tasks a specific participant owns / is working on
        if q_toks & {"working", "work", "kaam", "tasks", "task", "owns", "own", "handling", "handle", "assigned"}:
            matched_participant = None
            for p in chat.participants:
                p_first = p.strip().split()[0].lower()
                if p.lower() in q_toks or p_first in q_toks:
                    matched_participant = p
                    break
            if matched_participant is not None:
                owned_tasks = [t for t in state.tasks if t.owner == matched_participant]
                if owned_tasks:
                    summary = "; ".join(f"{t.task} ({t.status})" for t in owned_tasks)
                    refs = [ref for t in owned_tasks for ref in t.evidence[-1:]]
                    return QAResponse(
                        question=question,
                        answer=f"{matched_participant} owns: {summary}.",
                        abstained=False,
                        evidence=refs,
                        confidence="high",
                        mode="offline",
                    )

    if intent == "DECISION" or (intent == "FACT_OR_REASON" and not is_why_or_earlier):
        best_dec = None
        best_hits = 0
        if q_concepts:
            for d in state.decisions:
                hits = len((_term_concept_set(d.topic) | _term_concept_set(d.current_decision)) & q_concepts)
                if hits > best_hits:
                    best_hits = hits
                    best_dec = d
        if best_dec is not None and best_hits >= 1:
            if best_dec.status in ("open", "tentative"):
                if intent == "DECISION":
                    return _abstained_response(question, "offline")
                return None
            if best_dec.history:
                ans = f"{best_dec.current_decision} (previously: {', '.join(best_dec.history)})."
            else:
                ans = f"{best_dec.current_decision}."
            return QAResponse(
                question=question,
                answer=ans,
                abstained=False,
                evidence=best_dec.evidence[-2:],
                confidence="high",
                mode="offline",
            )

    return None


def _match_project_overview(
    question: str,
    chat: ParsedChat,
    factual: list[ChatMessage],
) -> Optional[QAResponse]:
    if not factual:
        return None
    group_name = None
    for m in chat.messages:
        if m.msg_type == "system":
            match = re.search(r'created group\s+"([^"]+)"', m.text)
            if match:
                group_name = match.group(1).strip()
                break

    early = factual[:10]
    intro_msgs = [
        m
        for m in early
        if re.search(
            r"\b(?:project|idea|marketplace|app|platform|build|building|hackathon|fest|final year|portal|system)\b",
            m.text,
            re.IGNORECASE,
        )
    ]
    if not intro_msgs:
        intro_msgs = [m for m in early if len(tokenize_raw(m.text)) >= 5][:2]
    if not intro_msgs:
        return None

    chosen = intro_msgs[:2]
    snippets = [f"{m.sender}: {_resolve_main_pronoun(m.text.strip(), m.sender or '')}" for m in chosen]
    prefix = f"Group: {group_name} — " if group_name else ""
    answer = prefix + " | ".join(snippets)
    evidence = [make_evidence_ref(m) for m in chosen]
    return QAResponse(
        question=question,
        answer=answer,
        abstained=False,
        evidence=evidence,
        confidence="medium",
        mode="offline",
    )


def _answer_offline(chat: ParsedChat, question: str) -> QAResponse:
    retrieval = retrieve_context(chat, question)
    factual = retrieval.messages
    if not factual:
        return _abstained_response(question, "offline")

    intent = _classify_intent(question)
    focus_terms = _extract_focus_terms(question)
    state = _extract_offline_state(chat)

    if (not focus_terms or set(focus_terms) <= {"idea", "app", "group"}) and _PROJECT_OVERVIEW_RE.search(question):
        overview = _match_project_overview(question, chat, factual)
        if overview is not None:
            return verify_qa_response(overview, chat)

    if not _passes_grounding_guard(question, intent, focus_terms, factual, chat, state):
        return _abstained_response(question, "offline")

    # Try state-backed answer first for structured intents
    state_resp = _match_state_answer(question, intent, focus_terms, state, chat)
    if state_resp is not None:
        return verify_qa_response(state_resp, chat)

    # Chronological retrieval fallback
    scores = retrieval.scores
    max_score = max(scores.values(), default=0.0)
    if max_score < 0.08:
        return _abstained_response(question, "offline")

    # Prefer latest messages among top-scoring candidates (within 75% of max_score)
    high_hits = [m for m in factual if scores.get(m.id, 0.0) >= max(0.08, max_score * 0.65)]
    if not high_hits:
        return _abstained_response(question, "offline")

    # Sort descending by recency among strong hits, or pick top 2 by score + recency
    ranked = sorted(
        high_hits,
        key=lambda m: (round(scores.get(m.id, 0.0), 2), m.id),
        reverse=True,
    )
    primary = ranked[0]
    cited_msgs: list[ChatMessage] = [primary]

    # Include immediate confirmation/decision turns following primary in the same short thread
    if primary.text.strip().endswith("?") or len(ranked) > 1 or scores.get(primary.id, 0.0) > 0:
        primary_concepts = _msg_concept_set(primary)
        followups = [
            cand
            for cand in factual
            if primary.id < cand.id <= primary.id + 5
        ]
        for cand in followups:
            cand_toks = tokenize_raw(cand.text)
            shares_topic = bool(_msg_concept_set(cand) & primary_concepts)
            is_short_confirm = len(cand_toks) <= 6 and bool(
                re.search(r"^(?:yes|haan|han|ok|done|agreed|deal|noted|perfect|coming|i'?m in|\+1|same|obviously|nahi)", cand.text.strip(), re.IGNORECASE)
            )
            if (
                scores.get(cand.id, 0.0) >= max_score * 0.60
                or is_short_confirm
                or (shares_topic and re.search(r"\b(?:final|decided|agreed|wahi|yes|haan|perfect|deal|\d+)\b", cand.text, re.IGNORECASE))
            ):
                if cand not in cited_msgs:
                    cited_msgs.append(cand)
        if len(cited_msgs) > 4:
            cited_msgs = [cited_msgs[0]] + cited_msgs[-3:]
        elif len(cited_msgs) == 1 and len(ranked) > 1 and ranked[1].id != primary.id:
            cited_msgs.append(ranked[1])

    cited_msgs.sort(key=lambda m: m.id)

    snippets: list[str] = []
    evidence: list[EvidenceRef] = []
    for m in cited_msgs:
        sender = m.sender or ""
        resolved = _resolve_main_pronoun(m.text.strip(), sender)
        snippets.append(f"{sender}: {resolved}")
        evidence.append(make_evidence_ref(m))

    answer = " | ".join(snippets)
    candidate = QAResponse(
        question=question,
        answer=answer,
        abstained=False,
        evidence=evidence,
        confidence="medium" if len(cited_msgs) == 1 else "high",
        mode="offline",
    )
    return verify_qa_response(candidate, chat)


def _answer_llm(chat: ParsedChat, question: str, client: LLMClient) -> Optional[QAResponse]:
    retrieval = retrieve_context(chat, question)
    if not retrieval.messages:
        return _abstained_response(question, "llm")

    user_prompt = (
        f"Chat source: {chat.source_name}\n\n"
        f"Transcript:\n{retrieval.transcript}\n\n"
        f"Question: {question}"
    )
    raw = client.complete_json(_LLM_QA_SYSTEM_PROMPT, user_prompt, max_tokens=1000)
    if raw is None:
        return None

    abstained = bool(raw.get("abstained", False))
    answer = str(raw.get("answer", "")).strip()
    confidence = str(raw.get("confidence", "medium")).lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    evidence: list[EvidenceRef] = []
    raw_cits = raw.get("citations", [])
    if isinstance(raw_cits, list):
        for cit in raw_cits:
            if not isinstance(cit, dict):
                continue
            try:
                evidence.append(
                    EvidenceRef(
                        line_start=int(cit["line_start"]),
                        line_end=int(cit["line_end"]),
                        timestamp=str(cit["timestamp"]),
                        sender=str(cit["sender"]),
                        quote=str(cit["quote"]),
                    )
                )
            except Exception:
                continue

    candidate = QAResponse(
        question=question,
        answer=answer or ABSTENTION_ANSWER,
        abstained=abstained,
        evidence=evidence,
        confidence=confidence,  # type: ignore[arg-type]
        mode="llm",
    )
    return verify_qa_response(candidate, chat)


def answer_question(
    chat: ParsedChat,
    question: str,
    llm_client: Optional[LLMClient] = None,
) -> QAResponse:
    """Answer an English or Hinglish question with verified citations or abstention."""
    client = llm_client if llm_client is not None else LLMClient()
    mode = client.get_active_mode()

    if not question or not question.strip():
        return _abstained_response(question, mode)

    if mode == "llm":
        llm_resp = _answer_llm(chat, question, client)
        if llm_resp is not None:
            return llm_resp

    return _answer_offline(chat, question)
