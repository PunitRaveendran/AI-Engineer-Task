"""Hinglish-aware retrieval, transcript formatting, and context windowing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.models import ChatMessage, ParsedChat

_BIDI_RE = re.compile(r"[\u200e\u200f\u202a-\u202e]+")
_TOKEN_RE = re.compile(r"\+1|[a-z0-9]+(?:'[a-z0-9]+)?")

# General-purpose Hinglish (Romanized Hindi) linguistic mappings (zero domain nouns).
HINGLISH_SYNONYMS: dict[str, tuple[str, ...]] = {
    # Interrogatives
    "kaun": ("who", "owner"),
    "kon": ("who", "owner"),
    "kisne": ("who",),
    "kisko": ("who", "whom"),
    "kiske": ("whose", "who"),
    "kiska": ("whose", "who"),
    "kya": ("what",),
    "kab": ("when", "date", "deadline", "time"),
    "kahan": ("where",),
    "kaha": ("where",),
    "kyun": ("why", "reason"),
    "kyu": ("why", "reason"),
    "kaise": ("how",),
    "kaunsa": ("which",),
    "konsa": ("which",),
    "kaunsi": ("which",),
    "konsi": ("which",),
    "kaunse": ("which",),
    "kitna": ("how", "much", "cost", "price"),
    "kitne": ("how", "much", "cost", "price"),
    "kitni": ("how", "much", "cost", "price"),
    # Pronouns
    "main": ("i", "me", "my"),
    "maine": ("i", "me"),
    "mujhe": ("me", "i"),
    "mujhko": ("me", "i"),
    "mera": ("my", "mine"),
    "meri": ("my", "mine"),
    "mere": ("my", "me"),
    "hum": ("we", "our"),
    "humne": ("we",),
    "humara": ("our",),
    "humari": ("our",),
    "humare": ("our",),
    "hamara": ("our",),
    "hamare": ("our",),
    "tum": ("you", "your"),
    "tumne": ("you",),
    "tumhara": ("your",),
    "aap": ("you",),
    "aapka": ("your",),
    "koi": ("someone", "anyone"),
    "kisi": ("someone", "anyone"),
    "sab": ("all", "everyone"),
    "sabhi": ("all", "everyone"),
    "khud": ("self", "myself"),
    # Negations & uncertainty (kept out of stopwords)
    "nahi": ("not", "no"),
    "nahin": ("not", "no"),
    "nhi": ("not", "no"),
    "na": ("not", "no"),
    "mat": ("not", "dont"),
    "bina": ("without",),
    "shayad": ("maybe", "tentative"),
    "pakka": ("confirm", "confirmed", "sure"),
    # Temporal
    "ab": ("now", "currently"),
    "abhi": ("now", "currently"),
    "pehle": ("earlier", "before", "previous"),
    "baad": ("later", "after"),
    "kal": ("tomorrow", "yesterday"),
    "aaj": ("today",),
    "parso": ("later",),
    "raat": ("night",),
    "subah": ("morning",),
    "tak": ("by", "until"),
    "din": ("day",),
    "hafte": ("week",),
    "hafta": ("week",),
    "mahina": ("month",),
    "mahine": ("month",),
    # Action / status / confirmation verbs
    "khatam": ("done", "completed", "finished"),
    "poora": ("done", "completed"),
    "pura": ("done", "completed"),
    "bacha": ("pending", "remaining", "left"),
    "baki": ("pending", "remaining", "left"),
    "baaki": ("pending", "remaining", "left"),
    "karunga": ("will", "do"),
    "karungi": ("will", "do"),
    "karenge": ("will", "do"),
    "karega": ("will", "do"),
    "karegi": ("will", "do"),
    "lunga": ("take",),
    "lungi": ("take",),
    "kharida": ("bought", "purchased", "buy", "purchase", "from"),
    "kharidi": ("bought", "purchased", "buy", "purchase"),
    "khareed": ("buy", "purchase", "bought"),
    "khareeda": ("bought", "purchased"),
    "pada": ("cost", "paid", "price", "came to", "amount"),
    "padi": ("cost", "paid", "price"),
    "liya": ("took", "bought", "purchased", "got"),
    "leta": ("take",),
    "leti": ("take",),
    "lenge": ("take",),
    "lena": ("take",),
    "lene": ("take",),
    "le": ("take",),
    "rakhte": ("keep", "set", "schedule"),
    "rakho": ("keep", "set", "schedule"),
    "rakha": ("keep", "kept"),
    "rakhenge": ("keep", "schedule"),
    "bheja": ("sent", "send"),
    "bheje": ("sent", "send"),
    "bhej": ("send", "sending"),
    "chalta": ("works", "working"),
    "chalega": ("works",),
    "chal": ("working", "progress"),
    "band": ("drop", "stop"),
    "hatana": ("drop", "remove"),
    "hatao": ("drop", "remove"),
    "badal": ("change", "shift"),
    "badla": ("changed", "shifted"),
    "badalenge": ("change", "shift"),
    "kaam": ("work", "task"),
    "samay": ("time",),
    "waqt": ("time",),
    "paisa": ("cost", "price", "money"),
    "paise": ("cost", "price", "money"),
    "kharcha": ("cost", "expense"),
    "rupay": ("cost", "price"),
    "rs": ("cost", "price", "rupees"),
    "haan": ("yes", "agreed"),
    "han": ("yes", "agreed"),
    "theek": ("ok", "fine", "agreed"),
    "thik": ("ok", "fine", "agreed"),
    "mushkil": ("difficult", "hard", "unable"),
    "zyada": ("more", "extra", "overload"),
    "doosra": ("second",),
    "dusra": ("second",),
    "zarurat": ("need", "necessary"),
    "zaroorat": ("need", "necessary"),
    "bana": ("build", "create", "make"),
    "banaya": ("built", "created"),
    "dekh": ("check", "look"),
    "dekhte": ("check", "later"),
    "dekho": ("check", "look"),
    "baat": ("talk", "discussion"),
    "mil": ("meet", "got"),
    "mila": ("got", "found"),
    "shuru": ("start", "begin"),
    "tay": ("final", "decide"),
    "tai": ("final", "decide"),
    "finalise": ("final", "finalize", "decided"),
    "finalize": ("final", "decided"),
    "finalized": ("final", "decided"),
    "hua": ("done", "happened"),
    "hui": ("done", "happened"),
    "hoga": ("will", "be"),
    "hogi": ("will", "be"),
    "chahiye": ("need", "require"),
    "aaya": ("came", "arrived"),
    "bola": ("said", "told"),
    "boli": ("said", "told"),
    "batao": ("tell",),
    "bataya": ("told",),
    "karo": ("do",),
    "kiya": ("did", "done"),
    "liye": ("for",),
    "wahi": ("same",),
    "yahan": ("here",),
    "yaha": ("here",),
    "wahan": ("there",),
    "waha": ("there",),
    "kyunki": ("because",),
    "kyuki": ("because",),
    "lekin": ("but",),
    "magar": ("but",),
    "naya": ("new",),
    "nayi": ("new",),
    "purana": ("old", "previous"),
    "purani": ("old", "previous"),
    "log": ("people", "team"),
    "sasta": ("cheaper", "cheap"),
}

# Stopwords explicitly EXCLUDE negations (not, no, nahi, nhi, na, mat, without, bina)
# and interrogatives (who, what, when, where, why, how, which, kaun, kya, kab, kahan, kyun, kaise).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "can",
        "may",
        "might",
        "shall",
        "has",
        "have",
        "had",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "as",
        "into",
        "about",
        "and",
        "or",
        "but",
        "if",
        "so",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "we",
        "our",
        "you",
        "your",
        "i",
        "me",
        "my",
        "there",
        "here",
        "hai",
        "hain",
        "tha",
        "thi",
        "the",
        "ko",
        "ka",
        "ki",
        "ke",
        "se",
        "pe",
        "mein",
        "me",
        "toh",
        "bhi",
        "hi",
        "aur",
        "ya",
        "kar",
        "karte",
        "raha",
        "rahi",
        "rahe",
        "gaya",
        "gayi",
        "ho",
        "yaar",
        "bhai",
        "arre",
        "ye",
        "woh",
        "wo",
        "wala",
        "wali",
        "wale",
        "par",
        "agar",
        "karke",
    }
)

NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "nahi", "nahin", "nhi", "na", "mat", "never", "without", "bina", "none"}
)

INTERROGATIVE_TOKENS: frozenset[str] = frozenset(
    {
        "who",
        "whom",
        "whose",
        "what",
        "when",
        "where",
        "why",
        "how",
        "which",
        "kaun",
        "kon",
        "kisne",
        "kisko",
        "kiske",
        "kiska",
        "kya",
        "kab",
        "kahan",
        "kaha",
        "kyun",
        "kyu",
        "kaise",
        "kaunsa",
        "konsa",
        "kaunsi",
        "konsi",
        "kaunse",
        "kitna",
        "kitne",
        "kitni",
    }
)

SHORT_CONFIRMATION_RE = re.compile(
    r"^(?:yes+|haan+|han+|ok(?:ay)?|done|agreed|deal|noted|perfect|obviously|coming|"
    r"i'?m in|\+1|same|sure|theek hai|thik hai|haan shayad|nahi|nope)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievalResult:
    """Retrieved chronological context window and relevance scores."""

    messages: list[ChatMessage]
    transcript: str
    used_full_context: bool
    scores: dict[int, float]


def stem_token(tok: str) -> str:
    """Lightweight morphological stemmer for English/Hinglish lexical matching."""
    if len(tok) <= 3 or tok.isdigit() or tok == "+1":
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ment") and len(tok) > 6:
        return tok[:-4]
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4 and not tok.endswith("ss"):
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize_raw(text: str) -> list[str]:
    """Lowercase tokenization preserving +1, contractions, and alphanumeric tokens."""
    cleaned = _BIDI_RE.sub("", text).lower()
    return _TOKEN_RE.findall(cleaned)


def normalize_hinglish_tokens(text: str, *, include_stopwords: bool = True) -> list[str]:
    """Tokenize text and expand general-purpose Hinglish words to English equivalents."""
    raw_tokens = tokenize_raw(text)
    expanded: list[str] = []
    seen_pos: set[str] = set()

    def _emit(t: str) -> None:
        if not include_stopwords and t in STOPWORDS and t not in NEGATION_TOKENS and t not in INTERROGATIVE_TOKENS:
            return
        if t not in seen_pos:
            seen_pos.add(t)
            expanded.append(t)

    for tok in raw_tokens:
        _emit(tok)
        stemmed = stem_token(tok)
        if stemmed != tok:
            _emit(stemmed)
        for syn in HINGLISH_SYNONYMS.get(tok, ()):
            _emit(syn)
            syn_stem = stem_token(syn)
            if syn_stem != syn:
                _emit(syn_stem)
    return expanded


def get_factual_messages(chat: ParsedChat) -> list[ChatMessage]:
    """Return user messages that carry non-empty textual content (excluding deleted/media/system)."""
    return [
        msg
        for msg in chat.messages
        if msg.msg_type == "user"
        and msg.sender is not None
        and msg.sender.strip() != ""
        and msg.text.strip() != ""
    ]


def format_message_for_prompt(msg: ChatMessage) -> str:
    """Format a message as '[L{start}-L{end}] {timestamp_raw} - {sender}: {text}'."""
    sender = msg.sender if msg.sender else "System"
    return f"[L{msg.line_start}-L{msg.line_end}] {msg.timestamp_raw} - {sender}: {msg.text}"


def format_transcript(messages: Iterable[ChatMessage]) -> str:
    """Format an ordered sequence of messages into a prompt transcript."""
    return "\n".join(format_message_for_prompt(m) for m in messages)


def _content_tokens(text: str) -> set[str]:
    tokens = normalize_hinglish_tokens(text, include_stopwords=False)
    return {
        t
        for t in tokens
        if t not in STOPWORDS
        and t not in INTERROGATIVE_TOKENS
        and (len(t) >= 2 or t == "+1" or t.isdigit())
    }


def score_messages(messages: list[ChatMessage], query: str) -> dict[int, float]:
    """Hybrid TF-IDF (word 1-2 + char_wb 3-5) + lexical overlap + recency tie-breaker."""
    if not messages:
        return {}
    if not query.strip():
        return {m.id: 0.0 for m in messages}

    docs: list[str] = []
    doc_content_sets: list[set[str]] = []
    doc_sender_tokens: list[set[str]] = []

    for msg in messages:
        sender_str = msg.sender or ""
        norm_tokens = normalize_hinglish_tokens(f"{sender_str} {msg.text}", include_stopwords=True)
        docs.append(f"{sender_str} {msg.text} {' '.join(norm_tokens)}")
        doc_content_sets.append(_content_tokens(f"{sender_str} {msg.text}"))
        doc_sender_tokens.append(set(tokenize_raw(sender_str)))

    q_norm_tokens = normalize_hinglish_tokens(query, include_stopwords=True)
    query_doc = f"{query} {' '.join(q_norm_tokens)}"
    q_content = _content_tokens(query)
    q_raw_tokens = set(tokenize_raw(query))

    n = len(messages)
    word_sims = np.zeros(n, dtype=float)
    char_sims = np.zeros(n, dtype=float)

    try:
        word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b\w+\b|\+1",
        )
        word_mat = word_vec.fit_transform(docs)
        q_word_mat = word_vec.transform([query_doc])
        word_sims = linear_kernel(q_word_mat, word_mat).ravel()
    except ValueError:
        pass

    try:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        char_mat = char_vec.fit_transform(docs)
        q_char_mat = char_vec.transform([query_doc])
        char_sims = linear_kernel(q_char_mat, char_mat).ravel()
    except ValueError:
        pass

    scores: dict[int, float] = {}
    denom_recency = max(1, n - 1)
    for idx, msg in enumerate(messages):
        overlap = 0.0
        if q_content:
            matched = q_content & doc_content_sets[idx]
            # Weight longer/distinguishing terms higher than very short tokens.
            weighted_hits = sum(1.4 if len(t) >= 5 else 1.0 for t in matched)
            weighted_total = sum(1.4 if len(t) >= 5 else 1.0 for t in q_content)
            overlap = weighted_hits / max(1.0, weighted_total)

        sender_bonus = 0.12 if (q_raw_tokens & doc_sender_tokens[idx]) else 0.0
        base = 0.45 * float(word_sims[idx]) + 0.20 * float(char_sims[idx]) + 0.35 * overlap + sender_bonus
        recency = idx / denom_recency
        # Recency acts as a tie-breaker on relevant messages, without inflating 0-relevance noise.
        score = base + (0.04 * recency if base > 0.04 else 0.001 * recency)
        scores[msg.id] = round(score, 6)

    return scores


def _is_short_confirmation(msg: ChatMessage) -> bool:
    tokens = tokenize_raw(msg.text)
    if not tokens or len(tokens) > 6:
        return False
    return bool(SHORT_CONFIRMATION_RE.match(msg.text.strip()))


def _addresses_participant(text: str, participant: str | None) -> bool:
    if not participant:
        return False
    first_name = participant.strip().split()[0].lower()
    if not first_name:
        return False
    return bool(re.search(rf"\b{re.escape(first_name)}\b", text.lower()))


def _has_intervening_media_or_deleted(
    chat: ParsedChat, prev_msg: ChatMessage, next_msg: ChatMessage
) -> bool:
    for m in chat.messages:
        if prev_msg.id < m.id < next_msg.id and m.msg_type in ("media_omitted", "deleted"):
            return True
    return False


def retrieve_context(
    chat: ParsedChat,
    query: str,
    *,
    max_chars: int = 16000,
    top_k: int = 12,
    window_radius: int = 1,
) -> RetrievalResult:
    """Return full factual transcript if <= max_chars, else top-k + addressee-aware neighbors."""
    factual = get_factual_messages(chat)
    scores = score_messages(factual, query)
    full_transcript = format_transcript(factual)

    if len(full_transcript) <= max_chars:
        return RetrievalResult(
            messages=factual,
            transcript=full_transcript,
            used_full_context=True,
            scores=scores,
        )

    if not factual:
        return RetrievalResult(
            messages=[],
            transcript="",
            used_full_context=True,
            scores=scores,
        )

    ranked_indices = sorted(
        range(len(factual)),
        key=lambda i: (scores.get(factual[i].id, 0.0), factual[i].id),
        reverse=True,
    )
    hit_indices = ranked_indices[: max(1, top_k)]
    hit_priority: dict[int, float] = {i: scores.get(factual[i].id, 0.0) for i in hit_indices}

    selected_indices: set[int] = set()
    for idx in hit_indices:
        # Base window around hit
        for offset in range(-window_radius, window_radius + 1):
            nb = idx + offset
            if 0 <= nb < len(factual):
                if offset > 0 and _is_short_confirmation(factual[nb]):
                    # Guard against conflating interleaved threads: check if nb answers an earlier
                    # message addressing nb.sender or if media/deleted intervened.
                    addressed_earlier = False
                    for back in range(1, 4):
                        cand = nb - back
                        if cand >= 0 and _addresses_participant(factual[cand].text, factual[nb].sender):
                            addressed_earlier = True
                            selected_indices.add(cand)
                            break
                    if addressed_earlier or _has_intervening_media_or_deleted(chat, factual[idx], factual[nb]):
                        if addressed_earlier:
                            selected_indices.add(nb)
                        continue
                selected_indices.add(nb)

        # Forward short confirmation linking (up to +2)
        for fwd in range(1, 3):
            nb = idx + fwd
            if nb < len(factual) and _is_short_confirmation(factual[nb]):
                if _has_intervening_media_or_deleted(chat, factual[idx], factual[nb]):
                    continue
                # Ensure nb isn't replying to a different addressed question right before it
                addressed_elsewhere = any(
                    0 <= nb - b < idx and _addresses_participant(factual[nb - b].text, factual[nb].sender)
                    for b in range(1, 4)
                )
                if not addressed_elsewhere:
                    selected_indices.add(nb)
                    hit_priority.setdefault(nb, scores.get(factual[idx].id, 0.0) * 0.9)

        # Backward linking if the hit itself is a short confirmation/reply
        if _is_short_confirmation(factual[idx]) or len(tokenize_raw(factual[idx].text)) <= 4:
            linked_question = False
            for back in range(1, 4):
                cand = idx - back
                if cand >= 0 and _addresses_participant(factual[cand].text, factual[idx].sender):
                    selected_indices.add(cand)
                    linked_question = True
                    break
            if not linked_question and idx - 1 >= 0:
                selected_indices.add(idx - 1)

    ordered = sorted(selected_indices)
    # Trim lowest-priority peripheral messages if transcript still exceeds max_chars
    while len(ordered) > 1 and len(format_transcript(factual[i] for i in ordered)) > max_chars:
        drop_idx = min(
            ordered,
            key=lambda i: (hit_priority.get(i, scores.get(factual[i].id, 0.0)), factual[i].id),
        )
        ordered.remove(drop_idx)

    selected_msgs = [factual[i] for i in ordered]
    transcript = format_transcript(selected_msgs)
    if len(transcript) > max_chars and len(selected_msgs) == 1:
        transcript = transcript[:max_chars]

    return RetrievalResult(
        messages=selected_msgs,
        transcript=transcript,
        used_full_context=False,
        scores=scores,
    )
