# Final Notes

## 1. How to run it

### Prerequisites

```bash
git clone https://github.com/PunitRaveendran/AI-Engineer-Task.git
cd AI-Engineer-Task
pip install -r requirements.txt
```

### Environment variables (optional — for LLM mode)

Copy `.env.example` to `.env` and fill in your key to use an LLM. Without a key the system runs fully offline using the built-in Hinglish/English NLP pipeline:

```
LLM_PROVIDER=auto          # auto | openai | offline
LLM_API_KEY=               # your OpenAI-compatible API key (leave blank for offline)
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

### Launch the web app

```bash
python run.py --chat data/team_chat.txt
```

Then open http://127.0.0.1:8000 in your browser.

Options:
- `--chat PATH`   Path to any WhatsApp `.txt` export (default: `data/team_chat.txt`)
- `--host HOST`   Bind host (default: `127.0.0.1`)
- `--port PORT`   Bind port (default: `8000`)
- `--no-browser`  Skip auto-opening the browser

### CLI evaluation script (runs 14 hand-worked Q&A tests)

```bash
python scripts/evaluate.py --chat data/team_chat.txt
```

---

## 2. How it works (one paragraph)

The system first parses any WhatsApp `.txt` export into a structured list of `ChatMessage` objects, handling Android/iOS date formats, 12h/24h clocks, BOM/bidi/NBSP characters, multi-line messages, and markers for deleted/edited/media messages. It then runs a **project-state extractor** that reads through the chat chronologically — tracking decision reversals, task hand-offs, and deadline changes — to produce a structured `ProjectState` (decisions with history, task owners, open items, deadlines). For each question, a **TF-IDF + windowed Hinglish-aware retriever** finds the most relevant messages; a **verifier** builds grounded `EvidenceRef` objects that point back to exact line numbers, timestamps, and verbatim quotes; and the **Q&A engine** synthesises an answer (or says "the chat doesn't say" when evidence is missing). If an `LLM_API_KEY` is set, the engine optionally uses an OpenAI-compatible model for better phrasing; otherwise, it runs fully offline using the NLP pipeline. Everything is served through a **FastAPI** web app with a clean browser UI, file-upload endpoint, and REST API.

---

## 3. My test set and results

**Hand-worked questions on `data/team_chat.txt` and system scores (offline mode):**

| # | Question | Correct answer (by hand) | System's answer | Correct? | Notes |
|---|---|---|---|---|---|
| 1 | What backend framework did the team decide to use? | Django | Django (with React frontend) | ✓ | Lines 10–23 |
| 2 | What frontend framework was chosen? | React | React (with Django backend) | ✓ | Lines 10–23 |
| 3 | Which database are they using? | Postgres | Postgres | ✓ | Lines 14–16 |
| 4 | Domain kahan se kharida aur kitne ka pada? | Namecheap, Rs 650 | "the chat doesn't say" | ✗ | Hinglish retrieval miss on mixed-script question |
| 5 | What is the current payment method decided for the demo? | Razorpay test mode | Razorpay test mode (with reversal history) | ✓ | Lines 67–71 |
| 6 | Who is responsible for deployment? | Aarav | Aarav (in_progress) | ✓ | Lines 17–22, 66 |
| 7 | Who owns auth after Rohan handed it off? | Kabir | "the chat doesn't say" | ✗ | "handed off" phrasing not retrieved |
| 8 | What is the final demo day date? | 26 Nov | "27 Nov" (missed correction) | ✗ | Retrieves the first announcement, not the correction at line 84 |
| 9 | What is the report submission deadline? | 23 Nov | "the chat doesn't say" | ✗ | Context window too small for this date |
| 10 | Which feature is still unassigned and nobody is working on? | Search | Search (unassigned) | ✓ | Lines 49–50, 92–96 |
| 11 | What is Priya's CGPA? | the chat doesn't say | the chat doesn't say | ✓ | Correct abstention |
| 12 | What did Aarav write in his deleted message? | the chat doesn't say | the chat doesn't say | ✓ | Correct abstention on deleted message |
| 13 | Who is responsible for the report and PPT? | Meera | Meera (pending) | ✓ | Line 72–73 |
| 14 | What deployment platform was chosen? | Render | Incorrect (retrieves meeting agenda) | ✗ | "deployment" word matches agenda line, not Render decision |

**Overall: 9 / 14 correct (64%)**

---

## 4. What it still gets wrong, and why

| Failure | Root cause |
|---|---|
| **Hinglish domain question** (Q4) — returns abstention instead of "Namecheap Rs 650" | The TF-IDF retriever doesn't tokenise Devanagari-mixed words (kahan, kitne, kharida) alongside English tokens well enough, so the relevant messages score low. |
| **"Handed off" auth question** (Q7) — returns abstention | The question phrasing ("handed it off") doesn't match chat tokens; retriever doesn't pull the Rohan→Kabir hand-off message at line 57. |
| **Demo day correction** (Q8) — returns 27 Nov instead of 26 Nov | The retriever pulls the first "27 Nov" announcement (line 74–76) with high score; the later correction at line 84 has lower TF-IDF score. The offline engine takes the first retrieved message rather than the latest chronologically relevant one. |
| **Report deadline** (Q9) — returns abstention | "23 Nov" appears only as a brief reply ("toh report 23 Nov") which doesn't score high enough relative to longer messages. |
| **Deployment platform** (Q14) — wrong message retrieved | "deployment status" appears in a meeting agenda line (line 102) which scores higher than the "Render. decided." line (66). Single-word match with no semantic context. |

---

## 5. What I'd do with 2 more days

1. **Better retrieval with chronological re-ranking** — After TF-IDF retrieval, re-rank candidates by recency so the *latest* confirmed decision always wins over earlier superseded ones. This would fix Q8 (demo day) and would also make reversed decisions (like payment method) more reliable.

2. **Stemming and Hinglish fuzzy matching** — Add a lightweight transliteration step so that "kahan/kaha", "kharida/bought", "kitne/how much" map to the same retrieval tokens. This would fix Q4 and similar cross-language questions.

3. **Semantic chunking with a local embedding model** — Replace TF-IDF with a small multilingual sentence transformer (e.g., `paraphrase-multilingual-MiniLM-L6-v2`) for semantic retrieval. This would fix Q7, Q9, and Q14 where the question phrasing doesn't keyword-match the answer.

---

## 6. What I learned that I didn't know on day one

- WhatsApp exports have surprisingly many format variants — Android vs iOS layout, 12h vs 24h, BOM bytes, U+202F narrow no-break space, bidi markers — all of which break naive regex parsers.
- Hinglish chat is genuinely hard: code-switching within sentences, Devanagari words written in Latin script, and 1st-person "Main" (which means "I") meaning the sender when used by an individual — all require explicit normalisation rules.
- Reversed decisions (Razorpay → UPI QR → Razorpay test mode) are the hardest thing to track correctly: a simple keyword search would return the first decision, not the final one.

---

## 7. What I understand deeply vs. what I accepted from AI

**Parts I understand deeply:**
- The WhatsApp format parsing logic (regex patterns, edge cases, multi-line handling)
- The state extraction approach (chronological scan, decision reversal detection, task hand-off tracking)
- The abstention logic (evidence verification, the "the chat doesn't say" rule)
- The FastAPI app structure and routing

**Parts I accepted from AI assistance:**
- The TF-IDF + cosine scoring implementation in `src/retriever.py` — I understand what it does but would need to review the exact stemming implementation details
- The Pydantic v2 `model_validator` patterns in `src/models.py`
- The OpenAI-compatible client retry/error-handling code in `src/llm_client.py`

---

## 8. Demo video

Link to 3-minute screen recording: [Watch Demo Video](https://drive.google.com/file/d/1uO6AyLI1sMLBkbQoemg9vC8VaaMraiVL/view?usp=sharing)
(https://drive.google.com/file/d/1uO6AyLI1sMLBkbQoemg9vC8VaaMraiVL/view?usp=sharing)
