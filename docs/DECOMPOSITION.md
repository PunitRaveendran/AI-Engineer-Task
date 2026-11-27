# Decomposition (fill this in BEFORE writing code)

Commit this file on its own before any code. Write plainly. If you use AI to help you think, that's fine, but the final text must be what *you* understand. We will ask you about it.

## 1. The problem in my own words

We are building a local web application that takes any WhatsApp group chat export (`.txt` file in English, Hinglish, or both) and helps someone quickly understand what is going on in the project. A user should be able to ask questions in English or Hinglish and get clear answers backed by exact message evidence (sender, date/time, and line numbers). Just as importantly, if the chat does not actually contain the answer—for example, because something was in a deleted message, an omitted image, or never decided—the app must say `"the chat doesn't say"` instead of guessing. The app must also show a "State of the Project" overview that summarizes the latest decisions, who currently owns each task, what is still unassigned or open, and current deadlines. Finally, nothing can be hardcoded to the sample chat (`data/team_chat.txt`); it has to work on any unseen chat exported in the same WhatsApp format.

## 2. What I noticed in the data

Read `data/team_chat.txt` completely. List **at least 5 specific things** in the chat that would make it hard for a system to answer questions correctly. For each, quote the message (with date and time) and explain why it's hard.

| # | What I noticed (quote + timestamp) | Why it makes answering hard |
|---|---|---|
| 1 | **Multi-line task list + Hinglish `"Main"` (`05/10/26, 8:02 PM`, lines 17–22):**<br>`05/10/26, 8:02 PM - Aarav: Task split karte hain:`<br>`Rohan - auth (login/signup)`<br>`Priya - listings UI`<br>`Meera - payments + report/PPT`<br>`Kabir - search + chat between buyer/seller`<br>`Main - deployment` | Lines 18–22 have no timestamp or sender prefix; a naive line-by-line parser drops them or loses who sent them (`Aarav`). Worse, `"Main - deployment"` uses the Romanized Hindi pronoun `"Main"` ("I / me"), not a teammate named "Main" or a git branch—so the system must resolve `"Main"` to the message sender (`Aarav`). |
| 2 | **Decision reversal trap with literal `"final decision"` wording (`20/10/26, 8:16 PM`, line 56 vs. `02/11/26, 8:49 PM`, line 71):**<br>`20/10/26, 8:16 PM - Aarav: agreed. final decision: no Razorpay, UPI QR manual` (after `20/10/26, 8:10 PM - Meera: bad news. Razorpay ko business KYC chahiye, humare paas nahi hai. Account activate nahi hoga`)<br>later reversed at `02/11/26, 8:45 PM - Kabir: GOOD NEWS. Razorpay test mode bina KYC ke chalta hai! maine integrate kar diya, checkout chal raha hai`<br>`02/11/26, 8:49 PM - Aarav: haan. Razorpay test mode final. QR wala scrap.` | Keyword search strongly matches `"final decision: no Razorpay, UPI QR manual"` (line 56), giving the exact wrong answer unless the system tracks chronological order and sees that `02/11/26` (lines 67–71) scrapped UPI QR and went back to Razorpay test mode. |
| 3 | **Triple demo & report deadline shifts (`12/10/26`, `05/11/26`, `09/11/26`):**<br>`12/10/26, 7:30 PM - Meera: Reminder: report due 3 days before demo day. Demo day 4 Dec so report 1 Dec` (line 33)<br>`05/11/26, 6:10 PM - Aarav: URGENT. college ne demo day prepone kar diya. ab 27 Nov (Friday)` (line 74) + `05/11/26, 6:13 PM - Meera: toh report ka deadline bhi change. 24 Nov?` (line 77) + `05/11/26, 6:14 PM - Aarav: haan shayad` (line 78)<br>`09/11/26, 5:30 PM - Priya: Correction. Sir se baat hui. Demo day 26 Nov (Thursday), 27 nahi. Notice mein typo tha` (line 84) + `09/11/26, 5:32 PM - Meera: toh report 23 Nov` (line 86) + `09/11/26, 5:33 PM - Priya: yes.` (line 87) | The deadline changes three times (`4 Dec` -> `27 Nov` -> `26 Nov` for demo; `1 Dec` -> `24 Nov?` -> `23 Nov` for report). The middle update (`"24 Nov?"` / `"haan shayad"` = "yes maybe") is tentative, and the final date requires resolving a typo correction four days later. |
| 4 | **Hinglish code-switching, sarcasm, and broken `"kal"` promises (`12/10/26`, `06/11/26–09/11/26`, `10/11/26`):**<br>`12/10/26, 7:35 PM - Rohan: auth kal tak khatam. promise` (line 36)<br>`12/10/26, 7:36 PM - Priya: Sure Rohan, "kal tak" 🙄 you said that last week too` (line 37)<br>`06/11/26, 11:06 PM - Rohan: tests kal raat tak kar dunga` (line 81)<br>`07/11/26, 11:50 PM - Rohan: sorry yaar, tests nahi ho paye. kal pakka` (line 83)<br>`09/11/26, 5:40 PM - Rohan: tests ab bhi pending hain, I'll do by this Sunday` (line 89)<br>`10/11/26, 9:14 PM - Priya: great. search ka kya? abhi bhi koi nahi le raha` (line 92) | Crucial status words are Romanized Hindi (`khatam`, `nahi ho paye`, `abhi bhi koi nahi le raha`, `bacha hai`), which English-only matching misses. Also, sarcastic agreement (`Sure Rohan, "kal tak" 🙄`) and repeated `"promise"` / `"kal pakka"` statements look like completion or firm ETAs to naive sentiment/keyword rules, even though tests are still pending. |
| 5 | **System lines, `<Media omitted>`, deleted/edited markers, and interleaved replies (`03/10/26`, `16/10/26`, `12/11/26`):**<br>`03/10/26, 9:14 PM - Aarav added you` (line 3)<br>`16/10/26, 9:07 PM - Meera: Rs 800 theek hai. 5 log hain, split kar lenge <This message was edited>` (line 41)<br>`16/10/26, 9:51 PM - Aarav: <Media omitted>` (line 46)<br>`16/10/26, 9:55 PM - Aarav: This message was deleted` (line 47)<br>`12/11/26, 8:11 PM - Priya: logo ke liye 2 options bheje hain, dekho` (line 103)<br>`12/11/26, 8:11 PM - Priya: <Media omitted>` (line 104)<br>`12/11/26, 8:12 PM - Rohan: Aarav you're also coming right?` (line 105)<br>`12/11/26, 8:12 PM - Meera: second wala better lag raha, blue wala` (line 106)<br>`12/11/26, 8:13 PM - Aarav: obviously 😂` (line 107) | Important visual/deleted content (domain receipt, schema v1 diagram, logo options, deleted message) is missing from the `.txt` export, so questions about their contents must trigger `"the chat doesn't say"`. Also, lines 103–107 interleave two threads: Meera's `"second wala better lag raha, blue wala"` answers Priya's logo options (line 103), while Aarav's `"obviously 😂"` answers Rohan's meeting question (line 105)—not the logo choice. |
| 6 | **Mid-project task handoffs & unassigned scope (`19/10/26`, `24/10/26`, `02/11/26`, `10/11/26`):**<br>`19/10/26, 6:16 PM - Kabir: chat main kar lunga. search koi aur le lo please` (line 49)<br>`24/10/26, 11:20 PM - Rohan: ... auth Kabir le sakta hai? ...` (line 57) -> `24/10/26, 11:25 PM - Kabir: arre theek hai, auth bhi le leta hoon. but Rohan you do the DB schema and the tests then` (line 59) -> `24/10/26, 11:26 PM - Rohan: deal. schema + tests mere` (line 60)<br>`02/11/26, 8:50 PM - Kabir: payments ab mere paas, Meera tum report pe focus karo` (line 72)<br>`10/11/26, 9:18 PM - Rohan: main schema + tests mein hoon. search Saturday ko discuss karte hain` (line 96) | Ownership shifts multiple times: Rohan -> Kabir for `auth`; Meera -> Kabir for `payments`; Rohan picks up `DB schema + tests`; and `search` is dropped by Kabir on `19/10/26` and remains unassigned on `10/11/26`. Answering "who owns X" requires reading the latest handoff, not the initial `05/10/26` task split. |

## 3. The simplest thing that could work, and how it would fail

The simplest reasonable approach is a line-by-line keyword/TF-IDF search: split the `.txt` file on newlines, take the top 3 lines sharing the most words with the user's question, and either return those lines directly or stuff only those 3 lines into a prompt to generate an answer.

Three concrete questions on `data/team_chat.txt` it would get wrong:
1. **"What payment gateway are we using?"** — Keyword search gives the highest score to `20/10/26, 8:16 PM - Aarav: agreed. final decision: no Razorpay, UPI QR manual` (line 56) because of the words `"final decision"` and `"Razorpay"`, completely missing `02/11/26, 8:49 PM - Aarav: haan. Razorpay test mode final. QR wala scrap.` (line 71) two weeks later.
2. **"Who is responsible for deployment?"** — Splitting on newlines separates `Main - deployment` (line 22) from `05/10/26, 8:02 PM - Aarav: Task split karte hain:` (line 17). A naive matcher either drops line 22 (no timestamp) or reports `"Main"` as the owner instead of resolving the multi-line message back to `Aarav` (and Hinglish `"Main"` = "I/me").
3. **"Which logo did the team finalize?"** — Keyword search matches `12/11/26, 8:12 PM - Meera: second wala better lag raha, blue wala` (line 106) and `12/11/26, 8:13 PM - Aarav: obviously 😂` (line 107), causing the system to falsely claim the team finalized the blue logo. In reality, the logo images are `<Media omitted>` (line 104), Meera only shared a preference, Aarav's `"obviously 😂"` was answering Rohan's interleaved meeting question (line 105), and no logo decision was made—so the honest answer is `"the chat doesn't say"` (or that only a preference for the blue second option was expressed, with no final decision).

## 4. Break it into sub-problems

1. **WhatsApp Chat Parser (`src/parser.py`)**
   - **Input:** Raw WhatsApp `.txt` export file (various timestamp formats like 12h/24h, `[DD/MM/YY, HH:MM:SS]`, `\u202f` spaces, CRLF/BOM, multi-line messages).
   - **Output:** Structured `ParsedChat` with ordered `ChatMessage` items (`id`, `line_start`, `line_end`, `timestamp_raw`, `timestamp_iso`, `sender`, `text`, `raw_text`, `msg_type` in `user`/`system`/`media_omitted`/`deleted`, `is_edited`) and `participants`.
   - **How I'll know it's working:** Run `pytest tests/test_parser.py` on `data/team_chat.txt` (verifying 107 lines, lines 17–22 merged into one message by `Aarav`, system/media/deleted/edited flags) and on synthetic 24h/bracketed test chats.

2. **Context & Hinglish-Aware Retriever (`src/retriever.py`)**
   - **Input:** `ParsedChat` and an English/Hinglish question (plus a context budget).
   - **Output:** Either the full line-numbered chronological transcript (when within budget) or top-k relevant chronological message windows with neighboring context preserved.
   - **How I'll know it's working:** Unit tests verify Hinglish queries (e.g., `"search kaun kar raha hai?"`, `"demo kab hai?"`) retrieve the right line ranges in time order and preserve surrounding reply windows (such as lines 103–107).

3. **Hybrid Reasoning Engine — LLM + Offline Fallback (`src/llm_client.py`, `src/qa_engine.py`)**
   - **Input:** Question + chronological retrieved context (or full `ParsedChat`), configured via `.env` (`LLM_PROVIDER=auto|openai|offline`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
   - **Output:** Candidate `QAResponse` containing an answer (or `"the chat doesn't say"`), `abstained` boolean, `EvidenceRef` citations, `confidence`, and `mode`.
   - **How I'll know it's working:** Run tests on `data/team_chat.txt` and unseen synthetic chats in offline mode (and with an OpenAI-compatible key when present), checking English/Hinglish Q&A, reversal handling, and abstention.

4. **Project State Extractor (`src/state_extractor.py`)**
   - **Input:** Chronologically ordered `ParsedChat`.
   - **Output:** `ProjectState` containing `decisions` (current value, status, supersession history), `tasks` (owner, status, notes), `open_items` (unassigned/undecided/upcoming), and `deadlines` (current date, previous dates), each with `EvidenceRef` citations.
   - **How I'll know it's working:** Run `pytest tests/test_qa_and_state.py` verifying that `data/team_chat.txt` yields Razorpay test mode (with UPI QR in history), `search` unassigned, `deployment` owned by Aarav, `auth` owned by Kabir (done), and `demo day = 26 Nov` (superseding `4 Dec` and `27 Nov`), and run the same extractor on unseen synthetic chats with different names/topics.

5. **Citation & Abstention Verifier (`src/verifier.py`)**
   - **Input:** Candidate `QAResponse` or `ProjectState` + `ParsedChat`.
   - **Output:** Validated `QAResponse` / `ProjectState` where every `EvidenceRef` is verified against real `ChatMessage` lines, senders, timestamps, and quotes; any answer lacking valid evidence (or relying on deleted/omitted media) is forced to `"the chat doesn't say"`.
   - **How I'll know it's working:** Unit tests pass fake line numbers, wrong senders, or deleted-message references and confirm the verifier rejects them and outputs `"the chat doesn't say"`.

6. **Single-Command CLI & Local Web UI (`run.py`, `src/web/app.py`, `src/web/static/*`)**
   - **Input:** `python run.py --chat <path>`, HTTP requests (`/api/health`, `/api/load`, `/api/upload`, `/api/qa`, `/api/state`, `/api/messages`), and uploaded `.txt` chats.
   - **Output:** Browser UI preloaded with the chat, showing Q&A with verified evidence cards, the "State of the Project" dashboard, and a line-numbered transcript.
   - **How I'll know it's working:** Run `pytest tests/test_web_app.py` (checking all endpoints, chat upload, and blank-question error handling) and launch `python run.py --chat data/team_chat.txt --no-browser` to verify `/api/health` and UI rendering.

### Diagram

```
  CLI: python run.py --chat <path> [--host 127.0.0.1] [--port 8000] [--no-browser]
         │
         ▼
  ┌─────────────────────────┐     REST API      ┌──────────────────────────────┐
  │ FastAPI Server          │ ◄───────────────► │ Web UI (index.html/js/css)   │
  │ (src/web/app.py)        │   /api/health     │ - Chat Loader / File Upload  │
  │ + Static Assets         │   /api/load       │ - Hinglish/English Q&A Panel │
  └───────────┬─────────────┘   /api/upload     │ - Verified Evidence Cards    │
              │                 /api/qa         │ - Project State Dashboard    │
              ▼                 /api/state      │ - Line-Numbered Transcript   │
  ┌─────────────────────────┐   /api/messages   └──────────────────────────────┘
  │ WhatsApp Chat Parser    │
  │ (src/parser.py)         │  Multi-format timestamps, \u202f, multi-line
  └───────────┬─────────────┘  spans, system/media/deleted/edited classification
              │
      ┌───────┴──────────────────────────────────┐
      ▼                                          ▼
  ┌─────────────────────────┐      ┌─────────────────────────────────┐
  │ Context & Retrieval     │      │ Project State Extractor         │
  │ (src/retriever.py)      │      │ (src/state_extractor.py)        │
  │ - Full context <= budget│      │ - Chronological decisions       │
  │ - Hinglish-aware TF-IDF │      │ - Task ownership & status       │
  │   + neighbor windows    │      │ - Open/unassigned & deadlines   │
  └───────────┬─────────────┘      └───────────────┬─────────────────┘
              │                                    │
              └──────────────┬─────────────────────┘
                             ▼
              ┌─────────────────────────────┐
              │ Hybrid LLM / Offline Client │  OpenAI-compatible (.env) +
              │ (src/llm_client.py)         │  general-purpose offline NLP
              └──────────────┬──────────────┘
                             ▼
              ┌─────────────────────────────┐
              │ Citation & Abstention Guard │  Verifies line/sender/timestamp;
              │ (src/verifier.py)           │  forces "the chat doesn't say"
              └─────────────────────────────┘  when evidence is missing
```

## 5. What I don't know yet

- **Exact WhatsApp export variations in unseen evaluation chats:** Real exports vary across iOS vs. Android (`[DD/MM/YY, HH:MM:SS]`, 24-hour clocks, 4-digit years, `\u202f` narrow no-break space before AM/PM, UTF-8 BOM). *How I'll find out:* Test parser regexes against synthetic fixtures covering all of these formats and check WhatsApp export format examples.
- **Whether an LLM API key will be configured during evaluation:** The system may be run with an OpenAI-compatible API key in `.env` or completely offline without keys. *How I'll find out:* Inspect `.env` / environment handling and build `LLM_PROVIDER=auto` with an OpenAI-compatible client plus a general-purpose offline Hinglish/English NLP fallback so both modes work out of the box.
- **How well Hinglish normalization generalizes to unseen topics and phrasing:** Romanized Hindi spelling varies (`nahi`/`nahin`, `kaun`/`kon`, `karunga`/`karungi`, `raha`/`rahi`). *How I'll find out:* Build a general-purpose Hinglish pronoun/negation/status normalization layer and test it on newly written unseen synthetic Hinglish chats with completely different participants and topics.
- **Where to set the abstention threshold so it neither hallucinates nor over-abstains:** Too strict and valid answers turn into `"the chat doesn't say"`; too loose and weak keyword overlaps fabricate answers. *How I'll find out:* Run at least 10 hand-worked questions on `data/team_chat.txt` (including unanswerable traps like deleted/media messages) plus unseen chat tests, and tune the verifier and scoring rules against them.

## 6. Build order

1. **Data contracts & baseline (`src/models.py`, `.env.example`, `requirements.txt`, `tests/test_models.py`):** Define Pydantic v2 schemas for messages, evidence references, Q&A responses, and project state first so every module agrees on exact shapes.
2. **Format-tolerant WhatsApp parser (`src/parser.py`, `tests/test_parser.py`):** Turn raw `.txt` chats into line-numbered `ParsedChat` objects with multi-line merging and `system`/`media_omitted`/`deleted`/`edited` classification.
3. **Smallest end-to-end Q&A + Verification + State slice (`src/retriever.py`, `src/llm_client.py`, `src/verifier.py`, `src/qa_engine.py`, `src/state_extractor.py`, `tests/test_qa_and_state.py`):** Get "chat in, verified answer (or `'the chat doesn't say'`) + project state out" working via Python tests before building UI polish.
4. **Single-command FastAPI web app (`run.py`, `src/web/app.py`, `src/web/static/*`, `tests/test_web_app.py`):** Expose the working core through `python run.py --chat <path>` with chat upload/switching, evidence cards, and the Project State dashboard.
5. **Evaluation & unseen generalization (`scripts/evaluate.py`, `tests/fixtures/*.txt`, `tests/test_generalization.py`, `docs/FINAL_NOTES.md`):** Score the system honestly on 10+ hand-worked questions and unseen synthetic chats, fix gaps, and document failures clearly.

*Why this order:* Parsing bugs silently break everything downstream, so locking down the data model and parser first keeps the foundation solid. Proving Q&A, chronological state tracking, and abstention verification in code before building the UI avoids wasting time on frontend wiring for unstable logic, and saving generalization testing as an explicit step catches accidental assumptions early.

## 7. Where I'll use AI, and where I won't

- **Where I WILL use AI:**
  1. **Optional runtime reasoning (`src/llm_client.py`):** When an OpenAI-compatible API key is provided in `.env`, an LLM can interpret nuanced Hinglish phrasing, sarcasm, and multi-turn context over the chronological transcript.
  2. **Implementation & test-fixture assistance:** Drafting repetitive FastAPI endpoint boilerplate, frontend HTML/CSS layout, and diverse synthetic WhatsApp chat fixtures to test generalization across topics and formats.
- **Where I WON'T use AI:**
  1. **Problem decomposition and data contracts (`docs/DECOMPOSITION.md`, `src/models.py`):** Designed from reading the actual chat and specification so every invariant (`EvidenceRef`, `"the chat doesn't say"`, chronological state fields) is explicit.
  2. **Chat parsing (`src/parser.py`):** Implemented with deterministic regexes and line-state logic—line numbers, timestamps, multi-line spans, and `<Media omitted>` / deleted markers must be 100% reproducible, never guessed by an LLM.
  3. **Citation & abstention verification (`src/verifier.py`):** Implemented purely in deterministic Python so any answer lacking verified `line_start..line_end`, `sender`, `timestamp`, and quote matches—or citing deleted/omitted media—is blocked and replaced with `"the chat doesn't say"`.
  4. **Hand-worked test set & honest evaluation (`docs/FINAL_NOTES.md`):** I will write and verify the 10+ ground-truth questions/answers and score failures by hand rather than letting an AI grade its own output.
