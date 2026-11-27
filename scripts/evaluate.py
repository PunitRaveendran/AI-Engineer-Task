#!/usr/bin/env python3
"""Offline evaluation script: runs >=10 hand-worked Q&A questions against the system.

Usage:
    python scripts/evaluate.py --chat data/team_chat.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import LLMClient
from src.parser import parse_chat_file
from src.qa_engine import answer_question
from src.state_extractor import extract_project_state

# 10+ hand-worked Q&A test questions against data/team_chat.txt
# Correct answers verified by reading the chat manually.
TEST_QUESTIONS = [
    {
        "id": 1,
        "question": "What backend framework did the team decide to use?",
        "correct_keywords": ["django"],
        "should_abstain": False,
        "note": "Decided 03/10/26: Django backend (line 12-23)",
    },
    {
        "id": 2,
        "question": "What frontend framework was chosen?",
        "correct_keywords": ["react"],
        "should_abstain": False,
        "note": "React frontend decided line 11-23",
    },
    {
        "id": 3,
        "question": "Which database are they using?",
        "correct_keywords": ["postgres"],
        "should_abstain": False,
        "note": "Postgres decided line 15-16",
    },
    {
        "id": 4,
        "question": "Domain kahan se kharida aur kitne ka pada?",
        "correct_keywords": ["namecheap", "650"],
        "should_abstain": False,
        "note": "Namecheap Rs650, line 43-45",
    },
    {
        "id": 5,
        "question": "What is the current payment method decided for the demo?",
        "correct_keywords": ["razorpay"],
        "should_abstain": False,
        "note": "Reversed from UPI QR back to Razorpay test mode, line 71",
    },
    {
        "id": 6,
        "question": "Who is responsible for deployment?",
        "correct_keywords": ["aarav"],
        "should_abstain": False,
        "note": "Aarav - deployment, line 17-22; deploying on Render",
    },
    {
        "id": 7,
        "question": "Who owns auth after Rohan handed it off?",
        "correct_keywords": ["kabir"],
        "should_abstain": False,
        "note": "Kabir took auth from Rohan, line 59; auth done line 90",
    },
    {
        "id": 8,
        "question": "What is the final demo day date?",
        "correct_keywords": ["26", "nov"],
        "should_abstain": False,
        "note": "26 Nov Thursday, corrected from 27 Nov (which was a typo), line 84-86",
    },
    {
        "id": 9,
        "question": "What is the report submission deadline?",
        "correct_keywords": ["23", "nov"],
        "should_abstain": False,
        "note": "23 Nov, line 86-87",
    },
    {
        "id": 10,
        "question": "Which feature is still unassigned and nobody is working on?",
        "correct_keywords": ["search"],
        "should_abstain": False,
        "note": "Search feature unassigned, line 49-50, 92-96",
    },
    {
        "id": 11,
        "question": "What is Priya's CGPA?",
        "correct_keywords": [],
        "should_abstain": True,
        "note": "Chat doesn't mention Priya's CGPA",
    },
    {
        "id": 12,
        "question": "What did Aarav write in his deleted message?",
        "correct_keywords": [],
        "should_abstain": True,
        "note": "Message was deleted, chat doesn't say - line 47",
    },
    {
        "id": 13,
        "question": "Who is responsible for the report and PPT?",
        "correct_keywords": ["meera"],
        "should_abstain": False,
        "note": "Meera owns report+PPT fully, line 72-73",
    },
    {
        "id": 14,
        "question": "What deployment platform was chosen?",
        "correct_keywords": ["render"],
        "should_abstain": False,
        "note": "Render decided line 66",
    },
]


def run_evaluation(chat_path: str) -> None:
    print(f"\n{'='*60}")
    print(f"WhatsApp Team Chat Analyzer — Evaluation Report")
    print(f"{'='*60}")
    print(f"Chat file: {chat_path}\n")

    # Parse
    parsed = parse_chat_file(chat_path)
    print(f"Parsed {len(parsed.messages)} messages from {parsed.total_lines} lines.")
    print(f"Participants: {', '.join(parsed.participants)}\n")

    # State
    llm = LLMClient()
    mode = llm.get_active_mode()
    print(f"Mode: {mode.upper()}\n")
    state = extract_project_state(parsed, llm)

    print("--- PROJECT STATE ---")
    print(f"Decisions ({len(state.decisions)}):")
    for d in state.decisions:
        hist = f"  (was: {' → '.join(d.history)})" if d.history else ""
        print(f"  • {d.topic}: {d.current_decision}{hist}")

    print(f"\nTasks ({len(state.tasks)}):")
    for t in state.tasks:
        print(f"  • [{t.status}] {t.task} → {t.owner or 'Unassigned'}")

    print(f"\nOpen/Unassigned Items ({len(state.open_items)}):")
    for o in state.open_items:
        print(f"  • [{o.category}] {o.item}")

    print(f"\nDeadlines ({len(state.deadlines)}):")
    for dl in state.deadlines:
        prev = f"  (was: {', '.join(dl.previous_dates)})" if dl.previous_dates else ""
        print(f"  • {dl.label}: {dl.current_date}{prev}")

    print(f"\n{'='*60}")
    print("--- Q&A EVALUATION ---\n")

    correct = 0
    total = len(TEST_QUESTIONS)
    results = []

    for q in TEST_QUESTIONS:
        resp = answer_question(parsed, q["question"], llm)
        answer_lower = resp.answer.lower()

        if q["should_abstain"]:
            is_correct = resp.abstained
            status = "✓" if is_correct else "✗"
            system_answer = resp.answer
        else:
            is_correct = not resp.abstained and all(
                kw.lower() in answer_lower for kw in q["correct_keywords"]
            )
            status = "✓" if is_correct else "✗"
            system_answer = resp.answer

        if is_correct:
            correct += 1

        results.append({
            "id": q["id"],
            "status": status,
            "question": q["question"],
            "expected": "ABSTAIN" if q["should_abstain"] else " + ".join(q["correct_keywords"]),
            "got": system_answer[:100],
            "note": q["note"],
            "evidence_count": len(resp.evidence),
        })

        # Print result
        print(f"Q{q['id']}: {status} {q['question']}")
        print(f"   Expected: {'ABSTAIN' if q['should_abstain'] else ' + '.join(q['correct_keywords'])}")
        print(f"   Got:      {system_answer[:100]}")
        if resp.evidence:
            ev = resp.evidence[0]
            print(f"   Evidence: [{ev.sender}, L{ev.line_start}] \"{ev.quote[:60]}\"")
        print()

    print(f"{'='*60}")
    print(f"SCORE: {correct} / {total} correct  ({100*correct//total}%)")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the chat analyzer Q&A system")
    parser.add_argument(
        "--chat",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "team_chat.txt"),
        help="Path to WhatsApp chat export file",
    )
    args = parser.parse_args()
    run_evaluation(args.chat)


if __name__ == "__main__":
    main()
