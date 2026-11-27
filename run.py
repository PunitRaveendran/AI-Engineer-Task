#!/usr/bin/env python3
"""CLI entrypoint to run the Team Chat Analyzer web application."""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from src.app import create_app

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="WhatsApp Team Chat Analyzer Web App")
    parser.add_argument(
        "--chat",
        type=str,
        default=None,
        help="Path to WhatsApp chat export file (default: data/team_chat.txt)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind server")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open browser on startup",
    )

    args = parser.parse_args()

    # If --chat is passed, validate existence
    if args.chat:
        chat_path = Path(args.chat)
        if not chat_path.exists():
            print(f"Error: Chat file not found: {args.chat}", file=sys.stderr)
            sys.exit(1)
        chat_arg = str(chat_path.resolve())
    else:
        chat_arg = str(Path("data/team_chat.txt").resolve())

    app = create_app(chat_path=chat_arg)

    url = f"http://{args.host}:{args.port}"
    print(f"\n🚀 Starting CampusCart Team Chat Analyzer at {url}")
    print(f"📄 Active chat file: {chat_arg}\n")

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
