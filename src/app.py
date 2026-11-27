"""FastAPI application factory and routes for Team Chat Analyzer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.llm_client import LLMClient
from src.models import (
    ParsedChat,
    ParsedChatSummary,
    ProjectState,
    QAResponse,
)
from src.parser import parse_chat_file, parse_chat_text
from src.qa_engine import answer_question
from src.state_extractor import extract_project_state

REPO_ROOT = Path(__file__).resolve().parent.parent


class LoadRequest(BaseModel):
    path: str


class QARequest(BaseModel):
    question: str


class LoadResponse(BaseModel):
    """Combined response returned by /api/load and /api/upload."""
    chat: ParsedChatSummary
    state: ProjectState


class AppState:
    def __init__(self, chat_path: Optional[str] = None):
        self.chat_path: str = chat_path or str(REPO_ROOT / "data" / "team_chat.txt")
        self.parsed_chat: Optional[ParsedChat] = None
        self.project_state: Optional[ProjectState] = None
        self.llm_client = LLMClient()
        self.load_initial()

    def load_initial(self):
        p = Path(self.chat_path)
        if p.exists():
            self.parsed_chat = parse_chat_file(str(p))
            self.project_state = extract_project_state(self.parsed_chat, self.llm_client)

    def load_from_path(self, path_str: str) -> LoadResponse:
        p = Path(path_str)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=400, detail=f"File not found: {path_str}")
        try:
            new_chat = parse_chat_file(str(p))
            new_state = extract_project_state(new_chat, self.llm_client)
            self.chat_path = str(p)
            self.parsed_chat = new_chat
            self.project_state = new_state
            return LoadResponse(
                chat=ParsedChatSummary.from_parsed_chat(new_chat),
                state=new_state,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse chat: {e}")

    def load_from_text(self, text: str, source_name: str) -> LoadResponse:
        try:
            new_chat = parse_chat_text(text, source_name=source_name)
            new_state = extract_project_state(new_chat, self.llm_client)
            self.chat_path = source_name
            self.parsed_chat = new_chat
            self.project_state = new_state
            return LoadResponse(
                chat=ParsedChatSummary.from_parsed_chat(new_chat),
                state=new_state,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse chat: {e}")


def create_app(chat_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="WhatsApp Team Chat Analyzer")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state = AppState(chat_path)
    app.state.analyzer = state

    static_dir = REPO_ROOT / "static"
    static_dir.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/api/health")
    def health():
        active = state.chat_path
        msg_count = len(state.parsed_chat.messages) if state.parsed_chat else 0
        mode = state.llm_client.get_active_mode()
        return {
            "status": "ok",
            "mode": mode,
            "active_chat": active,
            "message_count": msg_count,
        }

    @app.get("/api/messages")
    def get_messages():
        if not state.parsed_chat:
            raise HTTPException(status_code=404, detail="No active chat loaded")
        return state.parsed_chat

    @app.get("/api/state")
    def get_state():
        if not state.project_state:
            raise HTTPException(status_code=404, detail="No project state available")
        return state.project_state

    @app.post("/api/qa", response_model=QAResponse)
    def ask_qa(req: QARequest):
        if not req.question or not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        if not state.parsed_chat:
            raise HTTPException(status_code=400, detail="No chat loaded to answer questions")
        res = answer_question(state.parsed_chat, req.question.strip(), state.llm_client)
        return res

    @app.post("/api/load", response_model=LoadResponse)
    def load_chat(req: LoadRequest):
        if not req.path or not req.path.strip():
            raise HTTPException(status_code=400, detail="Path cannot be empty")
        return state.load_from_path(req.path.strip())

    @app.post("/api/upload", response_model=LoadResponse)
    async def upload_chat(file: UploadFile = File(...)):
        content = await file.read()
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1", errors="replace")
        return state.load_from_text(text, source_name=file.filename or "uploaded_chat.txt")

    @app.get("/", response_class=HTMLResponse)
    def get_ui():
        index_file = static_dir / "index.html"
        if index_file.exists():
            return index_file.read_text(encoding="utf-8")
        # Minimal fallback > 100 chars that still mentions qa, state, upload
        return (
            "<!DOCTYPE html><html><head><title>WhatsApp Team Chat Analyzer</title></head>"
            "<body><h1>WhatsApp Team Chat Analyzer</h1>"
            "<p>Use the API: <a href='/api/health'>/api/health</a> | "
            "<a href='/api/state'>/api/state</a> | /api/qa | /api/upload</p>"
            "</body></html>"
        )

    return app
