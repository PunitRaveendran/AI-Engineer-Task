"""Core Pydantic v2 data contracts for the WhatsApp Team Chat Analyzer."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ChatMessage(BaseModel):
    """Single parsed message (or system notice) from a WhatsApp chat export."""

    id: int = Field(ge=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    timestamp_raw: str
    timestamp_iso: Optional[str] = None
    sender: Optional[str] = None
    text: str
    raw_text: str
    msg_type: Literal["user", "system", "media_omitted", "deleted"]
    is_edited: bool = False

    @model_validator(mode="after")
    def _check_line_span(self) -> "ChatMessage":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class ParsedChat(BaseModel):
    """Full parsed representation of a WhatsApp chat export."""

    source_name: str
    messages: list[ChatMessage]
    participants: list[str]
    total_lines: int = Field(ge=0)
    parse_warnings: list[str] = Field(default_factory=list)


class ParsedChatSummary(BaseModel):
    """Lightweight summary of a parsed chat returned by /api/load and /api/upload."""

    source_name: str
    message_count: int = Field(ge=0)
    participants: list[str]
    total_lines: int = Field(ge=0)
    parse_warnings: list[str] = Field(default_factory=list)

    @classmethod
    def from_parsed_chat(cls, chat: ParsedChat) -> "ParsedChatSummary":
        """Build a summary from a full ParsedChat with copied list fields."""
        return cls(
            source_name=chat.source_name,
            message_count=len(chat.messages),
            participants=list(chat.participants),
            total_lines=chat.total_lines,
            parse_warnings=list(chat.parse_warnings),
        )


class EvidenceRef(BaseModel):
    """Verified message-level citation pointing back to the raw chat transcript."""

    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    timestamp: str
    sender: str
    quote: str

    @model_validator(mode="after")
    def _check_line_span(self) -> "EvidenceRef":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class QAResponse(BaseModel):
    """Grounded question-answering output with verified citations or abstention."""

    question: str
    answer: str
    abstained: bool
    evidence: list[EvidenceRef]
    confidence: Literal["high", "medium", "low"]
    mode: Literal["llm", "offline"]


class DecisionItem(BaseModel):
    """Tracked project decision and its supersession history."""

    topic: str
    current_decision: str
    status: Literal["decided", "tentative", "open"]
    history: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)


class TaskItem(BaseModel):
    """Tracked project task, owner, and status."""

    task: str
    owner: Optional[str] = None
    status: Literal["done", "in_progress", "pending", "unassigned"]
    notes: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list)


class OpenItem(BaseModel):
    """Open question, unassigned item, or upcoming unscheduled/pending event."""

    item: str
    category: Literal["unassigned", "undecided", "upcoming_event"]
    due_date: Optional[str] = None
    evidence: list[EvidenceRef] = Field(default_factory=list)


class DeadlineItem(BaseModel):
    """Tracked deadline or scheduled milestone with prior shifted dates."""

    label: str
    current_date: str
    previous_dates: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)


class ProjectState(BaseModel):
    """Complete State of the Project dashboard payload."""

    source_name: str
    mode: Literal["llm", "offline"]
    decisions: list[DecisionItem] = Field(default_factory=list)
    tasks: list[TaskItem] = Field(default_factory=list)
    open_items: list[OpenItem] = Field(default_factory=list)
    deadlines: list[DeadlineItem] = Field(default_factory=list)


class LoadPathRequest(BaseModel):
    """Request body for POST /api/load."""

    path: str


class QARequest(BaseModel):
    """Request body for POST /api/qa (blank check handled in app to return HTTP 400)."""

    question: str
