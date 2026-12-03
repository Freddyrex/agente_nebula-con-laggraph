"""Esquemas Pydantic (R9)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["faq", "ticket", "escalate", "clarify"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class JudgeVerdict(BaseModel):
    passed: bool
    reason: str
