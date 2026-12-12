import re
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.refund_calculator import timestamp

IST = timezone(timedelta(hours=5, minutes=30))
Category = Literal["late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"]
Priority = Literal["P1", "P2", "P3"]
Status = Literal["answered", "abstained", "needs_clarification"]
AgentName = Literal["triage_agent", "account_agent", "policy_agent"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaseInput(StrictModel):
    text: str = Field(min_length=1, max_length=12000)
    as_of: str = Field(default_factory=lambda: datetime.now(IST).isoformat())

    @field_validator("as_of")
    @classmethod
    def valid_time(cls, value: str) -> str:
        return timestamp(value).isoformat()


class Case(StrictModel):
    case_id: str
    input: CaseInput

    @field_validator("case_id")
    @classmethod
    def no_path(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
            raise ValueError("Invalid trace filename identifier.")
        if re.match(r"^(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])$", value, re.I):
            raise ValueError("Reserved trace filename identifier.")
        return value


class Delegation(StrictModel):
    sender: Literal["orchestrator"] = Field(alias="from")
    recipient: AgentName = Field(alias="to")
    goal: str = Field(min_length=1, max_length=350)
    inputs: dict


class PlanItem(StrictModel):
    agent: AgentName
    goal: str = Field(min_length=1, max_length=220)


class Plan(StrictModel):
    steps: list[PlanItem] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def unique_roles(self):
        agents = [step.agent for step in self.steps]
        if len(set(agents)) != len(agents):
            raise ValueError("Plan roles must be unique.")
        return self


class ToolCall(StrictModel):
    name: str
    arguments: dict


class Action(StrictModel):
    calls: list[ToolCall] = Field(default_factory=list, max_length=4)
    finding: str = Field(default="", max_length=650)
    category: Category | None = None
    needs_clarification: bool = False


class Synthesis(StrictModel):
    status: Status
    category: Category
    citations: list[str] = Field(default_factory=list, max_length=15)
    reply: str = Field(min_length=1, max_length=750)


class Answer(StrictModel):
    category: Category
    priority: Priority = "P3"
    refund_eligible: bool = False
    refund_amount_inr: float | None = None
    kb_article_ids: list[str] = Field(default_factory=list)
    reply_draft: str

    @field_validator("reply_draft")
    @classmethod
    def word_limit(cls, value: str) -> str:
        if not 1 <= len(value.split()) <= 100:
            raise ValueError("Reply must contain 1 to 100 words.")
        return value


class Result(StrictModel):
    case_id: str
    status: Status
    final_answer: Answer
    citations: list[str] = Field(default_factory=list)
