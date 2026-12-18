"""Request schemas for email-bearing endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import settings


class EmailInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="", max_length=settings.max_subject_chars)
    body: str = Field(default="", max_length=settings.max_body_chars)

    @field_validator("subject", "body")
    @classmethod
    def _no_null_bytes(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Null bytes are not allowed in email text.")
        return value

    @model_validator(mode="after")
    def _not_both_empty(self):
        if not self.subject.strip() and not self.body.strip():
            raise ValueError("Provide a subject, a body, or both.")
        return self


class AnalyzeRequest(EmailInput):
    include_explanation: bool = True
    record_history: bool = True


class UrlAnalyzeRequest(EmailInput):
    pass
