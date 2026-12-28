"""Local Ollama client for extracting structured fields from a pasted JD.

Keeps HTTP and JSON handling out of views and forms (AGENTS.md, "Boundaries"):
this module knows nothing about Django models, requests or templates.
"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

# Maximum lengths mirror the model columns so parsed values fit the form.
_FIELD_LIMITS = {
    "company": 200,
    "title": 200,
    "location": 200,
    "salary": 200,
    "sector": 100,
}

# Flat schema for Ollama structured output — easier for small local models.
JD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "title": {"type": "string"},
        "location": {"type": "string"},
        "salary": {"type": "string"},
        "sector": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["company", "title", "location", "salary", "sector", "summary"],
}

SYSTEM_PROMPT = (
    "You extract job application fields from a raw job description (JD). "
    "Respond strictly in JSON matching the requested schema. "
    "Copy facts only from the JD; use an empty string for any missing field. "
    "Keep `summary` concise (2-4 short bullet lines or sentences covering key "
    "responsibilities and requirements) in the same language as the JD. "
    "Put the city/country/remote status in `location`, compensation in `salary`, "
    "and a short industry label (e.g. Fintech, SaaS, AI) in `sector`."
)

_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class JDParseError(RuntimeError):
    """Raised when a job description cannot be parsed by the local model."""


@dataclass(frozen=True, slots=True)
class ParsedJob:
    """Structured fields extracted from a raw job description."""

    company: str = ""
    title: str = ""
    location: str = ""
    salary: str = ""
    sector: str = ""
    summary: str = ""

    def as_note_text(self) -> str:
        """Format salary and summary into an optional initial note."""
        parts: list[str] = []
        if self.salary:
            parts.append(f"Salary: {self.salary}")
        if self.summary:
            parts.append(self.summary)
        return "\n\n".join(parts)


def _clean_text(value: object, *, limit: int | None = None) -> str:
    """Coerce a model output field into trimmed plain text."""
    if value is None:
        return ""
    if isinstance(value, list):
        text = "\n".join(str(item).strip() for item in value if str(item).strip())
    elif isinstance(value, str):
        text = value.strip()
    else:
        text = str(value).strip()
    if limit is not None:
        text = " ".join(text.split())
        if len(text) > limit:
            text = text[:limit].rstrip()
    return text


def _decode_content(raw_content: str) -> dict[str, Any]:
    """Parse JSON text returned by Ollama, tolerating optional code fences."""
    cleaned = _CODE_FENCE.sub("", raw_content.strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        msg = "Local model returned invalid JSON."
        raise JDParseError(msg) from exc
    if not isinstance(parsed, dict):
        msg = "Local model response must be a JSON object."
        raise JDParseError(msg)
    return parsed


def _build_parsed_job(data: dict[str, Any]) -> ParsedJob:
    """Normalize a decoded JSON object into a `ParsedJob`."""
    return ParsedJob(
        company=_clean_text(data.get("company"), limit=_FIELD_LIMITS["company"]),
        title=_clean_text(data.get("title"), limit=_FIELD_LIMITS["title"]),
        location=_clean_text(data.get("location"), limit=_FIELD_LIMITS["location"]),
        salary=_clean_text(data.get("salary"), limit=_FIELD_LIMITS["salary"]),
        sector=_clean_text(data.get("sector"), limit=_FIELD_LIMITS["sector"]),
        summary=_clean_text(data.get("summary")),
    )


def parse_job_description(
    text: str,
    *,
    base_url: str,
    model: str,
    timeout: float = 60.0,
) -> ParsedJob:
    """Extract job fields from ``text`` using a local Ollama ``/api/chat`` endpoint."""
    cleaned_input = text.strip()
    if not cleaned_input:
        msg = "Paste a job description first."
        raise JDParseError(msg)

    endpoint = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "format": JD_SCHEMA,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cleaned_input},
        ],
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        msg = f"Ollama returned HTTP {exc.code} for model {model}."
        raise JDParseError(msg) from exc
    except (TimeoutError, urllib.error.URLError) as exc:
        msg = f"Could not reach Ollama at {base_url}: {exc}."
        raise JDParseError(msg) from exc

    try:
        envelope = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        msg = "Ollama returned an unreadable response."
        raise JDParseError(msg) from exc

    if not isinstance(envelope, dict):
        msg = "Ollama returned an unexpected response."
        raise JDParseError(msg)

    message = envelope.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        msg = "Ollama returned an empty response."
        raise JDParseError(msg)

    return _build_parsed_job(_decode_content(content))
