"""Local Ollama JD parsing: pure client, forms, and view contract."""

import email.message
import io
import json
import urllib.error
from typing import Any

import pytest
from django.test import Client

from jobs.forms import JDParseForm, NewOpportunityForm
from jobs.llm import JDParseError, ParsedJob, parse_job_description
from jobs.models import Note, Opportunity

HTMX = {"HX-Request": "true"}


class _FakeResponse:
    """Minimal context-manager stand-in for `urllib.request.urlopen`."""

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _ollama_payload(content: str) -> str:
    return json.dumps({"message": {"role": "assistant", "content": content}})


# --- ParsedJob -------------------------------------------------------------


@pytest.mark.parametrize(
    ("parsed", "expected"),
    [
        (
            ParsedJob(salary="30k-45k/mo", summary="- Python\n- Django"),
            "Salary: 30k-45k/mo\n\n- Python\n- Django",
        ),
        (ParsedJob(salary="£90k"), "Salary: £90k"),
        (ParsedJob(summary="Remote role"), "Remote role"),
        (ParsedJob(), ""),
    ],
)
def test_parsed_job_as_note_text(parsed: ParsedJob, expected: str) -> None:
    """Salary and summary combine cleanly without stray blank headings."""
    assert parsed.as_note_text() == expected


# --- parse_job_description -------------------------------------------------


def test_parse_job_description_extracts_and_normalizes_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured JSON from Ollama is trimmed, coerced, and capped to field limits."""
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, *, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        content = json.dumps(
            {
                "company": "  Northwind   Analytics  ",
                "title": "X" * 220,
                "location": "London (Hybrid)",
                "salary": 120000,
                "sector": None,
                "summary": ["- Build APIs", "- Mentor team"],
            }
        )
        return _FakeResponse(_ollama_payload(content))

    monkeypatch.setattr("jobs.llm.urllib.request.urlopen", fake_urlopen)

    result = parse_job_description(
        "  Hiring Staff Engineer  ",
        base_url="http://127.0.0.1:11434/",
        model="minicpm5-2b:latest",
        timeout=15.0,
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 15.0
    assert captured["body"]["model"] == "minicpm5-2b:latest"
    assert captured["body"]["stream"] is False
    assert result.company == "Northwind Analytics"
    assert len(result.title) == 200
    assert result.location == "London (Hybrid)"
    assert result.salary == "120000"
    assert result.sector == ""
    assert result.summary == "- Build APIs\n- Mentor team"


def test_parse_job_description_accepts_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Small models occasionally wrap JSON in markdown fences."""
    fenced = '```json\n{"company":"Acme","title":"Backend","location":"","salary":"","sector":"AI","summary":"Short"}\n```'

    def fake_urlopen(_request: Any, *, timeout: float) -> _FakeResponse:
        assert timeout > 0
        return _FakeResponse(_ollama_payload(fenced))

    monkeypatch.setattr("jobs.llm.urllib.request.urlopen", fake_urlopen)

    result = parse_job_description(
        "Acme Backend",
        base_url="http://127.0.0.1:11434",
        model="minicpm5-2b:latest",
    )

    assert result == ParsedJob(company="Acme", title="Backend", sector="AI", summary="Short")


def test_parse_job_description_rejects_blank_input() -> None:
    """Empty text fails immediately without hitting the network."""
    with pytest.raises(JDParseError, match="Paste a job description"):
        parse_job_description("   \n\t", base_url="http://127.0.0.1:11434", model="m")


def test_parse_job_description_reports_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP failures surface the status code and model name."""

    def fake_urlopen(_request: Any, *, timeout: float) -> _FakeResponse:
        assert timeout > 0
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/chat",
            code=404,
            msg="Not Found",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr("jobs.llm.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(JDParseError, match="HTTP 404"):
        parse_job_description("JD", base_url="http://127.0.0.1:11434", model="missing:latest")


def test_parse_job_description_reports_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreachable Ollama reports a friendly error."""

    def fake_urlopen(_request: Any, *, timeout: float) -> _FakeResponse:
        assert timeout > 0
        reason = "connection refused"
        raise urllib.error.URLError(reason)

    monkeypatch.setattr("jobs.llm.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(JDParseError, match="Could not reach Ollama"):
        parse_job_description("JD", base_url="http://127.0.0.1:11434", model="minicpm5-2b:latest")


@pytest.mark.parametrize(
    ("raw_body", "expected_message"),
    [
        ("not json", "unreadable response"),
        ("[]", "unexpected response"),
        (json.dumps({"message": {}}), "empty response"),
        (_ollama_payload("not json"), "invalid JSON"),
        (_ollama_payload('["a", "b"]'), "must be a JSON object"),
    ],
)
def test_parse_job_description_rejects_bad_payloads(
    monkeypatch: pytest.MonkeyPatch, raw_body: str, expected_message: str
) -> None:
    """Malformed Ollama envelopes and model responses fail cleanly."""

    def fake_urlopen(_request: Any, *, timeout: float) -> _FakeResponse:
        assert timeout > 0
        return _FakeResponse(raw_body)

    monkeypatch.setattr("jobs.llm.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(JDParseError, match=expected_message):
        parse_job_description("JD", base_url="http://127.0.0.1:11434", model="minicpm5-2b:latest")


# --- Forms -----------------------------------------------------------------


def test_jd_parse_form_rejects_whitespace() -> None:
    """Whitespace-only text is rejected before calling Ollama."""
    form = JDParseForm(data={"job_description": "   \n  "})

    assert not form.is_valid()
    assert "job_description" in form.errors


@pytest.mark.usefixtures("db")
def test_new_opportunity_form_creates_optional_initial_note() -> None:
    """A non-empty initial note is saved as the opportunity's first note."""
    form = NewOpportunityForm(
        data={
            "company": "Northwind",
            "title": "Engineer",
            "date": "2026-01-05",
            "initial_note": "Salary: 40k",
        }
    )
    assert form.is_valid(), form.errors

    opportunity = form.save()

    assert list(opportunity.notes.values_list("body", flat=True)) == ["Salary: 40k"]


@pytest.mark.usefixtures("db")
def test_new_opportunity_form_skips_blank_initial_note() -> None:
    """Blank initial note creates no empty `Note` row."""
    form = NewOpportunityForm(
        data={
            "company": "Northwind",
            "title": "Engineer",
            "date": "2026-01-05",
            "initial_note": "   ",
        }
    )
    assert form.is_valid(), form.errors

    form.save()

    assert Note.objects.count() == 0


# --- View ------------------------------------------------------------------


@pytest.mark.usefixtures("db")
def test_parse_jd_view_prefills_create_row_without_saving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful parsing fills inputs and saves nothing until the user submits."""
    client = Client()
    monkeypatch.setattr(
        "jobs.views.parse_job_description",
        lambda *_args, **_kwargs: ParsedJob(
            company="OpenBMB",
            title="AI Engineer",
            location="Beijing",
            salary="35k-50k",
            sector="AI",
            summary="Build local models.",
        ),
    )

    response = client.post(
        "/opportunities/parse-jd",
        {"job_description": "OpenBMB AI Engineer Beijing 35k-50k"},
        headers=HTMX,
    )
    html = response.content.decode()

    assert response.status_code == 200
    assert 'value="OpenBMB"' in html
    assert 'value="AI Engineer"' in html
    assert 'value="Beijing"' in html
    assert 'value="AI"' in html
    assert "Salary: 35k-50k" in html
    assert "Build local models." in html
    assert "Filled from" in html
    assert Opportunity.objects.count() == 0


@pytest.mark.usefixtures("db")
def test_parse_jd_view_without_htmx_returns_full_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Progressive enhancement: non-HTMX POST returns a standalone HTML page."""
    client = Client()
    monkeypatch.setattr(
        "jobs.views.parse_job_description",
        lambda *_args, **_kwargs: ParsedJob(company="Acme", title="SWE"),
    )

    response = client.post("/opportunities/parse-jd", {"job_description": "Acme SWE"})
    html = response.content.decode()

    assert response.status_code == 200
    assert "<!doctype html>" in html.lower()
    assert 'value="Acme"' in html


@pytest.mark.usefixtures("db")
def test_parse_jd_view_handles_blank_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank text and model errors render alerts while keeping pasted JD text."""
    client = Client()

    blank = client.post("/opportunities/parse-jd", {"job_description": "   "}, headers=HTMX)
    assert blank.status_code == 200
    assert "Paste a job description first." in blank.content.decode()

    def boom(*_args: object, **_kwargs: object) -> ParsedJob:
        message = "Ollama is offline."
        raise JDParseError(message)

    monkeypatch.setattr("jobs.views.parse_job_description", boom)

    failed = client.post(
        "/opportunities/parse-jd",
        {"job_description": "Keep this JD"},
        headers=HTMX,
    )
    html = failed.content.decode()

    assert failed.status_code == 200
    assert "Ollama is offline." in html
    assert "Keep this JD" in html
    assert Opportunity.objects.count() == 0


@pytest.mark.usefixtures("db")
def test_creating_opportunity_with_parsed_note_persists_both() -> None:
    """Submitting the pre-filled row saves the opportunity, first step, and note."""
    client = Client()

    response = client.post(
        "/opportunities/",
        {
            "company": "OpenBMB",
            "title": "AI Engineer",
            "date": "2026-01-05",
            "company_head_office": "Beijing",
            "company_sector": "AI",
            "job_description": "Raw JD text",
            "initial_note": "Salary: 35k-50k\n\nBuild local models.",
        },
        headers=HTMX,
    )

    assert response.status_code == 200
    opportunity = Opportunity.objects.get()
    assert opportunity.company.name == "OpenBMB"
    assert opportunity.company.head_office == "Beijing"
    assert opportunity.steps.count() == 1
    assert list(opportunity.notes.values_list("body", flat=True)) == [
        "Salary: 35k-50k\n\nBuild local models."
    ]
