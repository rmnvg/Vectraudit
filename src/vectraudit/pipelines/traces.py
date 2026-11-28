"""Import OpenInference traces as a run, with a report of what the traces can and cannot show.

Applications instrumented with OpenInference (Phoenix, Arize, OpenLLMetry-compatible
exporters) record retriever and reranker spans with ranked document IDs. This module reads
an exported trace file, matches traces to benchmark questions and turns each into the
``PipelineResult`` the runner already scores, so an imported run is judged by the same
metrics, policy and release check as a live one. These exports are accepted:

- **OTLP JSON** as written by the OpenTelemetry file exporter: one ``{"resourceSpans": …}``
  object, or one per line;
- **span records**, one JSON object per line or a JSON array, with ``context.trace_id``,
  ``context.span_id``, ``parent_id``, ``name``, ``start_time``, ``end_time`` and
  ``attributes`` (flat dotted keys or nested objects), as Phoenix exports them;
- **LangSmith runs** and **Langfuse observations**, converted to the same spans by
  :mod:`vectraudit.pipelines.trace_formats`.

What an import does not do, by design:

- It never invents stages. Retriever spans become stages of kind ``custom`` unless the
  caller names their kind; rerankers are ``rerank`` because OpenInference says so. An edge
  between stages is recorded only when a reranker's recorded input documents are exactly
  the outputs of earlier stages; span nesting alone is not evidence of document flow.
- A span with no recorded documents is a gap, not an empty result. A question whose final
  ranking cannot be determined fails with a stated cause, so the run cannot pass.
- It cannot rerun anything: replay needs a registered pipeline. Latency comes from the
  application's span timestamps, not from a controlled measurement, and is never compared
  with measured latency.
- Document text, prompts and model context stay in the trace file. The run keeps IDs,
  scores and timings; the report keeps counts and attribute names.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from vectraudit.evaluation.dataset import Dataset
from vectraudit.evaluation.runner import summarize
from vectraudit.pipelines.errors import PipelineCallError
from vectraudit.pipelines.models import (
    ContextItem,
    EvidenceCoverage,
    Hit,
    ModelContext,
    PipelineRequest,
    PipelineResult,
    StageTrace,
)
from vectraudit.pipelines.runner import NO_RETRY, PipelineOptions, execute_pipeline

FORMAT = "openinference"
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_SPANS = 2_000_000
STAGE_KINDS = ("keyword", "vector", "filter", "fusion", "rerank", "truncate", "custom")
_QUERY_KEYS = ("query", "question", "input", "text")
Duplicates = Literal["error", "latest"]


class TraceImportError(ValueError):
    """The trace file or the import settings cannot be used; the message says why."""


@dataclass(frozen=True)
class Span:
    """One span with flattened attributes (``retrieval.documents.0.document.id`` …)."""

    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_ns: int
    end_ns: int
    attributes: Mapping[str, Any]

    @property
    def kind(self) -> str | None:
        value = self.attributes.get("openinference.span.kind")
        return value.upper() if isinstance(value, str) else None


@dataclass(frozen=True)
class Settings:
    """How to read the traces. Every field is a mapping the traces cannot supply alone."""

    query_attribute: str | None = None
    """Attribute holding the benchmark question ID (``metadata.query_id``); else match text."""
    id_field: str | None = None
    """Document metadata field to use as the ID instead of ``document.id`` (``doc_id``)."""
    final_span: str | None = None
    """Span name whose documents are the delivered ranking, when the traces have several."""
    stage_kinds: Mapping[str, str] = field(default_factory=dict)
    """Stage kind per retriever span name (``{"bm25": "keyword"}``); default ``custom``."""
    duplicates: Duplicates = "error"
    """Several traces for one question: fail that question, or use the latest trace."""
    sessions: bool = False
    """Each trace is an agent session: matched by its task input (never by a search query,
    which an agent rewrites), and scored on everything its searches retrieved."""

    def __post_init__(self) -> None:
        for name, kind in self.stage_kinds.items():
            if kind not in STAGE_KINDS:
                raise TraceImportError(
                    f"Unknown stage kind {kind!r} for {name!r}; "
                    f"use one of {', '.join(STAGE_KINDS)}."
                )
        if self.duplicates not in ("error", "latest"):
            raise TraceImportError("duplicates must be 'error' or 'latest'")
        if self.sessions and self.final_span is not None:
            raise TraceImportError(
                "--final-span and --sessions do not combine: a session is scored on every "
                "search's output"
            )


# --- reading -----------------------------------------------------------------------------


def read_spans(path: str | Path, stage_names: Collection[str] = ()) -> tuple[list[Span], str]:
    """Every span in the file and which export shape it was.

    Shapes: ``otlp-json``, ``spans`` (Phoenix), ``langsmith`` (runs) and ``langfuse``
    (observations; see :mod:`vectraudit.pipelines.trace_formats`). ``stage_names`` are span
    names the caller declared as retrieval stages (``--stage-kind``); in LangSmith and
    Langfuse exports they count as retrievers.
    """
    from vectraudit.pipelines.trace_formats import convert, shape_of, unwrap

    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise TraceImportError(f"Cannot read {path}: {exc.strerror or exc}") from exc
    if size > MAX_FILE_BYTES:
        raise TraceImportError(f"{path} is larger than {MAX_FILE_BYTES // 2**20} MiB; split it.")
    text = path.read_text(encoding="utf-8-sig")
    objects = list(_json_objects(text, path))
    spans: list[Span] = []
    shapes = set()
    for item in objects:
        for obj in unwrap(item) or [item]:
            shape = shape_of(obj)
            if isinstance(obj, dict) and "resourceSpans" in obj:
                shapes.add("otlp-json")
                spans.extend(_otlp_spans(obj))
            elif shape is not None:
                shapes.add(shape)
                spans.append(convert(obj, shape, stage_names))
            elif isinstance(obj, dict):
                shapes.add("spans")
                spans.append(_record_span(obj))
            else:
                raise TraceImportError(f"{path}: expected JSON objects, found {type(obj).__name__}")
            if len(spans) > MAX_SPANS:
                raise TraceImportError(f"{path} has more than {MAX_SPANS} spans; split it.")
    if not spans:
        raise TraceImportError(f"{path} contains no spans.")
    if len(shapes) > 1:
        raise TraceImportError(
            f"{path} mixes export formats ({', '.join(sorted(shapes))}); export one format."
        )
    return spans, shapes.pop()


def _json_objects(text: str, path: Path) -> Iterator[Any]:
    stripped = text.strip()
    try:
        whole = json.loads(stripped)
    except ValueError:
        whole = None
    else:
        yield from whole if isinstance(whole, list) else [whole]
        return
    for number, line in enumerate(stripped.splitlines(), 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceImportError(f"{path}:{number}: not JSON ({exc.msg})") from exc


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return None
    if "stringValue" in value:
        return value["stringValue"]
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "arrayValue" in value:
        return [_otlp_value(v) for v in (value["arrayValue"] or {}).get("values") or []]
    if "kvlistValue" in value:
        return {
            kv["key"]: _otlp_value(kv.get("value"))
            for kv in (value["kvlistValue"] or {}).get("values") or []
        }
    return None


def _otlp_attributes(raw: Any) -> dict[str, Any]:
    return {
        a["key"]: _otlp_value(a.get("value"))
        for a in raw or []
        if isinstance(a, dict) and isinstance(a.get("key"), str)
    }


def _otlp_spans(obj: Mapping[str, Any]) -> Iterator[Span]:
    from vectraudit.pipelines.openllmetry import is_openllmetry, translate

    for resource in obj.get("resourceSpans") or []:
        for scope in (resource or {}).get("scopeSpans") or []:
            for raw in (scope or {}).get("spans") or []:
                attributes = _otlp_attributes(raw.get("attributes"))
                events = [
                    {"name": e.get("name"), "attributes": _otlp_attributes(e.get("attributes"))}
                    for e in raw.get("events") or []
                    if isinstance(e, dict)
                ]
                if is_openllmetry(attributes, events):  # OpenLLMetry (Traceloop) conventions
                    attributes = translate(attributes, events)
                yield _span(
                    raw.get("traceId"),
                    raw.get("spanId"),
                    raw.get("parentSpanId") or None,
                    raw.get("name"),
                    _nanos(raw.get("startTimeUnixNano")),
                    _nanos(raw.get("endTimeUnixNano")),
                    attributes,
                )


def _record_span(obj: Mapping[str, Any]) -> Span:
    found = obj.get("context")
    context: Mapping[str, Any] = found if isinstance(found, dict) else {}
    attributes: dict[str, Any] = {}
    if isinstance(obj.get("attributes"), dict):
        attributes.update(obj["attributes"])
    for key, value in obj.items():  # dataframe exports flatten columns as ``attributes.x``
        if isinstance(key, str) and key.startswith("attributes."):
            attributes[key.removeprefix("attributes.")] = value
    if "span_kind" in obj and "openinference.span.kind" not in attributes:
        attributes["openinference.span.kind"] = obj["span_kind"]
    return _span(
        context.get("trace_id") or obj.get("trace_id") or obj.get("context.trace_id"),
        context.get("span_id") or obj.get("span_id") or obj.get("context.span_id"),
        obj.get("parent_id") or obj.get("parent_span_id") or None,
        obj.get("name"),
        _epoch(obj.get("start_time")),
        _epoch(obj.get("end_time")),
        attributes,
    )


def _span(
    trace_id: Any,
    span_id: Any,
    parent_id: Any,
    name: Any,
    start: int | None,
    end: int | None,
    attributes: Mapping[str, Any],
) -> Span:
    if not isinstance(trace_id, str) or not trace_id or not isinstance(span_id, str):
        raise TraceImportError("A span has no trace or span ID; export complete span records.")
    if start is None or end is None or end < start:
        raise TraceImportError(f"Span {span_id} has missing or inverted timestamps.")
    flat: dict[str, Any] = {}
    _flatten(attributes, "", flat)
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_id=parent_id if isinstance(parent_id, str) else None,
        name=name if isinstance(name, str) and name else "span",
        start_ns=start,
        end_ns=end,
        attributes=flat,
    )


def _flatten(value: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(item, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        for index, item in enumerate(value):
            _flatten(item, f"{prefix}.{index}", out)
    else:
        out[prefix] = value


def _epoch(value: Any) -> int | None:
    """Unix nanoseconds from a span record, whose integer timestamps carry no unit.

    Dataframe exports write epoch milliseconds; others write seconds, microseconds or
    nanoseconds. Present-day epochs differ by three orders of magnitude per unit, so the
    size of the number decides it.
    """
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        value = int(value) if value >= 1e14 else value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for limit, scale in ((1e11, 10**9), (1e14, 10**6), (1e17, 10**3)):
            if value < limit:
                return int(value * scale)
        return int(value)
    return _nanos(value)


def _nanos(value: Any) -> int | None:
    """Unix nanoseconds from an OTLP integer string or an ISO 8601 timestamp."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if not isinstance(value, str) or not value:
        return None
    if value.isdigit():
        return int(value)
    text = value.strip().replace("Z", "+00:00").replace(" ", "T", 1)
    fraction = 0
    if "." in text:  # Python 3.10 parses at most microseconds; keep the nanoseconds here
        head, rest = text.split(".", 1)
        digits = "".join(itertools.takewhile(str.isdigit, rest))
        zone = rest[len(digits) :]
        fraction = int((digits + "000000000")[:9])
        text = head + zone
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp()) * 1_000_000_000 + fraction


# --- one trace ---------------------------------------------------------------------------


@dataclass
class _Stage:
    span: Span
    name: str
    kind: str
    documents: list[str | None] | None
    """``None`` when the span recorded no documents at all (a gap, not an empty result)."""
    scores: list[float | None]
    contents: list[list[str]] = field(default_factory=list)
    """Recorded text of each document's chunks, kept in memory only to locate it in the
    prompt; never written to the run or report."""
    inputs: list[str | None] | None = None
    input_scores: list[float | None] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    derived: bool = False
    """A reranker's recorded input, shown as its own stage; it has no timing of its own."""
    linked: bool = False
    """For rerankers: whether the recorded input was traced to earlier stage outputs."""


@dataclass
class TraceView:
    """What one trace recorded, before it is matched to a question."""

    trace_id: str
    start_ns: int
    query_id: str | None
    query_texts: list[str]
    stages: list[_Stage]
    llm_context: bool
    llm_spans: int
    metadata_keys: set[str]
    session: bool
    user: bool
    duplicates_dropped: int = 0
    prompt: str = ""
    """Normalized text of every recorded LLM input message; memory only, never written."""
    prompts: frozenset[tuple[str, str]] = frozenset()
    """``(name, version)`` of each managed prompt the trace recorded; never the template."""
    task_texts: list[str] = field(default_factory=list)
    """The task the trace was given (an agent's first user message), from its root span or
    workflow input; empty when no recognised task input was recorded."""


def _documents(
    attributes: Mapping[str, Any], prefix: str, id_field: str | None
) -> tuple[list[str | None], list[float | None], list[list[str]]] | None:
    indices = sorted(
        {
            int(rest.split(".", 1)[0])
            for key in attributes
            if key.startswith(prefix + ".")
            and (rest := key[len(prefix) + 1 :]).split(".", 1)[0].isdigit()
        }
    )
    if not indices:
        return None
    ids: list[str | None] = []
    scores: list[float | None] = []
    contents: list[list[str]] = []
    for i in indices:
        base = f"{prefix}.{i}.document"
        if id_field is None:
            raw = attributes.get(f"{base}.id")
        else:
            raw = attributes.get(f"{base}.metadata.{id_field}")
            if raw is None and isinstance(attributes.get(f"{base}.metadata"), str):
                raw = _json_field(attributes[f"{base}.metadata"], id_field)
        ids.append(str(raw) if isinstance(raw, (str, int)) and str(raw) else None)
        score = attributes.get(f"{base}.score")
        ok = isinstance(score, (int, float)) and not isinstance(score, bool)
        scores.append(float(score) if ok and math.isfinite(score) else None)  # type: ignore[arg-type]
        content = attributes.get(f"{base}.content")
        contents.append([content] if isinstance(content, str) and content.strip() else [])
    return ids, scores, contents


def _json_field(text: str, dotted: str) -> Any:
    try:
        value: Any = json.loads(text)
    except ValueError:
        return None
    for part in dotted.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _metadata(span: Span) -> dict[str, Any]:
    raw = span.attributes.get("metadata")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        flat: dict[str, Any] = {}
        _flatten(parsed, "", flat)
        return flat
    prefix = "metadata."
    return {k[len(prefix) :]: v for k, v in span.attributes.items() if k.startswith(prefix)}


def _query_text(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    if isinstance(parsed, str):
        return parsed
    if isinstance(parsed, dict):
        for key in _QUERY_KEYS:
            if isinstance(parsed.get(key), str):
                return str(parsed[key])
    return None


PROMPT_FIELD_LIMIT = 200


def _prompt_part(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return text[:PROMPT_FIELD_LIMIT] if text else None


def span_prompts(span: Span) -> set[tuple[str, str]]:
    """``(name, version)`` of each managed prompt a span recorded.

    Read from the conventions each source documents, never from the template text:

    - OpenInference: ``prompt.id`` and ``llm.prompt_template.version`` (Langfuse
      observations are converted to these from ``promptName`` and ``promptVersion``).
    - LangSmith (LangChain hub prompts): ``lc_hub_owner``, ``lc_hub_repo`` and
      ``lc_hub_commit_hash`` in the run's metadata.
    - Opik: the ``opik_prompts`` list in span or trace metadata, each with a ``name`` and a
      ``version`` holding a ``commit`` or ``version_number``.

    A version without a prompt name is kept under ``prompt_template``.
    """
    attributes = span.attributes
    found: set[tuple[str, str]] = set()
    version = _prompt_part(attributes.get("llm.prompt_template.version"))
    if version:
        found.add((_prompt_part(attributes.get("prompt.id")) or "prompt_template", version))
    raw = attributes.get("metadata")
    try:
        meta = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        meta = None
    if not isinstance(meta, dict):
        return found
    repo, commit = (
        _prompt_part(meta.get("lc_hub_repo")),
        _prompt_part(meta.get("lc_hub_commit_hash")),
    )
    if repo and commit:
        owner = _prompt_part(meta.get("lc_hub_owner"))
        found.add((f"{owner}/{repo}" if owner and owner != "-" else repo, commit))
    entries = meta.get("opik_prompts")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        name = _prompt_part(entry.get("name"))
        info = entry.get("version") if isinstance(entry.get("version"), dict) else {}
        assert isinstance(info, dict)
        number = _prompt_part(info.get("version_number"))
        ver = _prompt_part(info.get("commit")) or number
        if name and ver:
            found.add((name, ver))
    return found


# --- agent sessions: the task a trace was given -------------------------------------------

# LangChain message reprs as OpenLIT records them: content='...' or content="..."
_REPR_CONTENT = re.compile(r"""content=(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")""")
_USER_ROLES = ("user", "human")


def _message_text(message: Any) -> str | None:
    """The text of one user message in the shapes the instrumentation libraries record."""
    if isinstance(message, str):
        found = _REPR_CONTENT.match(message.strip())
        if found:
            text = found.group(1) if found.group(1) is not None else found.group(2)
            return text.encode().decode("unicode_escape") if "\\" in text else text
        return message.strip() or None
    if isinstance(message, (list, tuple)) and len(message) == 2:  # ["user", "text"]
        role, text = message
        ok = isinstance(role, str) and role.lower() in _USER_ROLES and isinstance(text, str)
        return text if ok else None
    if not isinstance(message, dict):
        return None
    if message.get("lc") == 1 and message.get("type") == "constructor":  # LangChain JSON
        ids = message.get("id") or []
        kwargs = message.get("kwargs") or {}
        human = bool(ids) and str(ids[-1]) == "HumanMessage"
        content = kwargs.get("content") if isinstance(kwargs, dict) else None
        return content if human and isinstance(content, str) else None
    role = message.get("role") or message.get("type")
    content = message.get("content")
    if isinstance(role, str) and role.lower() in _USER_ROLES and isinstance(content, str):
        return content
    return None


def _task_from(value: Any) -> str | None:
    """The first user message (or plain question) in a recorded task input."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value.strip() or None
    if isinstance(value, dict):
        if "inputs" in value:  # OpenLLMetry wraps the workflow input
            return _task_from(value["inputs"])
        messages = value.get("messages")
        if isinstance(messages, list):
            return next((t for m in messages if (t := _message_text(m))), None)
        return next((v for k in _QUERY_KEYS if isinstance(v := value.get(k), str) and v), None)
    if isinstance(value, list):
        return next((t for m in value if (t := _message_text(m))), None)
    return None


def task_texts(spans: Sequence[Span]) -> list[str]:
    """The task a trace was given, from the first span that recorded one.

    Read from each library's convention for a workflow's input: the root span's
    ``input.value`` (OpenInference), the ``workflow`` span's ``traceloop.entity.input``
    (OpenLLMetry) and ``gen_ai.workflow.input`` (OpenLIT, OpenTelemetry GenAI).
    """
    ordered = sorted(spans, key=lambda s: (s.start_ns, s.end_ns, s.span_id))
    ids = {s.span_id for s in ordered}
    roots = [s for s in ordered if s.parent_id is None or s.parent_id not in ids]
    candidates: list[Any] = [r.attributes.get("input.value") for r in roots]
    for span in ordered:
        a = span.attributes
        if a.get("traceloop.span.kind") == "workflow":
            candidates.append(a.get("traceloop.entity.input"))
        candidates.append(a.get("gen_ai.workflow.input"))
        if span.kind == "AGENT":
            candidates.append(a.get("input.value"))
    for value in candidates:
        text = _task_from(value) if value is not None else None
        if text:
            return [text]
    return []


def view_trace(spans: Sequence[Span], settings: Settings) -> TraceView:
    """Read one trace's retrieval stages, query identity and recorded capabilities."""
    ordered = sorted(spans, key=lambda s: (s.start_ns, s.end_ns, s.span_id))
    ids = {s.span_id for s in ordered}
    roots = [s for s in ordered if s.parent_id is None or s.parent_id not in ids]
    stages: list[_Stage] = []
    names: Counter[str] = Counter()
    metadata_keys: set[str] = set()
    query_id = None
    texts: list[str] = []
    llm_spans = 0
    llm_context = False
    prompt: list[str] = []
    prompts: set[tuple[str, str]] = set()
    for span in ordered:
        metadata = _metadata(span)
        metadata_keys.update(metadata)
        prompts |= span_prompts(span)
        if settings.query_attribute is not None and query_id is None:
            key = settings.query_attribute
            value = (
                metadata.get(key.removeprefix("metadata."))
                if key.startswith("metadata.")
                else span.attributes.get(key)
            )
            if isinstance(value, (str, int)) and str(value):
                query_id = str(value)
        if span.kind == "LLM":
            llm_spans += 1
            found_prompt = _prompt_text(span.attributes)
            prompt += found_prompt
            llm_context = llm_context or bool(found_prompt)
        if span.kind not in ("RETRIEVER", "RERANKER"):
            continue
        names[span.name] += 1
        name = span.name if names[span.name] == 1 else f"{span.name} #{names[span.name]}"
        if span.kind == "RETRIEVER":
            found = _documents(span.attributes, "retrieval.documents", settings.id_field)
            kind = settings.stage_kinds.get(span.name, "custom")
            inputs, input_scores = None, []
            text = _query_text(span.attributes.get("input.value"))
        else:
            found = _documents(span.attributes, "reranker.output_documents", settings.id_field)
            got = _documents(span.attributes, "reranker.input_documents", settings.id_field)
            inputs = got[0] if got else None
            input_scores = got[1] if got else []
            kind = settings.stage_kinds.get(span.name, "rerank")
            text = _query_text(span.attributes.get("reranker.query"))
        if text:
            texts.append(text)
        stages.append(
            _Stage(
                span=span,
                name=name,
                kind=kind,
                documents=found[0] if found else None,
                scores=found[1] if found else [],
                contents=found[2] if found else [],
                inputs=inputs,
                input_scores=input_scores,
            )
        )
    for root in roots:
        text = _query_text(root.attributes.get("input.value"))
        if text:
            texts.append(text)
    stages = _link(stages)
    dropped = sum(_dedupe(stage) for stage in stages)
    return TraceView(
        trace_id=ordered[0].trace_id,
        start_ns=ordered[0].start_ns,
        query_id=query_id,
        query_texts=texts,
        stages=stages,
        llm_context=llm_context,
        llm_spans=llm_spans,
        prompt=_normal("\n".join(prompt)),
        prompts=frozenset(prompts),
        metadata_keys=metadata_keys,
        session=any("session.id" in s.attributes for s in ordered),
        user=any("user.id" in s.attributes for s in ordered),
        duplicates_dropped=dropped,
        task_texts=task_texts(ordered) if settings.sessions else [],
    )


def _link(stages: list[_Stage]) -> list[_Stage]:
    """Connect rerankers to earlier stages using only their recorded input documents.

    When the input is exactly the union of earlier outputs, those stages are the parents.
    Otherwise the input becomes its own stage: drawn from earlier outputs when every input
    document appears in them (a drop between them is then observed), of unknown origin
    when it does not. Span nesting and timing are never used as evidence of an edge.
    """
    out: list[_Stage] = []
    for stage in stages:
        if stage.inputs is None or None in stage.inputs:
            out.append(stage)
            continue
        wanted = set(stage.inputs)
        usable = [
            s for s in out if s.documents is not None and None not in s.documents and s.documents
        ]
        exact = [s for s in usable if set(s.documents or []) <= wanted]
        if exact and set().union(*(set(s.documents or []) for s in exact)) == wanted:
            stage.parents, stage.linked = [s.name for s in exact], True
            out.append(stage)
            continue
        sources = [s for s in usable if wanted & set(s.documents or [])]
        drawn = bool(sources) and wanted <= set().union(*(set(s.documents or []) for s in sources))
        holder = _Stage(
            span=stage.span,
            name=f"{stage.name} input",
            kind="custom",
            documents=list(stage.inputs),
            scores=list(stage.input_scores),
            parents=[s.name for s in sources] if drawn else [],
            derived=True,
        )
        stage.parents, stage.linked = [holder.name], drawn
        out += [holder, stage]
    return out


def _dedupe(stage: _Stage) -> int:
    """Chunks mapped to one document ID keep their best (first) rank; returns drops."""
    if stage.documents is None or None in stage.documents:
        return 0
    contents = stage.contents or [[] for _ in stage.documents]
    first: dict[str | None, int] = {}
    docs: list[str | None] = []
    scores: list[float | None] = []
    merged: list[list[str]] = []
    for doc, score, text in zip(stage.documents, stage.scores, contents, strict=True):
        if doc in first:
            merged[first[doc]] = merged[first[doc]] + text if merged[first[doc]] and text else []
            continue
        first[doc] = len(docs)
        docs.append(doc)
        scores.append(score)
        merged.append(list(text))
    dropped = len(stage.documents) - len(docs)
    stage.documents, stage.scores, stage.contents = docs, scores, merged
    return dropped


def _normal(text: str) -> str:
    return " ".join(text.split()).casefold()


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _prompt_text(attributes: Mapping[str, Any]) -> list[str]:
    """Every recorded input message text on an LLM span (contents, or JSON ``input.value``)."""
    out = [
        value
        for key, value in attributes.items()
        if key.startswith("llm.input_messages.")
        and (key.endswith(".message.content") or key.endswith(".message_content.text"))
        and isinstance(value, str)
    ]
    if not out and isinstance(attributes.get("input.value"), str):
        raw = attributes["input.value"]
        try:
            out = list(_strings(json.loads(raw)))
        except ValueError:
            out = [raw]
    return out


MIN_PARTIAL = 40
"""Normalized characters a cut document must keep before it counts as partly present."""


def _presence(text: str, prompt: str) -> tuple[float, int]:
    """Fraction of ``text`` found in ``prompt`` as a whole, a leading or a trailing part,
    and where it starts (-1 if absent). Shorter pieces than :data:`MIN_PARTIAL` do not count.
    """
    if text in prompt:
        return 1.0, prompt.find(text)
    best, where = 0, -1

    def piece(n: int, tail: bool) -> str:
        return text[len(text) - n :] if tail else text[:n]

    for tail in (False, True):
        low, high = 0, len(text) - 1
        while low < high:  # containment is monotonic in the piece's length
            mid = (low + high + 1) // 2
            if piece(mid, tail) in prompt:
                low = mid
            else:
                high = mid - 1
        if low >= MIN_PARTIAL and low > best:
            best, where = low, prompt.find(piece(low, tail))
    return best / len(text), where


def _model_context(final: _Stage, prompt: str) -> ModelContext | None:
    """Which delivered documents reached the recorded prompt, in prompt order.

    Inferred by text matching: a document is present when its recorded text appears in the
    prompt, cut short when only a leading or trailing part does. A document without
    recorded text cannot be located, so the context is then only ``partial``.
    """
    if not prompt:
        return None
    found: list[tuple[int, ContextItem]] = []
    partial = False
    for doc, chunks in zip(final.documents or [], final.contents, strict=True):
        if doc is None:
            continue
        if not chunks:
            partial = True
            continue
        shares = [_presence(_normal(chunk), prompt) for chunk in chunks]
        if not any(share for share, _ in shares):
            continue
        where = min(pos for share, pos in shares if share)
        found.append((where, ContextItem(id=doc, truncated=any(share < 1 for share, _ in shares))))
    return ModelContext(
        coverage="partial" if partial else "observed",
        method="text_match",
        items=[item for _, item in sorted(found, key=lambda pair: pair[0])],
    )


def _final(view: TraceView, settings: Settings) -> _Stage:
    """The stage whose documents were delivered; raises a typed cause when unknowable."""
    if not view.stages:
        raise PipelineCallError("trace_no_retrieval", "no retriever or reranker span")
    if settings.final_span is not None:
        named = [s for s in view.stages if s.span.name == settings.final_span and not s.derived]
        if not named:
            raise PipelineCallError("trace_final_ambiguous", "the final span is absent")
        return named[-1]
    parents = {p for s in view.stages for p in s.parents}
    sinks = [s for s in view.stages if s.name not in parents]
    if len(sinks) != 1:
        raise PipelineCallError("trace_final_ambiguous", "several unconnected outputs")
    return sinks[0]


def trace_result(view: TraceView, settings: Settings, k: int) -> tuple[PipelineResult, float]:
    """The run's view of one trace and its retrieval latency in milliseconds."""
    final = _final(view, settings)
    if final.documents is None:
        raise PipelineCallError("trace_documents_unrecorded", "final span has no documents")
    if None in final.documents:
        raise PipelineCallError("document_id_missing", "a delivered document has no ID")
    if len(final.documents) > k:
        raise PipelineCallError("too_many_hits", "the trace delivered more than k documents")
    usable = [
        s
        for s in view.stages
        if s is not final and s.documents is not None and None not in s.documents
    ]
    kept = {s.name for s in usable} | {final.name}
    # Complete: nothing dropped, and every stage but a retriever has a recorded origin.
    complete = len(usable) + 1 == len(view.stages) and all(
        s.parents or (s.span.kind == "RETRIEVER" and not s.derived) for s in [*usable, final]
    )
    stages: list[StageTrace] = []
    for stage in [*usable, final]:
        # The final stage moves last; a parent must still precede its child.
        earlier = {s.name for s in stages}
        stages.append(
            StageTrace(
                name=stage.name,
                kind=stage.kind,  # type: ignore[arg-type]
                parents=[p for p in stage.parents if p in kept and p in earlier],
                hits=[
                    Hit(id=doc or "", score=score)
                    for doc, score in zip(stage.documents or [], stage.scores, strict=True)
                ],
                latency_ms=0.0
                if stage.derived
                else (stage.span.end_ns - stage.span.start_ns) / 1e6,
                source="reported",
            )
        )
    hits = [h.model_copy() for h in stages[-1].hits]
    coverage = EvidenceCoverage(
        ranked_output="observed",
        stage_trace="observed" if complete else "partial",
        source_mapping="unrecorded",
    )
    start = min(s.span.start_ns for s in view.stages)
    latency = (final.span.end_ns - start) / 1e6
    context = _model_context(final, view.prompt)
    return PipelineResult(hits=hits, stages=stages, coverage=coverage, context=context), latency


SESSION_STAGE = "session (all searches)"


def session_searches(view: TraceView) -> tuple[list[_Stage], int]:
    """A session's searches in order, and how many OpenLIT database duplicates were merged.

    OpenLIT records each search twice: a ``retrieval`` span with the documents and a
    ``vectordb`` span with none (49.0). When a session has retrieval spans, its
    document-less database spans are those duplicates and are left out.
    """
    op = "gen_ai.operation.name"
    has_retrieval = any(s.span.attributes.get(op) == "retrieval" for s in view.stages)
    kept, merged = [], 0
    for stage in view.stages:
        if (
            has_retrieval
            and stage.documents is None
            and stage.span.attributes.get(op) == "vectordb"
        ):
            merged += 1
            continue
        kept.append(stage)
    return kept, merged


def session_result(view: TraceView, k: int) -> tuple[PipelineResult, float]:
    """An agent session's result: every document its searches delivered, first found first.

    Each search chain is a stage of its own; the session stage joins their outputs, in the
    order the agent first retrieved each document, so recall says whether the agent's
    searches found the relevant documents at all. Latency is the time spent in searches,
    not the model's turns between them.
    """
    stages, _ = session_searches(view)
    if not stages:
        raise PipelineCallError("trace_no_retrieval", "the session made no searches")
    parents = {p for st in stages for p in st.parents}
    outputs = [st for st in stages if st.name not in parents]
    if any(st.documents is None for st in outputs):
        raise PipelineCallError("trace_documents_unrecorded", "a search recorded no documents")
    if any(None in (st.documents or []) for st in outputs):
        raise PipelineCallError("document_id_missing", "a retrieved document has no ID")
    order: list[str] = []
    contents: dict[str, list[str]] = {}
    for st in outputs:
        for doc, chunks in zip(st.documents or [], st.contents or [], strict=False):
            assert doc is not None
            if doc not in contents:
                order.append(doc)
                contents[doc] = []
            contents[doc] += [c for c in chunks if c not in contents[doc]]
    if len(order) > k:
        raise PipelineCallError("too_many_hits", "the session retrieved more than k documents")
    traces = [
        StageTrace(
            name=st.name,
            kind=st.kind,  # type: ignore[arg-type]
            parents=list(st.parents),
            hits=[
                Hit(id=doc, score=score)
                for doc, score in zip(st.documents or [], st.scores, strict=True)
                if doc is not None
            ],
            latency_ms=0.0 if st.derived else (st.span.end_ns - st.span.start_ns) / 1e6,
            source="reported",
        )
        for st in stages
        if st.documents is not None and None not in st.documents
    ]
    searches_ms = sum(t.latency_ms for t in traces)
    traces.append(
        StageTrace(
            name=SESSION_STAGE,
            kind="custom",
            parents=[st.name for st in outputs],
            hits=[Hit(id=doc) for doc in order],
            latency_ms=0.0,
            source="reported",
        )
    )
    union = _Stage(
        span=outputs[-1].span,
        name=SESSION_STAGE,
        kind="custom",
        documents=list(order),
        scores=[None] * len(order),
        contents=[contents[d] for d in order],
    )
    complete = len(traces) == len(stages) + 1
    coverage = EvidenceCoverage(
        ranked_output="observed",
        stage_trace="observed" if complete else "partial",
        source_mapping="unrecorded",
    )
    hits = [Hit(id=doc) for doc in order]
    context = _model_context(union, view.prompt)
    return PipelineResult(hits=hits, stages=traces, coverage=coverage, context=context), searches_ms


# --- the import --------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass
class _Match:
    by_question: dict[str, list[TraceView]]
    unmatched: list[str]
    ambiguous_texts: int


def _match(views: list[TraceView], dataset: Dataset, settings: Settings) -> _Match:
    known = {q.query_id for q in dataset.queries}
    texts: dict[str, list[str]] = defaultdict(list)
    for q in dataset.queries:
        if q.text:
            texts[_norm(q.text)].append(q.query_id)
    by_question: dict[str, list[TraceView]] = defaultdict(list)
    unmatched = []
    for view in views:
        found = None
        if settings.query_attribute is not None:
            found = view.query_id if view.query_id in known else None
        else:
            # A session is matched by its task only: an agent's search queries are rewrites,
            # and one that happens to equal another question must not claim it.
            for text in view.task_texts if settings.sessions else view.query_texts:
                candidates = texts.get(_norm(text)) or []
                if len(candidates) == 1:
                    found = candidates[0]
                    break
        if found is None:
            unmatched.append(view.trace_id)
        else:
            by_question[found].append(view)
    ambiguous = sum(len(ids) for ids in texts.values() if len(ids) > 1)
    return _Match(dict(by_question), unmatched, ambiguous)


class TracePipeline:
    """Answers each benchmark question from its imported trace; it cannot call anything."""

    thread_safe = True

    def __init__(
        self, match: _Match, settings: Settings, k: int, kept: dict[str, TraceView]
    ) -> None:
        self.match, self.settings, self.k, self.kept = match, settings, k, kept
        self.latency: dict[str, float] = {}
        self.context: dict[str, str | None] = {}
        """Model-context coverage per measured question (``None``: no prompt recorded)."""

    def __call__(self, request: PipelineRequest) -> PipelineResult:
        views = self.match.by_question.get(request.query_id) or []
        if not views:
            raise PipelineCallError("trace_missing", "no trace for this question")
        if len(views) > 1 and self.settings.duplicates == "error":
            raise PipelineCallError("trace_ambiguous", "several traces for this question")
        view = self.kept[request.query_id]
        if self.settings.sessions:
            result, latency = session_result(view, self.k)
        else:
            result, latency = trace_result(view, self.settings, self.k)
        self.latency[request.query_id] = latency
        self.context[request.query_id] = result.context.coverage if result.context else None
        return result


def prompt_summary(used: Mapping[str, Collection[str]]) -> dict[str, str | list[str]]:
    """Each prompt's version, or its sorted versions when the run mixed several."""
    return {
        name: next(iter(versions)) if len(versions) == 1 else sorted(versions)
        for name, versions in sorted(used.items())
    }


def import_traces(
    dataset: Dataset,
    path: str | Path,
    settings: Settings | None = None,
    *,
    k: int | None = None,
    label: str | None = None,
    evidence: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(run, report)``: a run file scored like a live run, and a capability report.

    ``k`` defaults to the longest delivered ranking among matched traces. Questions with no
    usable trace fail with a stated cause, so the run is ``partial`` and cannot pass.
    """
    settings = settings or Settings()
    path = Path(path)
    spans, shape = read_spans(path, settings.stage_kinds)
    grouped: dict[str, list[Span]] = defaultdict(list)
    for span in spans:
        grouped[span.trace_id].append(span)
    views = [view_trace(group, settings) for group in grouped.values()]
    match = _match(views, dataset, settings)
    kept = {qid: max(found, key=lambda v: v.start_ns) for qid, found in match.by_question.items()}
    if k is None:
        lengths = []
        for view in kept.values():
            if settings.sessions:
                retrieved: set[str | None] = set()
                for stage in session_searches(view)[0]:
                    retrieved.update(stage.documents or [])
                lengths.append(len(retrieved - {None}))
                continue
            try:
                final = _final(view, settings)
            except PipelineCallError:
                continue
            lengths.append(len(final.documents or []))
        k = max([*lengths, 1])
    if not 1 <= k <= 10000:
        raise TraceImportError("k must be between 1 and 10000")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pipeline = TracePipeline(match, settings, k, kept)
    options = PipelineOptions(
        k=k, warmup=0, repeats=1, evidence=evidence, label=label, retry=NO_RETRY
    )
    used: dict[str, set[str]] = defaultdict(set)
    for qid, view in kept.items():
        found = match.by_question.get(qid) or []
        if len(found) == 1 or settings.duplicates == "latest":  # traces actually used
            for name, version in view.prompts:
                used[name].add(version)
    config: dict[str, Any] = {
        "adapter": "trace_import",
        "name": FORMAT,
        "shape": shape,
        "sha256": digest,
        "pipeline_version": f"traces:{digest[:16]}",
        "settings": {
            "query_attribute": settings.query_attribute,
            "id_field": settings.id_field,
            "final_span": settings.final_span,
            "stage_kinds": dict(settings.stage_kinds),
            "duplicates": settings.duplicates,
            **({"sessions": True} if settings.sessions else {}),
        },
    }
    if used:  # absent when no prompt versions were recorded, so older configs are unchanged
        config["prompts"] = prompt_summary(used)
    run = execute_pipeline(dataset, pipeline, options, config=config)
    _use_trace_timing(run, pipeline.latency)
    for q in run["queries"]:
        found = match.by_question.get(q["query_id"]) or []
        if len(found) == 1 or (found and settings.duplicates == "latest"):
            # Local link for evaluations keyed by trace (Phoenix, Langfuse); never uploaded.
            chosen = kept[q["query_id"]]
            q["trace_id"] = chosen.trace_id
            if chosen.prompts:
                q["prompts"] = [{"name": n, "version": v} for n, v in sorted(chosen.prompts)]
    report = capability_report(
        views, match, dataset, settings, run, shape=shape, k=k, context=pipeline.context
    )
    return run, report


def _use_trace_timing(run: dict[str, Any], latency: Mapping[str, float]) -> None:
    """Replace replay timings (meaningless) with what the application's spans recorded."""
    for q in run["queries"]:
        if q.get("error") is None and q["query_id"] in latency:
            q["latency_ms"] = latency[q["query_id"]]
            q["latency_samples_ms"] = [latency[q["query_id"]]]
        q.pop("elapsed_ms", None)
    run["timing"].update(
        scope="imported from application traces: first retrieval span start to final "
        "ranking span end, as the application recorded it; not measured by Vectraudit",
        source="trace",
        concurrency=1,
    )
    run["timing"].pop("retry", None)
    run["summary"] = summarize(run["queries"], run["dataset"]["n_queries"])


def _capability(status: str, detail: str) -> dict[str, str]:
    return {"status": status, "detail": detail}


def _prompt_capability(views: Sequence[TraceView], run: Mapping[str, Any]) -> dict[str, Any]:
    traced = sum(bool(v.prompts) for v in views)
    questions = sum(bool(q.get("prompts")) for q in run["queries"])
    mixed = {
        name: versions
        for name, versions in ((run["backend"].get("config") or {}).get("prompts") or {}).items()
        if isinstance(versions, list)
    }
    detail = (
        f"Managed prompt versions recorded in {traced} of {len(views)} traces and for "
        f"{questions} of {len(run['queries'])} questions."
    )
    if mixed:
        detail += (
            " Mixed versions in this run: "
            + "; ".join(
                f"{name} ({', '.join(versions)})" for name, versions in sorted(mixed.items())
            )
            + "."
        )
    if not traced:
        detail += (
            " Release checks cannot tell whether a prompt changed. Record prompt versions "
            "(OpenInference prompt.id and llm.prompt_template.version, Langfuse prompt links, "
            "LangChain hub prompts, or Opik prompts) to have prompt changes reported."
        )
    status = "missing" if not traced else ("observed" if traced == len(views) else "partial")
    return _capability(status, detail)


def capability_report(
    views: list[TraceView],
    match: _Match,
    dataset: Dataset,
    settings: Settings,
    run: Mapping[str, Any],
    *,
    shape: str,
    k: int,
    context: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """What the traces recorded, what they could not show, and what was inferred.

    Holds counts, span names and attribute names only, never document or question text.
    """
    errors = Counter(q["error"]["code"] for q in run["queries"] if q.get("error"))
    measured = sum(1 for q in run["queries"] if q.get("error") is None)
    kept = [
        match.by_question[q.query_id][-1]
        for q in dataset.queries
        if q.query_id in match.by_question
    ]
    # In sessions mode, OpenLIT's document-less database duplicates are not searches.
    stage_spans = [
        s
        for v in views
        for s in (session_searches(v)[0] if settings.sessions else v.stages)
        if not s.derived
    ]
    unrecorded = sum(1 for s in stage_spans if s.documents is None)
    missing_ids = sum(1 for s in stage_spans if s.documents is not None and None in s.documents)
    rerankers = [s for s in stage_spans if s.span.kind == "RERANKER"]
    linked = sum(1 for s in rerankers if s.linked)
    stage_names: Counter[str] = Counter()
    for v in views:
        for s in v.stages:
            stage_names[f"{s.span.name} ({s.kind})"] += 1
    llm = sum(1 for v in views if v.llm_spans)
    llm_context = sum(1 for v in views if v.llm_context)
    metadata_keys = sorted(set().union(*(v.metadata_keys for v in views)) if views else set())
    sessions = sum(1 for v in views if v.session or v.user)
    dropped = sum(v.duplicates_dropped for v in views)

    def share(n: int, total: int) -> str:
        return f"{n} of {total}"

    context_counts: Counter[str] = Counter({"observed": 0, "partial": 0, "none": 0})
    for coverage in (context or {}).values():
        context_counts[coverage or "none"] += 1
    total_stages = len(stage_spans)
    ids_ok = total_stages - unrecorded - missing_ids
    capabilities = {
        "stable_document_ids": _capability(
            "observed"
            if total_stages and ids_ok == total_stages
            else ("partial" if ids_ok else "missing"),
            f"{share(ids_ok, total_stages)} retrieval/reranker spans recorded an ID for every "
            f"document; {unrecorded} recorded no documents; {missing_ids} had documents "
            "without IDs"
            + ("" if settings.id_field is None else f" (IDs from metadata.{settings.id_field})"),
        ),
        "final_ranking": _capability(
            "observed" if measured == len(dataset) else ("partial" if measured else "missing"),
            f"{share(measured, len(dataset))} questions have a usable delivered ranking (k={k})",
        ),
        "stages": _capability(
            "observed" if stage_names else "missing",
            ", ".join(f"{name}: {n} traces" for name, n in sorted(stage_names.items()))
            or "no retriever or reranker spans",
        ),
        "document_flow": _capability(
            "not_applicable"
            if not rerankers
            else ("observed" if linked == len(rerankers) else "partial"),
            "no reranker spans; nothing to connect"
            if not rerankers
            else f"{share(linked, len(rerankers))} reranker spans recorded input documents "
            "drawn from earlier stage outputs, so documents lost before or inside the reranker "
            "are attributed; the others have no established origin and their losses are not "
            "attributed",
        ),
        "filters_and_tenant_context": _capability(
            "partial" if metadata_keys or sessions else "missing",
            "None of the supported trace formats has a standard attribute for retrieval filters. "
            + (
                f"Metadata keys seen: {', '.join(metadata_keys[:20])}"
                + (" …" if len(metadata_keys) > 20 else "")
                + ". "
                if metadata_keys
                else "No span metadata. "
            )
            + f"Session or user IDs in {share(sessions, len(views))} traces. "
            "The benchmark's own filters and context were not checked against them.",
        ),
        "model_context": _capability(
            "observed"
            if measured and context_counts["observed"] == measured
            else (
                "partial" if context_counts["observed"] + context_counts["partial"] else "missing"
            ),
            f"LLM spans in {share(llm, len(views))} traces; input messages recorded in "
            f"{llm_context}. Of {measured} measured questions, the delivered documents were "
            f"located in the prompt for {context_counts['observed']}, partly (some documents "
            f"had no recorded text) for {context_counts['partial']}, and not at all for "
            f"{context_counts['none']} (no prompt recorded). Inferred by matching recorded "
            "document text in the prompt; answers and citations are not imported yet.",
        ),
        "prompt_versions": _prompt_capability(views, run),
        **({"agent_sessions": _session_capability(views, match)} if settings.sessions else {}),
        "replay": _capability(
            "not_available",
            "A trace file cannot rerun the application. Register a Python or HTTP pipeline to "
            "retest a change.",
        ),
        "latency": _capability(
            "reported",
            "From span timestamps the application recorded, under whatever load it had; "
            "never compared with latency Vectraudit measured.",
        ),
    }
    gaps = []
    if match.unmatched:
        gaps.append(
            f"{len(match.unmatched)} traces matched no benchmark question"
            + (
                f" (no {settings.query_attribute} attribute with a known question ID)"
                if settings.query_attribute
                else (
                    " (their task input is not a benchmark question, or none was recorded)"
                    if settings.sessions
                    else " (their query text is not a benchmark question)"
                )
            )
        )
    if match.ambiguous_texts and settings.query_attribute is None:
        gaps.append(
            f"{match.ambiguous_texts} benchmark questions share their text with another and "
            "cannot be matched by text; record a question ID attribute"
        )
    for code, n in sorted(errors.items()):
        gaps.append(f"{n} questions failed: {code}")
    if dropped:
        gaps.append(
            f"{dropped} repeated document IDs within a span were dropped, keeping the best rank"
        )
    return {
        "format": "vectraudit.trace_import_report",
        "format_version": 1,
        "source": {"format": FORMAT, "shape": shape, "sha256": run["backend"]["config"]["sha256"]},
        "traces": len(views),
        "retrieval_spans": len(stage_spans),
        "questions": {
            "benchmark": len(dataset),
            "matched": len(kept),
            "measured": measured,
            "by": settings.query_attribute or ("task input" if settings.sessions else "query text"),
            "several_traces": sum(1 for found in match.by_question.values() if len(found) > 1),
        },
        "capabilities": capabilities,
        "gaps": gaps,
        "run_id": run["run_id"],
    }


def _session_capability(views: Sequence[TraceView], match: _Match) -> dict[str, str]:
    counts = [len(session_searches(v)[0]) for v in views]
    merged = sum(session_searches(v)[1] for v in views)
    tasks = sum(1 for v in views if v.task_texts)
    return _capability(
        "observed" if views and tasks == len(views) else ("partial" if tasks else "missing"),
        f"{len(views)} traces read as agent sessions; a task input was recorded in {tasks}. "
        + (f"Searches per session: {min(counts)} to {max(counts)}. " if counts else "No searches. ")
        + (f"{merged} OpenLIT database spans merged into their retrieval. " if merged else "")
        + "A session is scored on the documents its searches retrieved, in the order the "
        "agent first found them; each search is a stage of its own. Whether the model then "
        "used a document is inferred from its recorded prompts.",
    )


def render_report(report: Mapping[str, Any]) -> str:
    """The capability report as plain text for the terminal."""
    q = report["questions"]
    lines = [
        f"Imported {report['traces']} traces ({report['source']['shape']}); "
        f"{q['matched']} of {q['benchmark']} questions matched by {q['by']}, "
        f"{q['measured']} measured.",
        "",
        "What the traces show:",
    ]
    for name, item in report["capabilities"].items():
        lines.append(f"  {name.replace('_', ' ')}: {item['status'].replace('_', ' ')}")
        lines.append(f"    {item['detail']}")
    if report["gaps"]:
        lines += ["", "Gaps:", *(f"  - {gap}" for gap in report["gaps"])]
    return "\n".join(lines)
