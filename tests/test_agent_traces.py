"""Agent traces from real instrumentation: what a session, step and search look like (49.0),
and agent sessions imported as benchmark questions (49.1).

The fixtures were produced by OpenInference, OpenLLMetry and OpenLIT instrumenting a LangGraph
ReAct agent (tests/fixtures/real_traces/generate/agent_common.py). These tests pin the shapes
recorded in docs/DECISIONS.md (49.0), and today's gap: an agent trace matches no benchmark
question, because the question is taken from a retriever's query and an agent rewrites it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vectraudit.evaluation.dataset import parse_dataset
from vectraudit.pipelines.traces import (
    SESSION_STAGE,
    Settings,
    TraceImportError,
    _message_text,
    import_traces,
    read_spans,
    task_texts,
)

FIXTURES = Path(__file__).parent / "fixtures" / "real_traces"
SEARCHES = {
    "t1": ["reset password", "two-factor setup"],
    "t3": ["support reply time", "billing invoices", "support"],
}


def sessions(name: str):
    spans, shape = read_spans(FIXTURES / f"agent_{name}.json")
    assert shape == "otlp-json"
    by_trace: dict[str, list] = {}
    for span in spans:
        by_trace.setdefault(span.trace_id, []).append(span)
    return [sorted(v, key=lambda s: s.start_ns) for v in by_trace.values()]


def task_of(spans) -> str:
    """Each library records the task differently (or not at all: OpenLIT)."""
    for span in spans:
        a = span.attributes
        if "traceloop.association.properties.task_id" in a:
            return a["traceloop.association.properties.task_id"]
        if isinstance(a.get("metadata"), str) and "task_id" in a["metadata"]:
            return json.loads(a["metadata"])["task_id"]
    question = next(
        s.attributes["gen_ai.workflow.input"]
        for s in spans
        if "gen_ai.workflow.input" in s.attributes
    )
    return "t1" if "password" in question else "t3"


@pytest.mark.parametrize("name", ["openinference", "openllmetry", "openlit"])
def test_one_trace_per_task_with_one_retriever_span_per_search(name):
    found = {}
    for spans in sessions(name):
        retrievers = [s for s in spans if s.kind == "RETRIEVER"]
        if name == "openlit":
            # OpenLIT records each search twice: the retriever and the database call.
            queries = [s.attributes.get("input.value") for s in retrievers if "GET" not in s.name]
        elif name == "openllmetry":
            # The documents are on chroma.query; the query text is on its parent span.
            parents = {s.span_id: s for s in spans}
            queries = [
                json.loads(parents[s.parent_id].attributes["traceloop.entity.input"])["query"]
                for s in retrievers
            ]
        else:
            queries = [s.attributes.get("input.value") for s in retrievers]
        found[task_of(spans)] = queries
    assert found == SEARCHES


def test_openinference_and_openllmetry_number_the_steps():
    for name, key in (
        ("openinference", None),
        ("openllmetry", "traceloop.association.properties.langgraph_step"),
    ):
        for spans in sessions(name):
            parents = {s.span_id: s for s in spans}
            steps = []
            for s in spans:
                if s.kind != "RETRIEVER":
                    continue
                if key is None:
                    steps.append(json.loads(s.attributes["metadata"])["langgraph_step"])
                else:  # chroma.query carries no step; its retrieval parent does
                    steps.append(int(parents[s.parent_id].attributes[key]))
            assert steps == sorted(steps)
            assert steps[0] == 2  # step 1 is the model deciding to search


def test_without_sessions_an_agent_trace_matches_no_question(tmp_path):
    dataset = parse_dataset((FIXTURES / "agent_tasks.jsonl").read_text())
    run, _ = import_traces(
        dataset, FIXTURES / "agent_openinference.json", Settings(id_field="doc_id")
    )
    assert all(q["error"] for q in run["queries"])


# --- 49.1: agent sessions ------------------------------------------------------------------

TASKS = {
    "t1": "Reset my password and turn on two-factor",
    "t3": "How fast does support reply?",
}


@pytest.mark.parametrize("name", ["openinference", "openllmetry", "openlit"])
def test_every_library_records_the_task_and_it_is_read(name):
    found = {task_of(spans): task_texts(spans) for spans in sessions(name)}
    assert found == {tid: [text] for tid, text in TASKS.items()}


@pytest.mark.parametrize(
    ("message", "text"),
    [
        (["user", "Reset it"], "Reset it"),
        (["assistant", "No"], None),
        ({"role": "user", "content": "Reset it"}, "Reset it"),
        ({"type": "human", "content": "Reset it"}, "Reset it"),
        (
            {
                "lc": 1,
                "type": "constructor",
                "id": ["langchain", "schema", "HumanMessage"],
                "kwargs": {"content": "Reset it"},
            },
            "Reset it",
        ),
        ("content='Reset it' additional_kwargs={} response_metadata={}", "Reset it"),
        ('content="Don\'t reset" additional_kwargs={}', "Don't reset"),
        ("content='It\\'s fine' id='x'", "It's fine"),
        ("Reset it", "Reset it"),
    ],
)
def test_user_messages_in_each_recorded_shape(message, text):
    assert _message_text(message) == text


def import_sessions(name: str, **settings):
    dataset = parse_dataset((FIXTURES / "agent_tasks.jsonl").read_text())
    return import_traces(
        dataset, FIXTURES / f"agent_{name}.json", Settings(sessions=True, **settings)
    )


@pytest.mark.parametrize("name", ["openinference", "openllmetry"])
def test_a_session_is_scored_on_everything_its_searches_retrieved(name):
    run, report = import_sessions(name, id_field="doc_id")
    by_id = {q["query_id"]: q for q in run["queries"]}
    assert all(q["error"] is None for q in by_id.values())
    assert report["questions"]["by"] == "task input"
    assert report["questions"]["measured"] == 2
    # t1 searched "reset password" then "two-factor setup": d1 was found, d5 never was.
    assert by_id["t1"]["ids"] == ["d4", "d1", "d3"]
    assert by_id["t1"]["metrics"]["recall"] == 0.5
    assert by_id["t3"]["metrics"]["recall"] == 1.0
    stages = by_id["t1"]["evidence"]["stages"]
    assert [s["name"] for s in stages][-1] == SESSION_STAGE
    assert len(stages) == 3  # two searches, then the session
    assert stages[-1]["parents"] == [s["name"] for s in stages[:-1]]
    # The model's next prompt holds every retrieved document (the tool passed its whole
    # output on), and d1 is the relevant one that reached it; d5 was never retrieved.
    context = by_id["t1"]["model_context"]
    assert context["method"] == "text_match"
    assert [item["id"] for item in context["items"]] == ["d4", "d1", "d3"]
    assert by_id["t1"]["evidence"]["context"]["reached"] == ["d1"]
    assert report["capabilities"]["agent_sessions"]["status"] == "observed"
    assert run["backend"]["config"]["settings"]["sessions"] is True


def test_openlit_sessions_match_but_record_no_document_ids():
    run, report = import_sessions("openlit")
    assert report["questions"]["matched"] == 2
    assert {q["error"]["code"] for q in run["queries"]} == {"document_id_missing"}
    detail = report["capabilities"]["agent_sessions"]["detail"]
    assert "5 OpenLIT database spans merged into their retrieval" in detail
    ids = report["capabilities"]["stable_document_ids"]["detail"]
    assert "0 recorded no documents" in ids  # the merged duplicates are not searches


def test_a_rewritten_search_never_claims_another_question():
    """An agent's search query equal to another benchmark question is not a match for it."""
    rows = [
        {"query_id": "t1", "text": TASKS["t1"], "relevant": {"d1": 1, "d5": 1}},
        {"query_id": "rewrite", "text": "reset password", "relevant": {"d4": 1}},
    ]
    dataset = parse_dataset("\n".join(json.dumps(r) for r in rows))
    path = FIXTURES / "agent_openinference.json"
    run, _ = import_traces(dataset, path, Settings(sessions=True, id_field="doc_id"))
    by_id = {q["query_id"]: q for q in run["queries"]}
    assert by_id["t1"]["error"] is None
    assert by_id["rewrite"]["error"]["code"] == "trace_missing"


def test_sessions_and_a_final_span_do_not_combine():
    with pytest.raises(TraceImportError, match="do not combine"):
        Settings(sessions=True, final_span="VectorStoreRetriever")
