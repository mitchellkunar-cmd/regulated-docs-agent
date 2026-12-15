"""Phase 5: the demonstration application (rdagent.app). Uses the frozen runs; nothing calls a model."""

from __future__ import annotations

import csv
import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from rdagent.app.recorded import RecordedRuns
from rdagent.app.review import DATASETS, ReviewStore
from rdagent.app.server import build_server, is_loopback
from rdagent.app.service import Service
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer

RECORDED = RecordedRuns()


@pytest.fixture
def service(tmp_path):
    return Service(recorded=RECORDED, review=ReviewStore(labels_dir=tmp_path))


# ---------- recorded answers ----------

def test_the_demo_serves_the_73_recorded_questions_for_a_and_e():
    assert len(RECORDED.questions) == 73
    labels = {(o["config"], o["mode"]) for o in RECORDED.options()}
    assert labels == {("A", "live"), ("E", "replay"), ("E", "live")}


def test_a_recorded_view_has_provenance_a_trace_and_no_raw_model_draft(service):
    v = service.recorded_answer("fda-005", "E", "replay", 0)
    assert v["replayed"] and v["source"] == "recorded" and v["config"] == "E"
    kinds = [s["kind"] for s in v["trace"]]
    assert kinds[0] == "retrieve" and "semantic_verify" in kinds and "second_pass" in kinds and kinds[-1] == "final"
    cited = v["citations"][0]
    assert cited["document"]["version"] and cited["document"]["jurisdiction"] and cited["text"]
    assert '"raw"' not in json.dumps(v)  # the model's pre-verification draft is not served


def test_compare_is_labeled_paired_only_for_replays(service):
    assert service.compare("adv-ins-02", 0)["paired"] is True
    assert service.compare("adv-ins-02", 0, "live")["paired"] is False


def test_unknown_questions_and_runs_are_not_found(service):
    with pytest.raises(KeyError):
        service.recorded_answer("no-such-case")


# ---------- new questions ----------

def test_demo_mode_answers_new_questions_locally_and_refuses_live_configurations(service):
    v = service.ask("insurance", "How long do I have to file a proof of loss after a flood?")
    assert v["source"] == "local" and "NOT configuration A or E" in v["description"]
    with pytest.raises(PermissionError):
        service.ask("insurance", "anything", "A")
    with pytest.raises(ValueError):
        service.ask("insurance", "x" * 1001)


class FakeSystem:
    def __init__(self):
        self.calls = 0

    def answer(self, question, tracer):
        self.calls += 1
        with tracer.span("retrieve", strategy="hybrid", results=[]):
            pass
        return Answer("Scripted.", [], False, outcome="supported")


def test_live_mode_uses_the_injected_system_and_is_rate_limited(tmp_path):
    fake = FakeSystem()
    svc = Service(recorded=RECORDED, review=ReviewStore(labels_dir=tmp_path), live=True, live_per_minute=2,
                  live_factory=lambda domain, config: fake)
    assert svc.ask("insurance", "q?", "E")["source"] == "live"
    svc.ask("insurance", "q?", "A")
    with pytest.raises(PermissionError):
        svc.ask("insurance", "q?", "A")
    assert fake.calls == 2


# ---------- blind review ----------

def test_review_items_never_carry_system_identity_or_automated_verdicts():
    store = ReviewStore()
    for ds in DATASETS.values():
        rows = list(csv.DictReader(ds.path.open(encoding="utf-8", newline="")))
        items = store.items(ds.id)
        assert len(items) == len(rows) and len({i["item_id"] for i in items}) == len(rows)
        served = json.dumps(items)
        for col in ds.hidden:
            assert all(col not in i for i in items)
            for r in rows:  # no hidden value of any substance leaks through another field
                v = (r.get(col) or "").strip()
                if len(v) > 20 and col != "passages":
                    assert v not in served, (ds.id, col)


def test_labels_are_appended_separately_and_latest_wins(tmp_path):
    store = ReviewStore(labels_dir=tmp_path)
    item = store.items("verification_audit")[0]["item_id"]
    store.save("verification_audit", {"item_id": item, "reviewer": "r1", "claim_entailment": "no"})
    store.save("verification_audit", {"item_id": item, "reviewer": "r1", "claim_entailment": "yes", "notes": "n"})
    assert len(store.records("verification_audit")) == 2
    assert store.labels_for("verification_audit", "r1")[item]["claim_entailment"] == "yes"
    assert list(tmp_path.iterdir()) == [tmp_path / "verification_audit.jsonl"]


def test_labels_are_validated(tmp_path):
    store = ReviewStore(labels_dir=tmp_path)
    item = store.items("scorer_calibration")[0]["item_id"]
    for bad in ({"item_id": "nope", "reviewer": "r", "overall_correct": "yes"},
                {"item_id": item, "reviewer": "", "overall_correct": "yes"},
                {"item_id": item, "reviewer": "r", "overall_correct": "probably"},
                {"item_id": item, "reviewer": "r"}):
        with pytest.raises(ValueError):
            store.save("scorer_calibration", bad)


def test_csv_round_trip_and_refusal_of_model_judgments(tmp_path):
    a = ReviewStore(labels_dir=tmp_path / "a")
    item = a.items("accepted_claims_audit")[0]["item_id"]
    a.save("accepted_claims_audit", {"item_id": item, "reviewer": "r1", "claim_entailment": "partial"})
    exported = a.export_csv("accepted_claims_audit")
    b = ReviewStore(labels_dir=tmp_path / "b")
    assert b.import_csv("accepted_claims_audit", exported) == {"imported": 1}
    assert b.labels_for("accepted_claims_audit", "r1")[item]["claim_entailment"] == "partial"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["item_id", "reviewer", "claim_entailment", "judge_anthropic"])
    w.writerow([item, "r2", "yes", "supported"])
    with pytest.raises(ValueError, match="refused"):
        b.import_csv("accepted_claims_audit", buf.getvalue())


def test_a_read_only_store_refuses_to_write(tmp_path):
    store = ReviewStore(labels_dir=tmp_path, writable=False)
    item = store.items("verification_audit")[0]["item_id"]
    with pytest.raises(PermissionError):
        store.save("verification_audit", {"item_id": item, "reviewer": "r", "claim_entailment": "yes"})


# ---------- evaluation ----------

def test_the_dashboard_separates_development_history_and_validation(service):
    ev = service.evaluation()
    runs = {r["run"] for r in ev["development"]["rows"]}
    assert {"A live rep0", "E replay rep0", "E live rep0"} <= runs
    assert all(r["domain"] and r["n"] for r in ev["historical"]["rows"])
    assert ev["validation"]["status"] == "not started"
    assert ev["development"]["paired"]["paired"]["difference_question_runs"] == 4


# ---------- server ----------

@pytest.fixture
def server(tmp_path):
    srv = build_server("127.0.0.1", 0, service=Service(recorded=RECORDED, review=ReviewStore(labels_dir=tmp_path)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url, data=None, ctype="application/json"):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_pages_carry_a_strict_content_security_policy(server):
    status, headers, body = get(server + "/")
    assert status == 200 and b"/app.js" in body
    assert "script-src 'self'" in headers["Content-Security-Policy"] and headers["X-Content-Type-Options"] == "nosniff"


def test_only_known_routes_and_files_are_served(server):
    for path in ("/../pyproject.toml", "/static/app.js", "/api/nothing", "/%2e%2e/README.md"):
        assert get(server + path)[0] == 404


def test_api_errors_are_json_with_the_right_status(server):
    assert get(server + "/api/answer?id=fda-004&repeat=99")[0] == 400
    assert get(server + "/api/answer?id=missing")[0] == 404
    assert get(server + "/api/ask", b"[1]")[0] == 400
    assert get(server + "/api/ask", json.dumps({"domain": "insurance", "question": "q", "config": "E"}).encode())[0] == 403


def test_a_label_round_trip_over_http(server):
    items = json.loads(get(server + "/api/review/items?dataset=verification_audit")[2])["items"]
    body = json.dumps({"dataset": "verification_audit", "item_id": items[0]["item_id"], "reviewer": "t",
                       "claim_entailment": "uncertain"}).encode()
    assert get(server + "/api/review/label", body)[0] == 200
    status, headers, csv_bytes = get(server + "/api/review/export?dataset=verification_audit")
    assert status == 200 and "attachment" in headers["Content-Disposition"] and b"uncertain" in csv_bytes


def test_live_mode_is_refused_off_loopback():
    assert is_loopback("127.0.0.1") and is_loopback("::1") and not is_loopback("0.0.0.0")
    with pytest.raises(SystemExit):
        build_server("0.0.0.0", 0, live=True)


def test_a_server_off_loopback_is_read_only():
    srv = build_server("0.0.0.0", 0)
    try:
        assert srv.service.review.writable is False and srv.service.live is False
        assert srv.service.info()["review_writable"] is False
    finally:
        srv.server_close()


def test_trace_steps_render_a_local_tracer():
    t = Tracer("x")
    with t.span("case"), t.span("retrieve", strategy="structured", results=[{"passage_id": "a#b", "score": 1.0}]):
        pass
    from dataclasses import asdict

    from rdagent.app.recorded import trace_steps
    steps = trace_steps([{k: v for k, v in asdict(s).items() if not k.startswith("_")} for s in t.spans],
                        {"abstained": True})
    assert [s["kind"] for s in steps] == ["retrieve", "final"] and steps[-1]["title"] == "Abstention"
