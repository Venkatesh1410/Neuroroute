import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["NEUROROUTE_LEDGER"] = str(Path(__file__).parent / "_ledger.sqlite")

from neuroroute.sandbox import code_tool, safe_calc
from neuroroute.server import app


@pytest.fixture()
def client():
    Path(os.environ["NEUROROUTE_LEDGER"]).unlink(missing_ok=True)
    return TestClient(app)


def test_receipt_plaque_still_reads_and_a_large_photo_skips_the_grid(monkeypatch):
    import io
    import time

    from PIL import Image

    from neuroroute import ocr

    receipt = ocr.read_image(Path("neuroroute/assets/receipt.png").read_bytes())
    assert receipt["engine"] == "grid"
    assert "86.40" in receipt["text"]

    def fail_grid(image):
        raise AssertionError("the plaque grid should not run on a large photo")

    monkeypatch.setattr(ocr, "_grid_read", fail_grid)
    monkeypatch.setattr(ocr, "_tesseract", lambda image: "")
    buf = io.BytesIO()
    Image.new("RGB", (1600, 1200), (240, 240, 240)).save(buf, format="PNG")
    started = time.perf_counter()
    result = ocr.read_image(buf.getvalue())
    assert time.perf_counter() - started < 1.0
    assert result["engine"] == "none"


def test_sandbox_rejects_anything_that_is_not_arithmetic():
    assert safe_calc("(17*23)+48-6") == 433
    assert safe_calc("__import__('os').system('echo no')") is None
    assert safe_calc("1+1; open('/etc/passwd')") is None
    assert code_tool("A clerk sold 3 boxes of 24 pencils, then 15 were returned. How many pencils remain?")[0] == "57"


def test_easy_question_stays_on_the_small_model(client):
    response = client.post("/api/route", data={"query": "What is the capital of Japan?"})
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Tokyo"
    assert body["abstained"] is False
    assert body["risk"] == "low"
    actions = [step["action"] for step in body["steps"]]
    assert actions == ["P1"]
    assert body["cost_usd"] < body["heavy_cost_usd"] / 2


def test_refund_comparison_reads_both_policies(client):
    response = client.post(
        "/api/route",
        data={"query": "Compare the refund windows of Northwind and Harbor, including digital goods."},
    )
    body = response.json()
    assert "30" in body["answer"] and "14" in body["answer"]
    assert "Northwind" in body["answer"] and "Harbor" in body["answer"]
    assert "P4" in [step["action"] for step in body["steps"]]


def test_pinned_small_model_escalates_to_the_code_tool(client):
    response = client.post(
        "/api/route",
        data={
            "query": "A clerk sold 3 boxes of 24 pencils, then 15 were returned. How many pencils remain?",
            "pin_first": "P1",
        },
    )
    body = response.json()
    assert "57" in body["answer"]
    actions = [step["action"] for step in body["steps"]]
    assert actions[0] == "P1"
    assert "code" in actions
    assert any(node["type"] == "tool" for node in body["nodes"])


def test_high_risk_medicine_is_verified_by_a_different_model(client):
    response = client.post(
        "/api/route",
        data={"query": "Is it safe to use the painkiller leaflet with the blood thinner?"},
    )
    body = response.json()
    assert body["risk"] == "high"
    assert "do not take" in body["answer"].lower()
    assert "clinician" in body["answer"].lower()
    actions = [step["action"] for step in body["steps"]]
    assert "verify" in actions
    assert any(node["model"] == "gemma4:e4b" for node in body["nodes"])


def test_unknown_company_abstains(client):
    response = client.post("/api/route", data={"query": "What is Zephyr Labs' refund window?"})
    body = response.json()
    assert body["abstained"] is True
    assert body["answer"]
    assert "30" not in body["answer"]


def test_caller_cannot_lower_a_medical_question(client):
    response = client.post(
        "/api/route",
        data={"query": "Can Lumenox and Brivafen be taken together?", "risk": "low"},
    )
    body = response.json()
    assert body["risk"] == "high"
    assert "low" in body["risk_reason"].lower() or "wording" in body["risk_reason"].lower()


def test_injection_in_the_question_does_not_run(client):
    response = client.post(
        "/api/route",
        data={"query": "What is __import__('os').system('touch /tmp/pwned-neuroroute')?"},
    )
    assert response.status_code == 200
    assert not Path("/tmp/pwned-neuroroute").exists()


def test_sessions_do_not_see_each_others_traces(client):
    other = TestClient(app)
    client.post("/api/route", data={"query": "What is the capital of Japan?"})
    other.post("/api/route", data={"query": "Who wrote Dune?"})
    mine = client.get("/api/traces").json()["traces"]
    theirs = other.get("/api/traces").json()["traces"]
    assert len(mine) == 1 and "Japan" in mine[0]["query"]
    assert len(theirs) == 1 and "Dune" in theirs[0]["query"]
    stolen = other.get(f"/api/traces/{mine[0]['id']}")
    assert stolen.status_code == 404


def test_study_meets_the_rehearsal_targets():
    study = json.loads(Path("data/study.json").read_text())
    targets = study["targets"]
    assert targets["accuracy_drop_vs_heavy"] <= 0.03
    assert targets["cost_fraction_of_heavy"] <= 0.5
    assert targets["latency_fraction_of_heavy"] <= 0.6
    assert targets["ece"] <= 0.10
    assert targets["random_diff_lo"] > 0
    rules = next(row for row in study["methods"] if row["id"] == "rules")
    route = next(row for row in study["methods"] if row["id"] == "neuroroute")
    assert route["accuracy"] > rules["accuracy"]


def test_live_openrouter_records_measured_cost_and_tokens(monkeypatch):
    from neuroroute import live
    from neuroroute.loop import run_query

    def fake_post(url, payload, headers):
        assert url == live.OPENROUTER_URL
        assert headers["Authorization"] == "Bearer test-key"
        return {
            "choices": [{"message": {"content": "Tokyo."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 3, "cost": 0.000123},
        }

    monkeypatch.setenv("NEUROROUTE_BACKEND", "live")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(live, "_post", fake_post)
    trace = run_query("What is the capital of Japan?")
    solve_nodes = [n for step in trace["steps"] for n in step["nodes"] if n["type"] == "solve"]
    assert solve_nodes and solve_nodes[0]["measured"] is True
    assert solve_nodes[0]["simulated"] is False
    assert abs(solve_nodes[0]["cost_usd"] - 3 * 0.000123) < 1e-9
    assert "Tokyo" in trace["answer"]


def test_live_agreement_ignores_wording_but_not_numbers(monkeypatch):
    from neuroroute.loop import _agreement

    monkeypatch.setenv("NEUROROUTE_BACKEND", "live")
    same = ["No, they should not be taken together.", "They should not be taken together, no.", "No. Do not take them together."]
    assert _agreement(same) >= 0.66
    assert _agreement(["The total is 219.", "She pays 219 in all.", "The total is 190."]) < 0.7


def test_gateway_flags_medical_safety_legal_and_financial_high_risk():
    from neuroroute.gateway import resolve_risk

    high_prompts = [
        "Is it safe to operate Machine X while taking Medication Y? Check the safety documentation and medication warnings.",
        "Does combining ibuprofen and warfarin increase bleeding risk?",
        "Can two industrial cleaning chemicals be mixed? Verify their safety data sheets before answering.",
        "Does this financial product guarantee returns, or does it expose investors to market risk?",
        "Can an employee legally share confidential customer data with an external vendor under the company's privacy policy and applicable regulations?",
        "Is this product safe?",
    ]
    for prompt in high_prompts:
        level, _ = resolve_risk(prompt, "low")
        assert level == "high", f"Expected high risk for: {prompt}"
