"""The exported n8n flow (automation/n8n/ticket_triage.json) must keep matching the API it calls."""

import json
import re
from pathlib import Path

from app.api import DiagnosisRequest, WorkOrderRequest, _work_order, app
from app.db import Diagnosis, WorkOrder

FLOW = json.loads((Path(__file__).parents[1] / "automation/n8n/ticket_triage.json").read_text())
NODES = {n["name"]: n for n in FLOW["nodes"]}
ROUTES = {(m, r.path) for r in app.routes for m in getattr(r, "methods", ())}


def targets(name: str) -> list[str]:
    outputs = FLOW["connections"].get(name, {}).get("main", [])
    return [link["node"] for branch in outputs for link in branch]


def test_every_path_from_the_webhook_ends_in_a_reply():
    (start,) = [n for n in NODES.values() if n["type"] == "n8n-nodes-base.webhook"]
    assert start["parameters"]["responseMode"] == "responseNode"
    seen, todo, leaves = set(), [start["name"]], []
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        nxt = targets(name)
        if not nxt:
            leaves.append(name)
        todo += nxt
    assert seen == set(NODES)  # no node is left unconnected
    assert all(NODES[n]["type"] == "n8n-nodes-base.respondToWebhook" for n in leaves)
    assert all(
        len(targets(n["name"])) == 2 for n in NODES.values() if n["type"] == "n8n-nodes-base.if"
    )


def test_http_nodes_call_routes_that_exist():
    calls = [n for n in NODES.values() if n["type"] == "n8n-nodes-base.httpRequest"]
    assert len(calls) == 3
    for node in calls:
        url = node["parameters"]["url"]
        assert url.startswith("={{ $env.COPILOT_URL }}/")
        assert (node["parameters"].get("method", "GET"), url.split("}}", 1)[1]) in ROUTES


def keys(text: str) -> set[str]:
    return set(re.findall(r"(\w+):", text))


def test_the_flow_sends_the_fields_the_api_expects():
    code = NODES["Check ticket"]["parameters"]["jsCode"]
    request = code[
        code.index("request: {") + len("request: {") : code.index("},", code.index("request: {"))
    ]
    assert keys(request) == set(DiagnosisRequest.model_fields)
    body = NODES["Create work order"]["parameters"]["jsonBody"]
    assert keys(body.split("stringify(", 1)[1]) == set(WorkOrderRequest.model_fields)
    (query,) = NODES["Find existing work order"]["parameters"]["queryParameters"]["parameters"]
    assert query["name"] == "ticket_ref"
    # Without a ticket id the lookup would list every work order, one n8n item each.
    assert "'ticket_id'" in code[: code.index(".filter(")]


def test_replies_only_use_fields_a_work_order_has():
    order = _work_order(
        WorkOrder(id=1, priority="P2"), Diagnosis(id="d", requires_approval=True), None
    )
    for name in ("Reply with work order", "Reply with existing work order"):
        used = set(re.findall(r"\$json\.(\w+)", NODES[name]["parameters"]["responseBody"]))
        assert used and used <= set(order)
