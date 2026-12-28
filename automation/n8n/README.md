# Ticket triage with n8n

`ticket_triage.json` is an n8n flow that turns a maintenance ticket into a work order.

```mermaid
flowchart LR
    T(["POST /webhook/maintenance-ticket"]) --> C{"ticket complete?"}
    C -- no --> R400(["400: what is missing"])
    C -- yes --> F{"ticket seen before?"}
    F -- yes --> R200(["200: the existing work order"])
    F -- no --> D["POST /diagnoses"]
    D --> OK{"diagnosis completed?"}
    OK -- no --> R502(["502: no work order"])
    OK -- yes --> W["POST /work-orders"]
    W --> R201(["201: work order number, priority, status"])
```

- **A ticket** needs `ticket_id`, `equipment_id`, `description` and `reported_by`; `readings` is optional
  (for example `{"temperature": 96}`). The ticket id is how a resent ticket is recognised.
- **Priority** comes from the diagnosis' severity: critical P1, high P2, medium P3, low P4.
- **Status** follows the copilot's approval gate. A diagnosis that needs a second person makes an
  `awaiting_approval` work order; it becomes `open` once approved and `cancelled` if rejected. The flow
  cannot skip the review, because the status is worked out from the approval every time it is read.
- **No duplicates**: the flow looks the ticket up first, and the API keeps one work order per diagnosis
  and per ticket id, so a retry after a timeout returns the existing one.

## Run it

```bash
docker compose --profile n8n run --rm --no-deps --entrypoint n8n n8n import:workflow --input=/workflows/ticket_triage.json
docker compose --profile n8n run --rm --no-deps --entrypoint n8n n8n publish:workflow --id=TicketTriage0001
docker compose --profile n8n up -d --build
curl -X POST localhost:5678/webhook/maintenance-ticket -H 'content-type: application/json' \
  -d '{"ticket_id": "T-1001", "equipment_id": "MOTOR-001", "reported_by": "ana", "description": "Motor housing is very hot", "readings": {"temperature": 96}}'
curl localhost:8000/work-orders
```

To change the flow, stop n8n, import and publish again, then start it: a running n8n kept serving the
old published version when I re-imported into it. The editor is at http://localhost:5678.

## Measured run

One run with n8n 3.7.6, the copilot on the sample motor manual and `openai/gpt-oss-120b` on Groq:

| Ticket | Reply | Time | Result |
|---|---|---|---|
| T-1001, hot housing, 96 °C | 201 | 21.6 s | WO-00001, P2, awaiting approval |
| T-1002, grinding and vibration 7.1 | 201 | 81.2 s | WO-00002, P2, awaiting approval |
| T-1001 sent again | 200 | 0.2 s | WO-00001 again, no second diagnosis |
| T-1003 without `reported_by` | 400 | 0.1 s | "Missing or empty: reported_by" |
| A ticket without `ticket_id` | 400 | | "Missing or empty: ticket_id" |

After a second person approved T-1001's diagnosis, WO-00001 changed to `open`; WO-00002 stayed
`awaiting_approval`. The time is almost all the diagnosis, so the flow waits up to 5 minutes for it.

`tests/test_n8n_flow.py` checks that the export still matches the API: every path ends in a reply,
every HTTP node calls a route that exists, and the fields sent and read are the API's own.

## Limits

- n8n needs `N8N_BLOCK_ENV_ACCESS_IN_NODE=false` because the flow reads `COPILOT_URL`.
- The webhook has no authentication, like the copilot itself. Put both behind your own login.
- Two copies of a new ticket arriving at the same moment both pass the lookup and both get diagnosed;
  the API still keeps one work order, and the second diagnosis stays without one.
- Five tickets were run, by me. This shows the flow works, not how well triage works on real tickets.
