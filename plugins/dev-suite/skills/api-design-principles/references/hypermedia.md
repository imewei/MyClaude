# Hypermedia (HATEOAS)

The server sends, with each representation, the links that are valid from that state. Clients pick links by relation name instead of building URLs and re-implementing the rules for when an action is allowed.

## When it pays off

| Use it | Skip it |
|---|---|
| Available actions depend on state and permissions, and the server should own that rule | Plain CRUD with no state machine |
| Clients you do not release (third parties, old mobile versions) | One first-party client deployed with the server |
| URLs need to move without breaking clients | Clients generated from OpenAPI, which hardcode paths and ignore links |

It costs payload size, extra documentation per relation, and only works if clients follow the links. A middle ground that is almost always worth it: `next`/`prev` links on paginated collections.

## Formats

| | HAL | JSON:API 1.1 |
|---|---|---|
| Media type | `application/hal+json` | `application/vnd.api+json` |
| Links | `_links.<rel>.href`, object or array; `templated: true` for URI templates | `links.<name>`: a URI string, a link object, or `null` |
| Scope | Adds links and `_embedded` to ordinary JSON | Prescribes the whole document (`data`, `type`, `id`, `attributes`, `relationships`) |
| Actions | Custom relations are normal; no method or body (HAL-FORMS adds `_templates`) | Resource links define `self`; other members need an extension, and clients ignore what the spec does not define |
| Status | Expired IETF draft, widely implemented | Published specification with strict negotiation: `415`/`406` on media type parameters other than `ext` and `profile` |

For state-driven actions, HAL is the lighter fit. Choose JSON:API when you want its document model, filtering and compound documents as well. Custom relations must be URIs or CURIEs; registered names (`self`, `next`, `prev`, `related`) can be used bare.

## FastAPI: links driven by state

Copy [rest-api-template.py](../assets/rest-api-template.py) to `main.py`; this module reuses its app, error shape and exception handlers. Tested with FastAPI 0.168 and Pydantic 2.14.

```python
# orders.py
from enum import Enum

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from main import ErrorResponse, app


class HALResponse(JSONResponse):
    media_type = "application/hal+json"


class OrderStatus(str, Enum):
    PENDING = "pending"
    PAID = "paid"
    CANCELLED = "cancelled"


class Link(BaseModel):
    href: str
    name: str | None = None
    templated: bool | None = None


class Order(BaseModel):
    id: str
    status: OrderStatus
    links: dict[str, Link | list[Link]] = Field(default_factory=dict, serialization_alias="_links")


# One table drives both the links and the guard, so they cannot disagree.
TRANSITIONS = {  # relation: (route name, state it needs, state it produces)
    "ex:cancel": ("cancel_order", OrderStatus.PENDING, OrderStatus.CANCELLED),
    "ex:pay": ("pay_order", OrderStatus.PENDING, OrderStatus.PAID),
}
ORDERS: dict[str, OrderStatus] = {}  # stands in for a database


def status_of(order_id: str) -> OrderStatus:
    if order_id not in ORDERS:
        raise HTTPException(404, detail={"message": "Order not found"})
    return ORDERS[order_id]


def represent(request: Request, order_id: str) -> Order:
    status = status_of(order_id)

    def path(route: str) -> Link:  # path only: does not echo the Host header, keeps root_path
        return Link(href=request.url_for(route, order_id=order_id).path)

    links = {"self": path("get_order"),
             "curies": [Link(name="ex", href="https://api.example.com/rels/{rel}", templated=True)]}
    links |= {rel: path(route) for rel, (route, needs, _) in TRANSITIONS.items() if status is needs}
    return Order(id=order_id, status=status, links=links)


def transition(request: Request, order_id: str, rel: str) -> Order:
    _, needs, result = TRANSITIONS[rel]
    status = status_of(order_id)
    if status is not needs:  # hiding the link is not enforcement
        message = f"Order is {status.value}, not {needs.value}"
        raise HTTPException(409, detail={
            "message": message,
            "details": [{"field": "status", "message": message, "code": "invalid_state"}]})
    ORDERS[order_id] = result  # with a database: UPDATE ... WHERE id = :id AND status = :needs
    return represent(request, order_id)


HAL = {"response_model": Order, "response_model_exclude_none": True, "response_class": HALResponse}
CONFLICT = {409: {"model": ErrorResponse, "description": "Not allowed in the current state"}}


@app.get("/api/orders/{order_id}", **HAL)
async def get_order(order_id: str, request: Request):
    return represent(request, order_id)


@app.post("/api/orders/{order_id}/cancellations", responses=CONFLICT, **HAL)
async def cancel_order(order_id: str, request: Request):
    return transition(request, order_id, "ex:cancel")


@app.post("/api/orders/{order_id}/payments", responses=CONFLICT, **HAL)
async def pay_order(order_id: str, request: Request):
    return transition(request, order_id, "ex:pay")
```

A pending order:

```json
{"id": "1", "status": "pending",
 "_links": {"self": {"href": "/api/orders/1"},
            "curies": [{"name": "ex", "href": "https://api.example.com/rels/{rel}", "templated": true}],
            "ex:cancel": {"href": "/api/orders/1/cancellations"},
            "ex:pay": {"href": "/api/orders/1/payments"}}}
```

When links depend on the caller's permissions, the response is per user: send `Cache-Control: private`.

## How a client follows links

- Know one entry URL and the relation names, nothing else. Look links up by relation and never assemble or parse `href`.
- A missing link means the action is not available: hide or disable it.
- Still handle `409`: the state can change between the read and the call.
- HAL carries no HTTP method, so each relation's documentation must state it (here `POST`).
- Ignore relations you do not know, and expand `templated` links (RFC 6570) before requesting them.

## Test both the link and the guard

```python
# test_orders.py
# uv run --no-project --with 'fastapi[standard]' --with pytest pytest test_orders.py
from fastapi.testclient import TestClient

from orders import ORDERS, OrderStatus, app

client = TestClient(app)


def follow(resource: dict, rel: str, method: str = "GET"):
    return client.request(method, resource["_links"][rel]["href"])


def test_cancel_link_only_while_pending():
    ORDERS["1"] = OrderStatus.PENDING
    response = client.get("/api/orders/1")
    assert response.headers["content-type"] == "application/hal+json"
    order = response.json()

    cancelled = follow(order, "ex:cancel", "POST")
    assert cancelled.json()["status"] == "cancelled"
    assert set(cancelled.json()["_links"]) == {"self", "curies"}

    again = follow(order, "ex:cancel", "POST")  # stale link from the earlier read
    assert again.status_code == 409
    assert again.json()["details"][0]["code"] == "invalid_state"


def test_call_without_link_is_still_refused():
    ORDERS["2"] = OrderStatus.PAID
    assert "ex:cancel" not in client.get("/api/orders/2").json()["_links"]
    assert client.post("/api/orders/2/cancellations").status_code == 409
    assert ORDERS["2"] is OrderStatus.PAID


def test_schema_documents_hal():
    schema = client.get("/openapi.json").json()
    ok = schema["paths"]["/api/orders/{order_id}"]["get"]["responses"]["200"]
    assert "application/hal+json" in ok["content"]
    assert "_links" in schema["components"]["schemas"]["Order"]["properties"]
```

OpenAPI's `links` object describes relationships at design time; it does not add anything to responses and is not a substitute for the above.
