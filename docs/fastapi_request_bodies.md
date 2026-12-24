# FastAPI track, part 3: request bodies and response models

Parts 1 and 2 covered the app object, path parameters, query parameters and the
automatic 422. Part 3 is about the JSON body: how to declare it, how to
constrain it, and why the schema that comes back should not be the schema that
went in.

## Declaring a body

A Pydantic model is the body. FastAPI reads the JSON, validates it, and passes
an instance to the handler:

```python
class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3, max_length=80)
    description: str = Field(..., min_length=1, max_length=2000)
    priority: Priority = Field(Priority.medium)
    owner: str = Field(..., min_length=2, max_length=40, pattern=r"^[a-z0-9-]+$")
    tags: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("description must contain at least one non-space character")
        return cleaned
```

`Field` covers the mechanical constraints: length, numeric bounds, regex,
defaults, list length. A `field_validator` covers the ones that need code. The
description is the interesting case: `min_length=1` accepts a single space, so
"non-empty" has to mean "non-empty after trimming", and that is a validator.

`extra="forbid"` is a deliberate choice. By default Pydantic ignores unknown
fields, which means a client can send `internal_notes` and believe it was
stored. Forbidding extras turns that into a 422 instead of a silent no-op.

## The 422 is generated before the handler

For a blank description, the response is:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "description"],
      "msg": "Value error, description must contain at least one non-space character",
      "input": "   "
    }
  ]
}
```

`loc` says which part of the request failed (`body`, then the field), `type` is
the machine-readable reason, `msg` is for a human, and `input` is what the
client actually sent. No handler code ran, so no partial ticket was created.
The same mechanism produces `int_parsing` for `/tickets/abc`,
`greater_than_equal` for `limit=0`, and `enum` for `priority="high"` (the enum
values are capitalised on purpose).

## Input and output are different schemas

The stored record has more fields than the client should see:

```python
class Ticket(BaseModel):          # internal
    id: int
    title: str
    description: str
    priority: Priority
    owner: str
    tags: list[str]
    status: str
    created_at: datetime
    reporter_email: str = "api@local"
    internal_notes: str = ""

class TicketOut(BaseModel):       # public
    id: int
    title: str
    description: str
    priority: Priority
    owner: str
    tags: list[str]
    status: str
    created_at: datetime
```

The handler returns `TicketOut`, and the route declares
`response_model=TicketOut`. FastAPI validates the returned object against that
schema and serialises only its fields. `reporter_email` and `internal_notes`
are not filtered by a `del` statement or a `dict.pop`; they are not part of the
response schema at all.

## Why not return the input model?

The check question. Five reasons, in the order I care about them:

1. **Leakage.** The input model has no `reporter_email` or `internal_notes`, but
   the *stored* record does. If the handler returns the stored object and the
   response model is the input model, either the response is rejected for extra
   fields or, worse, a permissive config serialises them. A separate output
   schema makes the omission structural.
2. **The output has fields the input must not accept.** `id`, `status` and
   `created_at` are assigned by the server. If they are part of the input model,
   a client can try to set them; `extra="forbid"` on `TicketIn` rejects that.
3. **The contract is allowed to diverge.** Adding an internal column should not
   change the API. Adding a public field should be a deliberate schema change,
   reviewed as such.
4. **Responses are validated too.** `response_model` checks the handler's return
   value. A refactor that returns the wrong object fails in development instead
   of shipping a malformed payload.
5. **The generated docs are honest.** OpenAPI shows `TicketIn` and `TicketOut`
   as separate schemas, so a client author sees exactly what is accepted and
   what is returned.

There is a cost: two models to keep in sync. `TicketOut.from_ticket` is the one
place that maps between them, and the test suite asserts that the internal
fields are absent from the response. That is cheaper than auditing every
handler for a forgotten `pop`.

## Status codes and partial updates

`POST /tickets` declares `status_code=201`. The default would be 200, which
would say "here is the existing resource" rather than "here is the one I
created".

`PATCH /tickets/{id}` takes a model with every field optional and applies
`patch.model_dump(exclude_unset=True)`. That distinction matters: "not sent"
must leave the field alone, while "sent as null" could mean clear it. Without
`exclude_unset`, every omitted field becomes `None` and the update erases data.

## What is not here

No database, no authentication, no pagination beyond `limit`. The ticket store
is a module-level list, so restarting the process resets it. That is a
limitation of the exercise, not a design recommendation. The request-body rules
are the deliverable; the CRUD is scaffolding.
