"""FastAPI track, part 3 of 16: request bodies and response models.

Two things share this file:

* the model endpoints (``/generate``, ``/attention``, ``/model/info``), which
  exist so the attention work can be poked at over HTTP;
* the ticket resource, which is the exercise.  ``POST /tickets`` takes a
  ``TicketIn`` body with field constraints, stores an internal record, and
  returns a ``TicketOut``.  The two schemas are deliberately different.

The check question -- why not return the input model? -- is answered in
``docs/fastapi_request_bodies.md``.  The short version is in the code: the
stored ticket has ``reporter_email`` and ``internal_notes``, and neither belongs
in a response.  ``response_model=TicketOut`` makes that omission structural
rather than a habit of whoever wrote the handler last.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Path as PathParam, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import data
from .nn import count_params
from .sampling import generate
from .train import load_run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ROOT / "models"
FALLBACK_STEM = "lm_transformer_d64_L2_seed0"


class Priority(str, Enum):
    low = "Low"
    medium = "Medium"
    high = "High"
    critical = "Critical"


# ---------------------------------------------------------------------------
# Ticket schemas: input, internal record, output.
# ---------------------------------------------------------------------------
class TicketIn(BaseModel):
    """What a client is allowed to send.

    Constraints are part of the contract, not documentation: ``min_length`` on
    the title, a non-blank description (checked after stripping), an enum for
    priority, and a slug pattern for owner.  FastAPI turns every violation into
    a 422 before the handler runs.
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3, max_length=80, examples=["Attention mask ignores padding"])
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

    @field_validator("title")
    @classmethod
    def title_strip(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("title must be at least 3 characters after trimming")
        return cleaned


class Ticket(BaseModel):
    """The internal record. Never returned directly."""

    model_config = ConfigDict(extra="forbid")

    id: int
    title: str
    description: str
    priority: Priority
    owner: str
    tags: list[str] = Field(default_factory=list)
    status: str = "open"
    created_at: datetime
    reporter_email: str = "api@local"
    internal_notes: str = ""


class TicketOut(BaseModel):
    """What a client receives.

    No ``reporter_email``, no ``internal_notes``.  If the internal model grows a
    field tomorrow, this schema does not leak it by default.
    """

    id: int
    title: str
    description: str
    priority: Priority
    owner: str
    tags: list[str]
    status: str
    created_at: datetime

    @classmethod
    def from_ticket(cls, ticket: Ticket) -> "TicketOut":
        return cls(**ticket.model_dump(include=set(cls.model_fields)))


class TicketPatch(BaseModel):
    """A body with every field optional; used by ``PATCH /tickets/{id}``."""

    status: str | None = Field(None, pattern=r"^(open|investigating|blocked|done)$")
    priority: Priority | None = None
    owner: str | None = Field(None, min_length=2, max_length=40, pattern=r"^[a-z0-9-]+$")
    description: str | None = Field(None, min_length=1, max_length=2000)

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("description must contain at least one non-space character")
        return cleaned


def _seed_tickets() -> list[Ticket]:
    now = datetime.now(timezone.utc)
    rows = [
        (1, "Causal mask leaks one position", "The upper-triangular mask starts at k=0 instead of k=1, so token t sees itself and t+1.", Priority.critical, "ml-platform", ["attention", "masking"], "investigating"),
        (2, "Attention entropy collapses in layer 0", "Head 2 puts 0.98 of its mass on the previous token. Looks like a copy head, but it is untrained.", Priority.high, "research", ["attention"], "open"),
        (3, "Position table is one row short", "Block is 64 but the position embedding has 63 rows; the last window crashes.", Priority.critical, "ml-platform", ["shapes"], "done"),
        (4, "Add response_model to every endpoint", "Ticket objects currently expose internal_notes. Split the schemas.", Priority.high, "docs", ["fastapi", "pydantic"], "open"),
        (5, "Bits-per-character is not perplexity", "Reports mix the two units in one table. Pick bpc for comparisons.", Priority.low, "docs", ["metrics"], "done"),
    ]
    return [
        Ticket(
            id=i,
            title=t,
            description=d,
            priority=p,
            owner=o,
            tags=tags,
            status=s,
            created_at=now,
            reporter_email=f"{o}@example.com",
            internal_notes="seeded at startup",
        )
        for i, t, d, p, o, tags, s in rows
    ]


TICKETS: list[Ticket] = _seed_tickets()


# ---------------------------------------------------------------------------
# Model schemas.
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=64, examples=["The Time Traveller "])
    n_tokens: int = Field(80, ge=1, le=300, description="Characters to sample after the prompt.")
    temperature: float = Field(0.8, gt=0.0, le=2.0, description="1.0 is the model's own distribution.")
    top_k: int | None = Field(None, ge=1, le=64, description="Keep only the k most likely characters.")
    seed: int = Field(0, ge=0, le=2**31 - 1)


class GenerateResponse(BaseModel):
    prompt: str
    text: str
    n_tokens: int
    temperature: float
    top_k: int | None
    seed: int


class AttentionRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=48, examples=["The Time Traveller "])
    layer: int = Field(0, ge=0, le=7)
    head: int = Field(0, ge=0, le=7)


class AttentionResponse(BaseModel):
    text: str
    tokens: list[str]
    layer: int
    head: int
    shape: list[int]
    entropy: float
    weights: list[list[float]]


class ModelInfo(BaseModel):
    checkpoint: str
    arch: str
    d_model: int
    n_heads: int
    n_layers: int
    params: int
    block: int
    vocab_size: int
    val_bpc: float | None
    test_bpc: float | None


def pick_best_checkpoint(models_dir: Path) -> str:
    """Lowest validation bpc in results/lm_summary.csv, else a fixed fallback.

    ``lm_runs.csv`` is per epoch and has no ``val_bpc`` column; the summary is
    the one-row-per-checkpoint file. Choosing on validation and not test keeps
    the test split out of model selection.
    """
    summary_csv = ROOT / "results" / "lm_summary.csv"
    if summary_csv.exists():
        with summary_csv.open() as f:
            rows = list(csv.DictReader(f))
        if rows and "val_bpc" in rows[0]:
            best = min(rows, key=lambda r: float(r["val_bpc"]))
            return best["stem"]
    return FALLBACK_STEM


@lru_cache(maxsize=4)
def load_bundle(models_dir: str, stem: str):
    model, meta = load_run(Path(models_dir) / stem)
    vocab = data.load_vocab(Path(models_dir) / "vocab.json")
    return model, meta, vocab


class ModelBundle:
    """Lazily loaded checkpoint so /health works with no model on disk."""

    def __init__(self, models_dir: Path, stem: str) -> None:
        self.models_dir = models_dir
        self.stem = stem

    def get(self):
        try:
            return load_bundle(str(self.models_dir), self.stem)
        except FileNotFoundError as exc:  # pragma: no cover - depends on local files
            raise HTTPException(
                status_code=503,
                detail=f"checkpoint {self.stem!r} is not available; run scripts/train_lm.py first",
            ) from exc


def create_app(models_dir: str | Path | None = None, model_stem: str | None = None) -> FastAPI:
    directory = Path(models_dir or os.environ.get("ATTN_LAB_MODELS", DEFAULT_MODELS_DIR))
    stem = model_stem or os.environ.get("ATTN_LAB_MODEL") or pick_best_checkpoint(directory)
    bundle = ModelBundle(directory, stem)

    app = FastAPI(
        title="Day 17 attention lab",
        version="0.3.0",
        description=(
            "A hand-written character Transformer served over HTTP, plus the "
            "Day-17 request-body exercise. POST /tickets validates a TicketIn "
            "body and returns a narrower TicketOut schema."
        ),
    )

    @app.get("/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/model/info", response_model=ModelInfo, tags=["model"])
    def model_info() -> ModelInfo:
        model, meta, vocab = bundle.get()
        cfg = meta["config"]
        return ModelInfo(
            checkpoint=bundle.stem,
            arch=cfg["arch"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            params=count_params(model.params()),
            block=int(cfg["block"]),
            vocab_size=vocab.size,
            val_bpc=float(meta["val"]["bpc"]) if meta.get("val") else None,
            test_bpc=float(meta["test"]["bpc"]) if meta.get("test") else None,
        )

    @app.post("/generate", response_model=GenerateResponse, tags=["model"])
    def generate_text(req: GenerateRequest) -> GenerateResponse:
        model, _, vocab = bundle.get()
        text = generate(
            model,
            vocab,
            prompt=req.prompt,
            n_tokens=req.n_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )
        return GenerateResponse(**req.model_dump(), text=text)

    @app.post("/attention", response_model=AttentionResponse, tags=["model"])
    def attention(req: AttentionRequest) -> AttentionResponse:
        """Return one head's attention matrix for a short prompt.

        ``layer`` and ``head`` are checked against the checkpoint's config after
        Pydantic has checked their type and coarse bounds.  A value that is a
        valid integer but too large for this model is a 404, not a 422: the
        request was well formed, the resource does not exist.
        """
        model, meta, vocab = bundle.get()
        cfg = meta["config"]
        if req.layer >= cfg["n_layers"]:
            raise HTTPException(404, f"layer {req.layer} does not exist (model has {cfg['n_layers']})")
        if req.head >= cfg["n_heads"]:
            raise HTTPException(404, f"head {req.head} does not exist (model has {cfg['n_heads']})")
        ids = vocab.encode(req.text)[: model.block][None, :]
        weights = model.attention_weights(ids, layer=req.layer, causal=True)[0, req.head]
        tokens = [vocab.itos[int(i)] for i in ids[0]]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = float(-(np.clip(weights, 1e-12, 1) * np.log(np.clip(weights, 1e-12, 1))).sum(-1).mean())
        return AttentionResponse(
            text=req.text[: len(tokens)],
            tokens=tokens,
            layer=req.layer,
            head=req.head,
            shape=list(weights.shape),
            entropy=ent,
            weights=weights.tolist(),
        )

    # -- tickets: the request-body exercise --------------------------------
    @app.post("/tickets", response_model=TicketOut, status_code=201, tags=["tickets"])
    def create_ticket(ticket_in: TicketIn) -> TicketOut:
        """Create a ticket from a validated JSON body.

        The response is ``TicketOut``; ``reporter_email`` and ``internal_notes``
        exist on the stored record and are not part of the schema that goes
        back over the wire.
        """
        new_id = max((t.id for t in TICKETS), default=0) + 1
        ticket = Ticket(
            id=new_id,
            created_at=datetime.now(timezone.utc),
            status="open",
            reporter_email="api@local",
            internal_notes="created via POST /tickets",
            **ticket_in.model_dump(),
        )
        TICKETS.append(ticket)
        return TicketOut.from_ticket(ticket)

    @app.get("/tickets", response_model=list[TicketOut], tags=["tickets"])
    def list_tickets(
        priority: Priority | None = Query(None, description="Exact priority match; omitted returns all."),
        limit: int = Query(10, ge=1, le=100),
    ) -> list[TicketOut]:
        rows = [t for t in TICKETS if priority is None or t.priority == priority]
        return [TicketOut.from_ticket(t) for t in rows[:limit]]

    @app.get("/tickets/{ticket_id}", response_model=TicketOut, tags=["tickets"])
    def get_ticket(ticket_id: int = PathParam(..., ge=1)) -> TicketOut:
        for ticket in TICKETS:
            if ticket.id == ticket_id:
                return TicketOut.from_ticket(ticket)
        raise HTTPException(404, f"ticket {ticket_id} not found")

    @app.patch("/tickets/{ticket_id}", response_model=TicketOut, tags=["tickets"])
    def patch_ticket(ticket_id: int, patch: TicketPatch) -> TicketOut:
        """Partial update; ``exclude_unset`` is what makes "not sent" different
        from "sent as null"."""
        for i, ticket in enumerate(TICKETS):
            if ticket.id == ticket_id:
                updated = ticket.model_copy(update=patch.model_dump(exclude_unset=True))
                TICKETS[i] = updated
                return TicketOut.from_ticket(updated)
        raise HTTPException(404, f"ticket {ticket_id} not found")

    return app


app = create_app()
