"""Hit a running API and record exactly what came back.

    python scripts/serve.py --port 8017 &
    python scripts/api_smoke.py --base http://127.0.0.1:8017

The point is the request bodies: one valid ticket, one blank description, one
bad enum, one unknown field.  The 422 bodies are recorded unedited.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

VALID_TICKET = {
    "title": "Attention scores saturate at layer 1",
    "description": "Softmax logits reach 30 before scaling. Check d_head and the mask value.",
    "priority": "High",
    "owner": "ml-platform",
    "tags": ["attention", "numerics"],
}

CASES = [
    ("health", "GET", "/health", None, None),
    ("model info", "GET", "/model/info", None, None),
    ("generate", "POST", "/generate", None, {"prompt": "The Time Traveller ", "n_tokens": 60, "temperature": 0.7, "seed": 5}),
    ("generate: temperature out of bounds", "POST", "/generate", None, {"prompt": "The ", "temperature": 3.0}),
    ("attention matrix", "POST", "/attention", None, {"text": "The Time Traveller ", "layer": 0, "head": 1}),
    ("attention: head does not exist", "POST", "/attention", None, {"text": "The Time ", "layer": 0, "head": 9}),
    ("ticket: valid body", "POST", "/tickets", None, VALID_TICKET),
    ("ticket: blank description", "POST", "/tickets", None, {**VALID_TICKET, "description": "   "}),
    ("ticket: bad priority", "POST", "/tickets", None, {**VALID_TICKET, "priority": "high"}),
    ("ticket: unknown field", "POST", "/tickets", None, {**VALID_TICKET, "internal_notes": "trying to set this"}),
    ("tickets filtered", "GET", "/tickets", {"priority": "High", "limit": 3}, None),
    ("ticket by id", "GET", "/tickets/1", None, None),
    ("ticket: unknown id", "GET", "/tickets/9999", None, None),
    ("ticket: partial update", "PATCH", "/tickets/2", None, {"status": "done"}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8017")
    ap.add_argument("--out", default=str(ROOT / "results" / "api_smoke.log"))
    args = ap.parse_args()

    lines: list[str] = [f"API smoke test against {args.base}", ""]
    with httpx.Client(base_url=args.base, timeout=30.0) as client:
        for name, method, path, params, payload in CASES:
            response = client.request(method, path, params=params, json=payload)
            lines.append(f"### {name}")
            lines.append(f"{method} {path}" + (f"  params={json.dumps(params)}" if params else ""))
            if payload:
                lines.append(f"body: {json.dumps(payload)}")
            lines.append(f"-> {response.status_code} {response.reason_phrase}")
            try:
                lines.append(json.dumps(response.json(), indent=2, ensure_ascii=False))
            except ValueError:
                lines.append(response.text)
            lines.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(CASES)} requests)")


if __name__ == "__main__":
    main()
