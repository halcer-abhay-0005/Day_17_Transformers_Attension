"""Task C: inspect a real pretrained Transformer and record what it is.

    python scripts/inspect_pretrained.py                # gpt2 (124M, ~500 MB)
    python scripts/inspect_pretrained.py --model sshleifer/tiny-gpt2

This is the one script that needs torch/transformers (see
``requirements-pretrained.txt``).  It records the model and tokenizer config,
tokenises a sentence, reads the next-token distribution, generates two
continuations, and saves one attention map so the numbers in the model card can
be checked against a picture.

The downloaded weights live in the Hugging Face cache, not in this repository.
The JSON/markdown outputs are committed, so the report is readable offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

PROMPT = "The Time Traveller was a man of science."


def attention_stats(weights) -> dict:
    import numpy as np

    w = weights.detach().cpu().numpy().astype(np.float64)
    t = w.shape[-1]
    w = np.clip(w, 1e-12, 1.0)
    ent = float(-(w * np.log(w)).sum(-1).mean())
    return {
        "shape": list(weights.shape),
        "entropy_nats": ent,
        "entropy_max": float(np.log(t)),
        "max_weight": float(w.max(axis=-1).mean()),
        "self_weight": float(np.diagonal(w, axis1=-2, axis2=-1).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    try:
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        print("torch/transformers are not installed. Run:", file=sys.stderr)
        print("  .venv/bin/python -m pip install -r requirements-pretrained.txt", file=sys.stderr)
        raise SystemExit(2) from exc

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    params = int(sum(p.numel() for p in model.parameters()))

    def cfg(*names, default=None):
        for name in names:
            if hasattr(config, name):
                return getattr(config, name)
        return default

    n_layer = cfg("n_layer", "num_hidden_layers")
    n_head = cfg("n_head", "num_attention_heads")
    n_embd = cfg("n_embd", "hidden_size")
    n_pos = cfg("n_positions", "max_position_embeddings")
    activation = cfg("activation_function", "hidden_act")
    norm_eps = cfg("layer_norm_epsilon", "rms_norm_eps")
    n_kv = cfg("num_key_value_heads", default=n_head)
    rope_params = cfg("rope_parameters", default=None)
    rope_theta = cfg("rope_theta", default=None)
    if isinstance(rope_params, dict):
        rope_theta = rope_params.get("rope_theta", rope_theta)
    token_ids = tokenizer(PROMPT, return_tensors="pt")
    pieces_raw = tokenizer.convert_ids_to_tokens(token_ids["input_ids"][0].tolist())
    pieces = [tokenizer.decode([int(i)]) for i in token_ids["input_ids"][0].tolist()]
    n_tokens = int(token_ids["input_ids"].shape[1])

    with torch.no_grad():
        outputs = model(**token_ids, output_attentions=True)
        logits = outputs.logits[0, -1]
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, 8)
        top_rows = [
            {
                "token": tokenizer.decode([int(i)]),
                "raw_token": tokenizer.convert_ids_to_tokens(int(i)),
                "id": int(i),
                "probability": float(p),
            }
            for p, i in zip(top.values, top.indices)
        ]

    torch.manual_seed(0)
    with torch.no_grad():
        greedy = model.generate(
            **token_ids, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        sampled = model.generate(
            **token_ids,
            max_new_tokens=40,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    attentions = outputs.attentions  # tuple: (layers) x (batch, heads, Tq, Tk)
    layer0 = attentions[0][0]
    stats = [attention_stats(layer0[h]) for h in range(layer0.shape[0])]

    # One attention map, layer 0 head 0.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = layer0[0].detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
    im = ax.imshow(w, cmap="Blues")
    labels = [p.replace(" ", "·").replace("\n", "\\n") or "∅" for p in pieces]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_title(f"{args.model}: layer 0, head 0\nentropy {stats[0]['entropy_nats']:.2f} nats", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "pretrained_attention.png")
    plt.close(fig)

    payload = {
        "model_id": args.model,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float32",
        "parameters": params,
        "approximate_weight_mb_float32": round(params * 4 / 1e6, 1),
        "config": {
            "architectures": config.architectures,
            "model_type": config.model_type,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "n_positions": n_pos,
            "vocab_size": config.vocab_size,
            "activation_function": activation,
            "layer_norm_epsilon": norm_eps,
            "num_key_value_heads": n_kv,
            "rope_theta": rope_theta,
            "tie_word_embeddings": config.tie_word_embeddings,
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "vocab_size": tokenizer.vocab_size,
            "model_max_length": tokenizer.model_max_length,
            "special_tokens": {
                "bos": tokenizer.bos_token,
                "eos": tokenizer.eos_token,
                "pad": tokenizer.pad_token,
                "unk": tokenizer.unk_token,
            },
            "prompt": PROMPT,
            "token_count": n_tokens,
            "char_count": len(PROMPT),
            "pieces": pieces,
            "pieces_raw": pieces_raw,
            "ids": [int(i) for i in token_ids["input_ids"][0].tolist()],
        },
        "next_token_top8": top_rows,
        "attention": {
            "layers": len(attentions),
            "heads": int(layer0.shape[0]),
            "layer0_heads": stats,
        },
        "generation": {
            "greedy": tokenizer.decode(greedy[0], skip_special_tokens=True),
            "sampled_t0.7_topp0.9": tokenizer.decode(sampled[0], skip_special_tokens=True),
        },
    }
    (out_dir / "pretrained_inference.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        f"# Pretrained model inspection: `{args.model}`",
        "",
        "Recorded by `scripts/inspect_pretrained.py`. Values are read from the",
        "loaded config and tokenizer, not from memory.",
        "",
        "## Model",
        "",
        "| field | value |",
        "|---|---|",
        f"| architecture | `{config.architectures}` |",
        f"| layers / heads / width | {n_layer} / {n_head} / {n_embd} |",
        f"| context window | {n_pos} positions |",
        f"| vocabulary | {config.vocab_size} tokens |",
        f"| activation | {activation} |",
        f"| norm eps | {norm_eps} |",
        f"| key/value heads | {n_kv} |",
        f"| RoPE theta | {rope_theta} |",
        f"| tied embeddings | {config.tie_word_embeddings} |",
        f"| parameters | {params:,} |",
        f"| float32 weight size | ~{params*4/1e6:.0f} MB |",
        f"| transformers / torch | {transformers.__version__} / {torch.__version__} |",
        "",
        "## Tokenizer",
        "",
        f"`{type(tokenizer).__name__}`, vocabulary {tokenizer.vocab_size}, "
        f"max length {tokenizer.model_max_length if tokenizer.model_max_length < 10**9 else 'unbounded'}. "
        f"BOS `{tokenizer.bos_token}`, EOS `{tokenizer.eos_token}`, PAD `{tokenizer.pad_token}`.",
        "",
        f"`{PROMPT!r}` is **{n_tokens} tokens** ({len(PROMPT)} characters):",
        "",
        "| id | piece |",
        "|---|---|",
    ]
    for i, p in zip(payload["tokenizer"]["ids"], pieces):
        display = p.replace("\n", "\\n") or "∅"
        lines.append(f"| {i} | `{display}` |")
    lines += [
        "",
        "The character model on this corpus has a 64-token vocabulary and needs one",
        "token per character. This tokenizer needs "
        f"{n_tokens} tokens for the same string and",
        "has tens of thousands of them; that trade is the whole reason a subword model",
        "can be small and still cover arbitrary text.",
        "",
        "## Next-token distribution",
        "",
        f"Prompt `{PROMPT!r}`, top 8 by probability:",
        "",
        "| token | id | probability |",
        "|---|---|---|",
    ]
    for row in top_rows:
        display = row["token"].replace("\n", "\\n") or "∅"
        lines.append(f"| `{display}` | {row['id']} | {row['probability']:.4f} |")
    lines += [
        "",
        "## Attention, layer 0",
        "",
        "| head | entropy (nats) | max weight | self weight |",
        "|---|---|---|---|",
    ]
    for h, s in enumerate(stats):
        lines.append(
            f"| {h} | {s['entropy_nats']:.2f} | {s['max_weight']:.3f} | {s['self_weight']:.3f} |"
        )
    lines += [
        "",
        f"Maximum possible entropy over {n_tokens} keys is {stats[0]['entropy_max']:.2f} nats.",
        "Layer 0 heads are mostly local; the induction-like heads that copy from",
        "earlier occurrences live in later layers and are not what this figure shows.",
        "",
        "![attention](../results/pretrained_attention.png)",
        "",
        "## Generation",
        "",
        "Greedy:",
        "",
        "```text",
        payload["generation"]["greedy"],
        "```",
        "",
        "Sampled (temperature 0.7, top-p 0.9, seed 0):",
        "",
        "```text",
        payload["generation"]["sampled_t0.7_topp0.9"],
        "```",
        "",
        "These are recorded to show the pipeline works. Two continuations are not an",
        "evaluation of a 135M-parameter model, and nothing here is used to rank it.",
        "",
    ]
    (out_dir / "pretrained_inference.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir/'pretrained_inference.json'}, .md, pretrained_attention.png")
    print(f"parameters {params:,}; prompt {n_tokens} tokens; layer0 head0 entropy {stats[0]['entropy_nats']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
