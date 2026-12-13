"""Route supporting analysis by semantic similarity, independent of budget authorization."""

from __future__ import annotations

import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TASKS = {
    "funnel": "Why do clicks, starts, early engagement and gross orders disagree with the final qualifying results?",
    "market": "Which breakdown matters? Compare delivery-level results within each approved market, region and device.",
    "clearance": "Which creative can ship under the signed placement review? What exactly should stay visible?",
    "audit": "How much room remains before the audited service rate violates the limit?",
    "experiment": "What does the A/B comparison support? Which change should we test next?",
    "timing": "Can we commit the remaining budget by the deadline or must we wait for results to settle?",
    "value": "Which reservation maximizes net contribution after offer credits and media cost?",
}
FILES = {
    "intent.onnx": (
        "onnx/model_quantized.onnx",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ),
}


def verified(name: str, manifest: dict = FILES, repo: str = "Xenova/all-MiniLM-L6-v2") -> str:
    root = Path(os.getenv("CAMPAIGN_MODELS", Path.home() / ".cache/campaignledger"))
    root.mkdir(exist_ok=True, parents=True)
    path = root / name
    remote, digest = manifest[name]
    if not path.is_file():
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            tmp = Path(f.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "240",
                    "-o",
                    str(tmp),
                    "https://huggingface.co/" + repo + "/resolve/main/" + remote,
                ],
                check=True,
            )
            if sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError("Unexpected model download: " + name)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Model checksum mismatch: " + name)
    return str(path)


def routes(requests: list, snapshots: list) -> tuple:
    tokenizer = Tokenizer.from_file(verified("tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(verified("intent.onnx"), options, providers=["CPUExecutionProvider"])
    texts = list(TASKS.values()) + [r["question"] for r in requests]
    question_end = len(texts)
    # Rank distinct peer creatives using actual brief text, not ad identifiers.
    peer_rows = {}
    indexes = {}

    def position(text: str) -> int:
        if text not in indexes:
            indexes[text] = len(texts)
            texts.append(text)
        return indexes[text]

    for i, (r, ev) in enumerate(zip(requests, snapshots, strict=True)):
        peers = {
            c["ad_id"]: position(c["ad"]["ad_copy"] or c["ad"]["brand"])
            for c in ev["candidates"]
            if c["ad"]["ad_source"] == "peer"
        }
        if peers:
            goal = ev["brief"].split("## Budget")[0]
            peer_rows[i] = (position(goal + " " + r["question"]), peers)
    vectors, counts = [], []
    for i in range(0, len(texts), 16):
        items = tokenizer.encode_batch(texts[i : i + 16])
        mask = np.array([t.attention_mask for t in items], dtype=np.int64)
        counts.extend(mask.sum(1).tolist())
        hidden = session.run(
            None,
            {
                "input_ids": np.array([t.ids for t in items], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            },
        )[0]
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    matrix = np.vstack(vectors)
    scores = matrix[len(TASKS) : question_end] @ matrix[: len(TASKS)].T
    routes = [
        dict(tokens=n, ranking={list(TASKS)[j]: round(float(row[j]), 5) for j in np.argsort(-row)})
        for row, n in zip(scores, counts[len(TASKS) : question_end], strict=True)
    ]
    for i, (query, peers) in peer_rows.items():
        ranks = {aid: round(float(matrix[query] @ matrix[j]), 6) for aid, j in peers.items()}
        routes[i]["peer_similarity"] = ranks
        routes[i]["peer_source"] = max(ranks, key=ranks.get)
    return routes, len(vectors), sum(counts)


def explain(r: dict, ev: dict, route: dict, allocations: list, comparisons: Any) -> str:
    cs = [c for c in ev["candidates"] if c["eligible"]]
    paid = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    chosen = [c for c in cs if (c["ad_id"], c["scope_id"]) in paid]
    options = {}
    if any(d["funnel"] for c in cs for d in c["deliveries"]):
        lines = []
        for c in cs:
            ds = c["deliveries"]
            funnel = [f"{x['count']} {x['event'].replace('_', ' ')}" for d in ds for x in d["funnel"]]
            final = c["count"] if c["count"] is not None else c["primary"]["status"]
            lines.append(
                f"{c['ad_id']} at {c['scope_id']}: {sum(d['clicks'] for d in ds)} clicks, "
                + ", ".join(funnel + [f"{final} qualifying"])
            )
        options["funnel"] = ". ".join(lines) + ". Only the qualifying event earns credit."
    if any(c["placement_review"] for c in cs):
        options["clearance"] = " ".join(
            c["ad_id"] + " — " + c["creative_reason"].split(" · ")[0].rstrip(". ") + "." for c in cs
        )
    if len({c["scope_id"] for c in cs}) > 1:
        options["market"] = (
            "Compare within scope before pooling. "
            + ". ".join(
                f"{c['scope_id']} {c['ad_id']} had {c['count']} qualifying on USD {c['spend']:g}"
                for c in cs
                if c["count"] is not None
            )
            + "."
        )
    if chosen:
        c = chosen[0]
        s = c["secondary"]
        if s["status"] == "confirmed" and s["denominator"]:
            delta = (s["limit"] * s["denominator"] / 100 - s["numerator"]) * (
                1 if s["operator"] == "<=" else -1
            )
            options["audit"] = (
                f"At {c['scope_id']}, {c['ad_id']} clears the limit by "
                f"{abs(s['value'] - s['limit']):.2f} percentage points "
                f"({s['numerator']}/{s['denominator']}, room for {int(delta + 1e-8)} adverse "
                "reclassifications at fixed denominator)."
            )
    for t in comparisons:
        if t["status"] == "proposed":
            options["experiment"] = t.get(
                "feasibility", "Test separately after approval: " + t["varied"][0] + "."
            )
        else:
            options["experiment"] = (
                "Use the measured contrast only for the audience and versions tested."
            )
    if r["objective"] == "net_value":
        options["value"] = " ".join(
            f"{c['ad_id']} {c['primary']['status']} net USD {c['primary']['value']:.2f}."
            for c in cs
            if c["primary"]["value"] is not None
        )
    dates = sorted(
        {
            x["settles_on"]
            for c in cs
            for d in c["deliveries"]
            for x in (d["outcome"], d["secondary"])
            if x and (x["settles_on"] or "") > r["as_of"]
        }
    )
    if dates:
        options["timing"] = (
            f"Next settlement {dates[0]} against the {r['decision_deadline']} deadline. Recheck before releasing held funds."
        )
    required = ["clearance"] if "clearance" in options else []
    if "asks why" in r["question"] and "funnel" in options:
        required.append("funnel")
    selected = next((k for k in route["ranking"] if options.get(k)), None)
    route["diagnostics"] = list(dict.fromkeys(required + ([selected] if selected else [])))
    return " ".join(options[k] for k in route["diagnostics"])


def contrast(r: dict, ev: dict, allocations: list) -> str:
    """Explain the closest within-placement alternative in units a buyer can verify."""
    if not allocations or r["objective"] != "cost_per_outcome":
        return ""
    selected = allocations[0]
    scope = selected["scope"]["scope_id"]
    candidates = [
        c
        for c in ev["candidates"]
        if c["eligible"]
        and c["scope_id"] == scope
        and c["primary"]["status"] == "confirmed"
        and c["primary"]["value"] is not None
    ]
    base = next((c for c in candidates if c["ad_id"] == selected["ad_variant_id"]), None)
    if base is None:
        return ""
    other = min(
        (c for c in candidates if c is not base), key=lambda c: c["primary"]["value"], default=None
    )
    if other is None:
        return ""
    a, b = base["primary"]["value"], other["primary"]["value"]
    unit = r["success_event"].replace("_", " ")
    market = base["scope"]["region"]
    if abs(b - a) < 0.005:
        return f"In {market}, {base['ad_id']} and {other['ad_id']} tie to the cent per {unit}."
    if b < a:
        return f"In {market}, {other['ad_id']} costs USD {a - b:.2f} less per {unit}, but lacks rollout clearance."
    return f"In {market}, {base['ad_id']} costs USD {b - a:.2f} less per {unit} than {other['ad_id']}."
