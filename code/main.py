"""CampaignLedger batch API. Run from the directory containing dataset/."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import agent
import creative
import evidence
import intent
import vision
from solver import cents

ROOT = Path(__file__).resolve().parent
FIELDS = "case_id allocations_json unallocated_budget_usd decision_metrics_json creative_recommendations_json comparisons_json evidence_refs_json rationale".split()


def encode(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def plan(r: dict, data: Path, route: dict, ev: dict) -> tuple:
    ev["peer_source"] = route.get("peer_source")
    allocations, reason, recs, media_refs, media, tests, test_refs, note, policy = agent.run(
        r, data, ev
    )
    additional = intent.explain(r, ev, route, allocations, tests)
    benchmark = evidence.benchmark(r, ev)
    lead = intent.contrast(r, ev, allocations)
    if lead:
        reason = lead + " " + reason
    refs = {}
    for item in ev["refs"] + media_refs + test_refs:
        lines = refs.setdefault(item["source_id"], [])
        if item["detail"] not in lines:
            lines.append(item["detail"])
    metrics, records = [], []
    for c in ev["candidates"]:
        if c["eligible"] or (
            c["ad"]["ad_source"] == "campaign" and any(d["tests"] for d in c["deliveries"])
        ):
            metrics.append(
                dict(
                    ad_variant_id=c["ad_id"],
                    scope=dict(scope_id=c["scope_id"]),
                    primary=c["primary"],
                    secondary=c["secondary"],
                )
            )
        for d in c["deliveries"]:
            records.append(
                dict(
                    delivery=d["delivery_id"],
                    ad=c["ad_id"],
                    scope=c["scope_id"],
                    limits=[l["limit_id"] for l in c["limits"]],
                    reports=[
                        x["report_id"]
                        for x in d["funnel"] + [d["outcome"], d["secondary"], d["live_mode"]]
                        if x
                    ],
                    segments=[s["segment_report_id"] for s in d["segments"]],
                    arms=[(t["comparison_id"], t["arm_id"]) for t in d["tests"]],
                )
            )
    left = (cents(r["budget_usd"]) - sum(cents(x["allocation_usd"]) for x in allocations)) / 100
    row = dict(
        case_id=r["case_id"],
        allocations_json=encode(allocations),
        unallocated_budget_usd=f"{left:.2f}",
        decision_metrics_json=encode(metrics),
        creative_recommendations_json=encode(recs),
        comparisons_json=encode(tests),
        evidence_refs_json=encode([dict(source_id=k, detail=" ".join(v)) for k, v in refs.items()]),
        rationale=" ".join((reason + " " + additional + " " + benchmark + " " + note).split()),
    )
    trace = dict(
        case_id=r["case_id"],
        as_of=r["as_of"],
        semantic_route=route,
        policy=policy,
        brief=dict(
            campaign=r["campaign_id"],
            title=ev["brief"].splitlines()[0],
            sha256=hashlib.sha256(ev["brief"].encode()).hexdigest(),
        ),
        retrieve=records,
        screen=media,
        metrics=metrics,
        solve=allocations,
        unallocated=left,
        compare=tests,
        benchmark=benchmark,
        rationale=row["rationale"],
    )
    return row, trace


def run(data: Path, sample: bool = False) -> None:
    prefix = "sample_" if sample else ""
    out = Path(prefix + "output.csv")
    folder = Path("sample_eval") if sample else ROOT / "evaluation"
    folder.mkdir(exist_ok=True)
    with (data / (prefix + "marketing_requests.csv")).open(encoding="utf-8-sig", newline="") as f:
        requests = list(csv.DictReader(f))
    snapshots = [agent.prepare(r, data) for r in requests]
    routes, calls, tokens = intent.routes(requests, snapshots)
    creative.inspect.cache_clear()
    vision.words.cache_clear()
    vision.usage["tokens"] = 0
    logs = []
    with (
        out.with_suffix(".tmp").open("w", encoding="utf8", newline="") as f,
        (folder / "traces.tmp").open("w", encoding="utf8") as t,
    ):
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r, route, ev in zip(requests, routes, snapshots, strict=True):
            row, trace = plan(r, data, route, ev)
            logs.append(trace["policy"])
            logs.extend(trace["policy"].get("treatments", []))
            writer.writerow(row)
            t.write(encode(trace) + "\n")
    out.with_suffix(".tmp").replace(out)
    (folder / "traces.tmp").replace(folder / "traces.jsonl")
    n = len(requests)
    ocr = creative.model_calls()
    vlm_calls = ocr + vision.words.cache_info().misses
    vlm_tokens = vision.usage["tokens"]
    llm_tokens = sum(l.get("inputs", 0) for l in logs)
    generated = sum(l.get("outputs", 0) for l in logs)
    cached = sum(bool(l.get("cached")) for l in logs)
    failed = sum(bool(l.get("fallback")) for l in logs)
    report = f"""# Usage for {n} requests

|Local provider and model|Calls|Input tokens|Output tokens|Estimated API cost|
|---|---:|---:|---:|---:|
|Xenova / all-MiniLM-L6-v2 quantized ONNX|{calls}|{tokens}|0|USD 0|
|Xenova / CLIP ViT-B/32 ONNX (image and text towers)|{vlm_calls}|{vlm_tokens}|0|USD 0|
|Tesseract / eng LSTM|{ocr}|0|0|USD 0|
|SmolLM2-135M-Instruct ONNX|{generated}|{llm_tokens}|{generated}|USD 0|
|Total|{calls + ocr + vlm_calls + generated}|{tokens + vlm_tokens + llm_tokens}|{generated}|USD 0|

Policy cache hits {cached}, fallbacks {failed}. One constrained action token per generation.
Total {tokens + vlm_tokens + llm_tokens + generated} tokens, {(tokens + vlm_tokens + llm_tokens + generated) / n:.3f} tokens per request. Estimated API cost per request USD 0.
CLIP encoded {ocr} images or crops and {vlm_calls - ocr} text queries. CLIP counts actual tokenizer IDs including special tokens, excluding image patches.
Counted nonpadding wordpieces including special tokens, diagnostic prompts, peer copy and brief queries.
Embeddings return vectors. OCR consumes pixels and returns characters, with no token billing.
Local CPU, installation and development time are excluded. No hosted generation calls.

CSV SHA-256 {hashlib.sha256(out.read_bytes()).hexdigest()}
"""
    (folder / "usage_report.md").write_text(report, encoding="utf8")
    print(f"Generated {n} plans, {calls} encoder batches and {ocr} OCR calls.", flush=True)
    from evaluation.main import evaluate

    evaluate(data, out, folder, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    run(args.data, args.sample)
