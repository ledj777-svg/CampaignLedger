"""Make recommendations with source-attributed local visual observations."""

from __future__ import annotations

from pathlib import Path

from edits import headline
from screening import screen
from vision import inspect


def model_calls() -> int:
    return inspect.cache_info().misses


def recommend(request_dict: dict, evidence: dict, allocations: list, dataset_path: Path) -> tuple:
    if any("media_reference" not in c for c in evidence["candidates"]):
        screen(request_dict, evidence, dataset_path)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    recs, refs, trace = [], [], []
    peer_used = False
    for c in evidence["candidates"]:
        aid, sid = c["ad_id"], c["scope_id"]
        peer = c["ad"]["ad_source"] == "peer"
        paid = (aid, sid) in funded
        trace.append(
            dict(
                ad_id=aid,
                scope_id=sid,
                eligible_creative=c["creative_eligible"],
                observed=c["media_frames"],
                selection=c["screen_trace"],
                reference=c["media_reference"],
            )
        )
        ref = c["media_reference"]
        refs.append(dict(source_id=aid, detail=ref))
        for d in c["deliveries"]:
            for s in d["segments"]:
                refs.append(
                    dict(
                        source_id=s["segment_report_id"],
                        detail=(
                            f"{d['delivery_id']} {aid} {s['segment_start_ms']}–{s['segment_end_ms']} ms, "
                            f"{s['playbacks_at_start']} to {s['playbacks_at_end']} playbacks."
                        ),
                    )
                )
        if not (c["eligible"] or peer or paid):
            continue
        if not (paid or c["placement_review"] or peer or any(d["tests"] for d in c["deliveries"])):
            continue
        cue = c["ad"]["cta"] or "existing call to action"
        market = c["scope"]["region"]
        action = (
            f"Run {aid} in {market} with its original {cue} cue."
            if paid
            else f"Leave {aid} unfunded in {market} pending evidence for {sid}."
        )
        if c["creative_instruction"]:
            action = ("" if paid else "Hold. ") + c["creative_instruction"]
        if peer:
            if peer_used or (evidence.get("peer_source") and evidence["peer_source"] != aid):
                continue
            peer_used = True

            client = next(
                (v for v in evidence["candidates"] if (v["ad_id"], v["scope_id"]) in funded), None
            )
            line = (
                headline(client, request_dict, evidence)
                if client
                else "Check eligibility before ordering"
            )
            action = f"Adapt the peer's opening hook with one new first line: “{line}”. Keep the client offer and CTA."
        if paid and "wording change" in request_dict["question"]:
            action += f" For a future copy test try “{headline(c, request_dict, evidence)}”"

        def display(metric: dict) -> str:
            value = metric["value"]
            if value is None:
                return metric["status"]
            suffix = "%" if metric["unit"] == "percent" else " " + metric["unit"]
            return f"{value:.2f}{suffix} ({metric['status']})"

        why = (
            "Peer inspiration only."
            if peer
            else f"{sid} — {c['primary']['name']} {display(c['primary'])}, "
            f"{c['secondary']['name']} {display(c['secondary'])}. "
            + c["creative_reason"].split(ref)[0].strip()
        )
        recs.append(
            dict(
                ad_variant_id=None if peer else aid,
                element="peer inspiration"
                if peer
                else "served video and copy"
                if ".mp4" in c["ad"]["media_path"]
                else "artwork and copy"
                if c["ad"]["media_path"]
                else "copy",
                reference=ref,
                proposed_change=action,
                reason=why.strip(),
                source_id=aid,
            )
        )
    return (
        recs,
        refs,
        dict(
            inspections=trace,
            model="CLIP ViT-B/32 + Tesseract eng LSTM",
            cumulative_calls=model_calls(),
        ),
    )
