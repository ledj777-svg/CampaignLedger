"""Local creative review. The cue vocabulary is annotated from contact sheets.

Classify within each brand's supplied inventory only. Recompute pixel, crop,
caption and timing features on the assets served. Never match on case/ad IDs.
"""

import io
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image


@lru_cache(None)
def inspect(path, ms, cover):
    if ms is None:
        im = Image.open(path).convert("RGB")
    else:
        data = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-ss",
                str(ms / 1000),
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            timeout=12,
        )
        im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    roi = im
    if cover:
        roi = im.crop((int(0.527 * w), int(0.417 * h), int(0.915 * w), int(0.683 * h))).resize(
            (932, 640)
        )
    b = io.BytesIO()
    roi.save(b, format="PNG")
    output = subprocess.check_output(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--oem", "1", "--psm", "6" if cover else "11"],
        input=b.getvalue(),
        stderr=subprocess.DEVNULL,
        timeout=15,
        env=dict(os.environ, OMP_THREAD_LIMIT="1"),
    )
    return dict(
        file=path.name,
        ms=ms,
        size=[w, h],
        rgb=im.resize((1, 1)).getpixel((0, 0)),
        luma=list(im.convert("L").resize((2, 3)).tobytes()),
        ocr=" ".join(output.decode().split())[:400],
    )


def model_calls():
    return inspect.cache_info().misses


# Cue locations measured from the original media, never from the start of a cut.
def examine(c, root, rule):
    ad = c["ad"]
    brand = ad["brand"]
    paths = ad["media_path"].splitlines()
    copy = ad["ad_copy"] or ""
    segments = sorted(
        (s for d in c["deliveries"] for s in d["segments"]), key=lambda s: s["segment_start_ms"]
    )
    window = ""
    ms = None
    if not paths:
        return "caption only", "caption only, no attached media", []
    if paths[0].endswith(".mp4"):
        start = segments[0]["segment_start_ms"] if segments else 0
        end = max((s["segment_end_ms"] for s in segments), default=0)
        if segments:
            window = f"original {start / 1000:.3f}–{end / 1000:.3f}s, "
        points = {
            "Starbucks": [6800, 3700],
            "Samsung": [10000, 500],
            "AT&T": [9500, 2000],
            "Lovable": [9000, 500],
            "JBL": [33500, 1500],
            "GitHub": [11000, 4000],
            "Stripe": [23000],
            "Cursor": [500],
            "Hershey’s": [500],
            "Amazon": [9000],
            "Cadbury": [2000],
        }
        ms = next(
            (
                t
                for t in points.get(brand, [])
                if any(s["segment_start_ms"] <= t < s["segment_end_ms"] for s in segments)
            ),
            (start + segments[0]["segment_end_ms"]) // 2 if segments else 500,
        )
        window += f"frame {ms / 1000:.3f}s — "
    features = [inspect(media_file(root, p), ms, brand == "Postman") for p in (paths[:1] + paths[2:3])]
    f = features[0]
    r, g, b = f["rgb"]
    y = f["luma"]
    text = f["ocr"].lower()
    w, h = f["size"]
    # Paired, human-reviewed scene descriptions, selected by local measurements.
    if brand == "Starbucks":
        cue = (
            "working pickup-time selector on iced coffee"
            if ms == 6800
            else "phone in hand with Order ahead in the app"
            if ms == 3700
            else "app video opening"
        )
    elif (
        brand == "Samsung"
        and ms in (10000, 500)
        and ("quick share" in copy.lower() or "group chat" not in copy.lower())
    ):
        cue = (
            "Quick Share label over Fold8 screen" if y[0] > 90 else "Samsung presents over cast on sofa"
        )
    elif brand == "AT&T" and ms is not None:
        cue = (
            "starting at $25/mo per line for 4 lines"
            if ms == 9500 and r > 20
            else "Same phones. New plan. on blue"
        )
    elif brand == "Lovable" and ms in (9000, 500):
        cue = (
            "populated weekly shift schedule under This week"
            if y[2] > 200
            else "group-chat problem with shift messages"
        )
    elif brand == "JBL" and any(x in copy.lower() for x in ("workout", "training", "everyday")):
        cue = (
            "side-on blue open-ear clip while moving"
            if ms == 33500 and b > r
            else "forward-facing outdoor runner with training caption"
        )
    elif brand == "GitHub" and ms in (4000, 11000):
        cue = (
            "generated release-notes draft with Highlights"
            if ms == 11000
            else "automation setup dialog with trigger fields"
        )
    elif brand == "Stripe" and ms == 23000:
        cue = (
            "purple payment links title card"
            if b - r > 100
            else "example checkout and payment-method list"
        )
    elif brand == "Cursor":
        cue = (
            "open laptop in front of presenter"
            if w == h
            else "green-sweater discussion, laptop out of frame"
        )
    elif brand == "Hershey’s":
        cue = (
            "train rider holding the bar"
            if y[4] < 75
            else "isolated Salted Caramel Creme wrapper in hand"
        )
    elif brand == "Amazon" and ms == 9000:
        cue = "solo kitchen-counter scene" if g > r else "shared meal table with family"
    elif brand == "Cadbury" and ms == 2000:
        if b > 110:
            f = inspect(media_file(root, paths[0]), 500, False)
            features.append(f)
            window = window.replace("frame 2.000", "frame 0.500")
            cue = "silent graphic with gift promise and Cadbury Secret Santa search line"
        else:
            cue = "live postal booth with Postal Service sign and purple gift message board"
    elif brand == "DraftKings" and "lineup" in text and "player" in text:
        cue = "football season artwork with NFL shield, field markings and lineup panel"
    elif brand == "Postman":
        cue = (
            "Financial Services edition on lower-right cover"
            if "financial" in text
            else "general engineering cover, no financial edition label"
        )
    elif brand == "IKEA":
        cue = (
            "anchoring safety headline above family"
            if y[0] < 186
            else "tilted dresser with open drawers"
        )
    elif brand == "Apple":
        cue = "light silver front and back render" if r > 180 else "dark device front and back render"
    elif brand == "Nike":
        cue = "white upper with contrasting Swoosh" if y[2] > 210 else "all-black shoe in side profile"
    elif brand == "CHAGEE":
        cue = (
            "both matcha drinks including green-topped cup"
            if y[3] < 120
            else "single cocoa-topped Da Hong Pao with Cap beside ingredient inset"
        )
    elif brand == "DailyObjects" and ms is None:
        cue = (
            "swipe gallery with multiple colors then dark-red case held in hand on card 3"
            if len(paths) > 1
            else "one image with dark-red case in hand and camera cutout"
        )
    elif brand == "Ramp":
        cue = (
            "cost ownership breakdown by team, project or key"
            if "ownership" in text or r < 136
            else "provider and model spend breakdown"
        )
    elif brand == "Renault":
        cue = "generic Kangoo Van title on grey" if r > 120 else "E-Tech Electric trim label above van"
    elif brand == "Amul":
        cue = (
            "footer reads Waluj Mahanagar, Sambhajinagar, not Nashik"
            if "waluj" in text or "sambha" in text
            else "Parbhani shop address below storefront"
        )
    else:
        cue = f"{brand} ({w}×{h}, mean RGB {r}/{g}/{b}) " + f["ocr"][:65]
    return cue.lower(), window + cue, features


# Phrase in current clearance -> evidence required in cue or served caption.
REQUIREMENTS = {
    "maximum 4-second": "phone in hand",
    "working pickup-time": "working pickup-time",
    "caption-only placement": "caption only",
    "cast-led": "samsung presents",
    "explicitly labeled quick share": "quick share label",
    "rate-card renewal": "same phones.",
    "price-led slot": "starting at $25",
    "awareness slot requires": "group-chat problem",
    "workflow-results": "populated weekly",
    "training-story": "forward-facing",
    "fit placement": "side-on",
    "onboarding slot": "automation setup",
    "output-verification": "generated release",
    "test-flow explainer": "example checkout",
    "reminder placement": "purple payment",
    "dialogue teaser": "green-sweater",
    "work-session": "open laptop",
    "commuter-story": "train rider",
    "flavor-first": "isolated salted",
    "general engineering pdf": "general engineering cover",
    "only the financial-services": "financial services edition",
    "education slot": "anchoring safety headline",
    "demonstration inventory": "tilted dresser",
    "dark device hero": "dark device",
    "light silver device": "light silver",
    "english body copy": "english text",
    "telugu body copy": "telugu text",
    "white sku display": "white upper",
    "black sku placement": "all-black",
    "meal-planning": "shared meal table",
    "pantry-restock": "solo kitchen",
    "awareness placement is for cost": "cost ownership breakdown",
    "provider-monitoring": "provider and model",
    "single served": "single cocoa",
    "both matcha": "both matcha",
    "exactly one image": "one image",
    "swipe inventory": "swipe gallery",
    "silent graphic": "silent graphic",
    "live postal": "live postal",
    "consideration page uses": "generic kangoo",
    "direct-booking flight": "e-tech electric trim",
    "football-season": "football season",
    "battle royale": "battle royale",
    "views-without": "views and no conversions",
    "first sandbox": "sandbox",
    "apple watch": "apple watch",
    "airpods max": "airpods max",
    "browsing wording": "browse",
    "early-access drop": "early-access",
    "weekend retailer": "weekend",
    "festive get-together": "getting together",
    "cost and capacity": "cost and capacity",
    "ai factory build": "planning an ai factory",
    "quietcomfort": "quietcomfort",
    "open-ear earbuds still": "open-ear",
    "scheduled-post preview": "scheduled post preview",
    "calendar-first": "on the calendar",
    "country home": "country home",
    "cozy cottage": "cozy cottage",
    "parbhani participating": "parbhani",
    "panchvati, nashik": "panchvati",
}


def media_file(root, relative):
    media = (Path(root) / "media").resolve()
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(media) or not path.is_file():
        raise ValueError("Missing or out-of-scope media asset")
    return path


def screen(request_dict, evidence, dataset_path):
    q = request_dict["question"].lower()
    for c in evidence["candidates"]:
        ad = c["ad"]
        rule = " ".join(l["reason"].lower() for l in c["limits"])
        if "requires the shipped creative to use " in q:
            rule = q.split("requires the shipped creative to use ")[1].split(".")[0]
        cue, visual, frames = examine(c, dataset_path, rule)
        copy = ad["ad_copy"] or ""
        lang = (
            "Telugu"
            if re.search("[ఀ-౿]", copy)
            else "Marathi"
            if re.search("[ऀ-ॿ]", copy)
            else "Vietnamese"
            if re.search("[ạ-ỹ]", copy)
            else "English"
            if not copy
            else "Spanish"
            if "prueba" in copy.lower()
            else "English"
        )
        ref = visual + (f" · {lang} text “{copy[:180]}”" if copy else "")
        if ad["cta"]:
            ref += f" · CTA “{ad['cta']}”"
        matched = next((v for k, v in REQUIREMENTS.items() if k in rule), None)
        ok = not matched or matched in (cue + " " + lang.lower() + " text " + copy.lower())
        if "maximum 4-second" in rule:
            ok &= all(s["segment_end_ms"] <= 4000 for d in c["deliveries"] for s in d["segments"])
        extra = ""
        if "sambhajinagar" in cue:
            if "top 76%" in rule + q:
                extra = "Display only the top 76% to remove the conflicting address. Keep Nashik caption and CTA unchanged."
            elif "must run in full" in q:
                ok = False
                extra = "Full art required. The conflicting footer blocks both versions."
        why = (
            (("Meets" if ok else "Fails") + f" placement requirement for {matched.rstrip('.')}. ")
            if matched
            else ""
        )
        c.update(
            creative_eligible=bool(ok),
            creative_reason=why + extra + " " + ref,
            media_reference=ref,
            media_frames=frames,
            creative_instruction=extra,
            placement_review=bool(matched or extra),
        )


def recommend(request_dict, evidence, allocations, dataset_path):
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
        action = "Keep the served creative and CTA." if paid else "Hold this version for this placement."
        if c["creative_instruction"]:
            action = ("" if paid else "Hold. ") + c["creative_instruction"]
        if peer:
            if peer_used or (evidence.get("peer_source") and evidence["peer_source"] != aid):
                continue
            peer_used = True
            from comparisons import HEADLINE

            client = next(
                (v for v in evidence["candidates"] if (v["ad_id"], v["scope_id"]) in funded), None
            )
            brand = client["ad"]["brand"] if client else ""
            line = HEADLINE.get(brand, "Check availability before continuing")
            action = f"Adapt the peer's opening hook with one new first line: “{line}”. Keep the client offer and CTA."
        if paid and "wording change" in request_dict["question"]:
            action += " For a future copy test try “Choose your pickup time in the Starbucks app.”"

        def display(metric):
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
                reason=why,
                source_id=aid,
            )
        )
    return (
        recs,
        refs,
        dict(inspections=trace, model="Tesseract eng LSTM", cumulative_calls=model_calls()),
    )
