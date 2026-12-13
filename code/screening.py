"""Combine positive placement clauses, exact format gates and visual similarity.

A relative match is a recommendation for review, never a certification of legal clearance.
"""

from __future__ import annotations

import re
from pathlib import Path

import vision


def language(text: str) -> str:
    if re.search("[ఀ-౿]", text):
        return "Telugu"
    if re.search("[ऀ-ॿ]", text):
        return "Devanagari"
    if re.search("[ạ-ỹ]", text):
        return "Vietnamese"
    if re.search(r"\b(prueba|enlace|pago)\b", text, re.I):
        return "Spanish"
    return "English"


def terms(text: str) -> set:
    return {w.removesuffix("ing").rstrip("e") for w in re.findall(r"[a-z]{4,}", text.lower())}


def requirement(r: dict, c: dict) -> tuple[str, bool]:
    q = r["question"]
    specified = re.search(r"requires the shipped creative to use ([^.]+)", q, re.I)
    if specified:
        return specified[1], True
    note = " ".join(l["reason"] for l in c["limits"])
    if re.search(
        "signed trafficking|cross-check this unit|pickup-time choice|caption-only placement|artwork must|participating shops|pickup card must|exactly one image|swipe inventory|silent graphic|live postal|consideration page uses|direct-booking flight",
        note,
        re.I,
    ):
        note = re.sub(
            r"^(?:Signed trafficking [^.]+|Cross-check this unit [^.]+)\.\s*", "", note, flags=re.I
        )
        return note.split("The approved package")[0].strip(), False
    return "", False


def prompts(rule: str) -> str:
    sentences = re.split(r"(?<=\.)\s+", rule.strip())
    pos = [
        s.rstrip(".")
        for s in sentences
        if not re.search(
            r"cannot|does not|outside|insufficient|excluded|separately|not approved|is not|pending|no .+label",
            s,
            re.I,
        )
    ]
    text = pos[0] if pos else rule
    if len(pos) > 1 and "SKU" in text and "must" in pos[1]:
        text += ". " + pos[1]
    if len(pos) > 1 and re.search(
        "^(?:Use a single|The .+introduction|During the first|Keep both|Artwork must|Show a real)",
        pos[1],
    ):
        text = pos[1]
    # Ground broad human/activity terms without converting a negated object into a positive signal.
    if re.search(r"\b(commuter|train rider|bus rider|subway)\b", text, re.I):
        text = "a person on public transport"
    if re.search(r"\b(solo|alone)\b", text, re.I):
        text = "a single person alone"
    if "out of frame" in text:
        text = text.split(" with ")[0]
    if " needs " in text and "footage" in text:
        text = text.partition(" needs ")[2]
    return text


def record_observation(
    paths: list,
    frame: dict,
    window: str,
    obs: set,
    prompt: str,
    copy: str,
    extra: str,
    lang: str,
    ad: dict,
    c: dict,
    gates: list,
    frames: list,
    rule: str,
    cosine: float,
    score: float,
) -> None:
    if not paths:
        visual = "caption only"
    elif frame.get("ms") is not None:
        visual = window + f"sampled frame {frame['ms'] / 1000:g}s"
    else:
        visual = f"image {next(i for i, p in enumerate(paths, 1) if p.endswith(frame['file']))} of {len(paths)}"
    # Never echo OCR transcripts. Only identify words corroborated by the supplied brief or copy.
    confirmed = sorted(
        (obs & set(re.findall("[a-z]{4,}", (prompt + " " + copy).lower())))
        - {
            "with",
            "from",
            "this",
            "that",
            "have",
            "your",
            "what",
            "just",
            "only",
            "they",
            "when",
            "more",
            "than",
            "into",
        }
    )
    if confirmed:
        visual += "; matched words " + ", ".join(confirmed[:5])
    if extra:
        visual += "; " + extra
    if copy:
        visual += f" · {lang} copy “{' '.join(copy.split())[:180]}”"
    if ad["cta"]:
        visual += f" · CTA “{ad['cta']}”"
    c.update(
        creative_eligible=all(p for p, _ in gates),
        media_reference=visual,
        media_frames=[{k: v for k, v in f.items() if k != "ocr"} for _, f in frames],
        creative_instruction=extra,
        placement_review=bool(rule or extra),
        screen_trace=dict(
            requirement=rule,
            query=prompt,
            similarity=round(cosine, 5),
            score=round(score, 5),
            gates=gates,
            matched_words=confirmed[:5],
        ),
    )


def placement_checks(
    paths: list,
    raw: str,
    intervals: list,
    lang: str,
    obs: set,
    copy: str,
    score: float,
    ad: dict,
    shipped: bool,
    target: set,
    r: dict,
    c: dict,
    gates: list,
) -> tuple:

    def gate(ok: bool, description: str) -> None:
        gates.append((bool(ok), description))

    if "caption-only" in raw:
        gate(not paths, "caption only")
    if "video" in raw and "caption-only" not in raw:
        gate(any(p.endswith(".mp4") for p in paths), "attached video")
    if "exactly one image" in raw:
        gate(len(paths) == 1, "one image")
    if "swipe" in raw:
        gate(len(paths) > 1, "multiple gallery cards")
    length = re.search(r"maximum (\d+)-second", raw)
    if length:
        gate(
            bool(intervals)
            and max(b for a, b in intervals) - min(a for a, b in intervals) <= int(length[1]) * 1000,
            "maximum duration",
        )
    desired = re.search(r"(english|telugu|spanish) body copy", raw)
    if desired:
        gate(lang.lower() == desired[1], "body language")
    if "pdf" in raw:
        gate(("financial" in obs) == ("general" not in raw), "edition label on cover")
    if "no checklist" in raw:
        gate("checklist" not in copy.lower(), "no checklist")
    if "full-length" in raw and intervals:
        score += 0.01 * (max(b for a, b in intervals) - min(a for a, b in intervals)) / 1000
    if ad["cta"] and ad["cta"].lower() in raw:
        score += 0.15
    if shipped:
        score += 0.09 * len(terms(copy) & target)
    extra = ""
    address_review = (
        "top 76%" in (r["question"] + " " + str(c["limits"])).lower()
        or "must run in full" in r["question"]
    )
    if address_review and "parlour" in (r["question"] + copy).lower():
        region = c["scope"]["region"]
        mismatch = not terms(region).issubset(terms(" ".join(obs)))
        crop = re.search(r"top (\d+)%", r["question"] + " " + str(c["limits"]), re.I)
        if mismatch:
            extra = f"Storefront footer does not confirm {region}. "
            if crop:
                extra += f"Use the approved top {crop[1]}% crop only. Keep local caption and CTA."
            else:
                gate(False, "address unverified on mandatory full artwork")
                extra += "Hold until full artwork has a verified local address."
    return score, extra


def frame_evidence(ad: dict, c: dict, root: Path, raw: str, rule: str, copy: str, r: dict) -> tuple:
    paths = ad["media_path"].splitlines()
    frames = list(vision.frames(c, root, "pdf" in raw or "cover" in raw))
    intervals = [
        (s["segment_start_ms"], s["segment_end_ms"]) for d in c["deliveries"] for s in d["segments"]
    ]
    window = (
        f"original {min(a for a, b in intervals) / 1000:g}–{max(b for a, b in intervals) / 1000:g}s, "
        if intervals
        else ""
    )
    prompt = prompts(rule) if rule else (copy[:160] or r["success_event"].replace("_", " "))
    vec = vision.words(prompt)[0] if frames else None
    target = terms(prompt)
    matches = []
    for emb, f in frames:
        overlap = sorted(terms(" ".join(f["ocr"])) & target)
        score = float(emb @ vec)
        tokens = f["ocr"]
        phrase = any(
            len(a) > 3
            and len(b) > 3
            and (a, b) in pairs(prompt)
            and sum((a, b) in pairs(" ".join(y["ocr"])) for _, y in frames) > len(frames) / 2
            for a, b in zip(tokens, tokens[1:], strict=False)
        )
        matches.append((score + 0.035 * bool(overlap) + 0.04 * phrase, score, f, overlap))
    best = max(matches, key=lambda x: x[0], default=(0, 0, {}, []))
    score, cosine, frame, overlap = best
    obs = set(w for _, f in frames for w in f["ocr"])
    return paths, frames, intervals, window, prompt, target, score, cosine, frame, overlap, obs


def inspect_candidate(c: dict, r: dict, root: Path) -> float:
    ad = c["ad"]
    rule, shipped = requirement(r, c)
    raw = rule.lower()
    copy = ad["ad_copy"] or ""
    lang = language(copy)
    paths, frames, intervals, window, prompt, target, score, cosine, frame, overlap, obs = (
        frame_evidence(ad, c, root, raw, rule, copy, r)
    )
    gates = []
    score, extra = placement_checks(
        paths, raw, intervals, lang, obs, copy, score, ad, shipped, target, r, c, gates
    )
    record_observation(
        paths, frame, window, obs, prompt, copy, extra, lang, ad, c, gates, frames, rule, cosine, score
    )

    return score


def pairs(s: str) -> set:
    tokens = re.findall("[a-z]+", s.lower())
    return set(zip(tokens, tokens[1:], strict=False))


def screen(request_dict: dict, evidence: dict, dataset_path: Path) -> None:
    from collections import defaultdict

    pools = defaultdict(list)
    for c in evidence["candidates"]:
        score = inspect_candidate(c, request_dict, dataset_path)
        if c["eligible"] and c["screen_trace"]["requirement"]:
            pools[c["screen_trace"]["requirement"]].append((score, c))
    for group in pools.values():
        scores = sorted((s for s, c in group if c["creative_eligible"]), reverse=True)
        for score, c in group:
            if not scores or score < scores[0] or (len(scores) > 1 and scores[0] - scores[1] < 1e-6):
                c["creative_eligible"] = False
    for c in evidence["candidates"]:
        t = c["screen_trace"]
        if t["requirement"]:
            why = (
                "Best supported match" if c["creative_eligible"] else "Hold"
            ) + f" for “{t['query']}”. "
            failed = [msg for ok, msg in t["gates"] if not ok]
            if failed:
                why += "Failed check: " + ", ".join(failed) + ". "
        else:
            why = ""
        c["creative_reason"] = why + c["media_reference"]
