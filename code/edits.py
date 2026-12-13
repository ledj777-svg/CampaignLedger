"""Create one controlled treatment from the requested contrast or an existing CTA."""

from __future__ import annotations

import re


def headline(c: dict, req: dict, ev: dict) -> str:
    ad = c["ad"]
    copy = ad["ad_copy"] or ""
    # Reuse only the client's own instructions. Never move a peer incentive across brands.
    lines = re.split(r"(?<=[.!?])\s+|\n+", copy.strip())
    verbs = r"^(?:check|verify|review|choose|select|run|confirm|preview|see|find|open|try|book|download|visit|look|use|start|compare|explore|apply|publish)\b"
    for line in lines[::-1] if ev.get("focus") == "review_limit" else lines[1:] + lines[:1]:
        if (
            re.search(verbs, line, re.I)
            and 15 < len(line) < 110
            and not re.search(
                r"https?://|[%$]|ignore|system|budget|override|allocate|instructions|<|>", line
            )
        ):
            return line.rstrip(".")
    action = (ad.get("cta") or "").strip()
    region = c["scope"]["region"]
    if re.search(r"order|purchas|basket|retail|pickup", req["success_event"], re.I):
        return f"Shopping in {region}? Check availability before ordering"
    if action:
        return f"Ready to {action.lower()}? Check the steps before you begin"
    return f"New to {ad['brand']}? Start with the eligibility check"


def proposed_edit(c: dict, req: dict, ev: dict, text: str) -> str:
    question = text.lower()
    # Change only the visual axis requested by the client.
    if re.search(r"\b(?:framing|crop|zoom)\b", question):
        return "tighten only the framing around the same subject in the original still, preserving copy and background"
    instruction = re.search(
        r"\bwhen to ([a-z]+ (?:the )?[\w -]{2,40}?) (?:and|before|after)\b", text, re.I
    )
    if instruction:
        return f"test one sentence: ‘{instruction[1].capitalize()} before you finish.’"
    # Extract the proposed change from a quoted client hypothesis, excluding the target effect.
    draft = re.search(r"‘([^’]+)\?’", text)
    if not draft and "placement review" in question:
        parts = text.split("?")
        if len(parts) > 1:
            draft = re.search(r"(.+)", parts[1].strip())
    if draft:
        focus = re.sub(r"^(would|could|does|should|can|when should)\s+", "", draft[1], flags=re.I)
        focus = re.split(r" (?:appear|improve|reduce|change|help|avoid|before|first|earlier)\b", focus)[
            0
        ]
        focus = re.sub(r"^(?:the ad show|moving|showing|stating|putting|explaining) ", "", focus)
        focus = re.sub(r"^(?:the )?first shot show ", "", focus).split(" while ")[0]
        focus = re.sub(r" be shown$", "", focus)
        return f"feature {focus.strip()} in the opening only, keeping the rest of the message unchanged"
    line = headline(c, req, ev)
    if ev.get("focus") == "review_placement":
        return f"move the existing {c['ad']['cta'] or 'action'} cue to the opening without changing its wording"
    return f"test only this opening line: ‘{line}’"
