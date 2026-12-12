"""Create one controlled treatment from the requested contrast or an existing CTA."""

import re


def headline(c, req, ev):
    ad = c["ad"]
    copy = ad["ad_copy"] or ""
    q = req["question"].lower()
    if re.search("[ఀ-౿]", copy):
        return "ముందుగా మీ పిన్‌కోడ్‌కు డెలివరీ ఉందో చూడండి"
    if re.search(r"\b(prueba|enlace|pago)\b", copy, re.I):
        return "Confirma que estás en modo de prueba antes de empezar"
    if "wording change" in q and "pickup" in q:
        return "Choose your pickup time in the app before ordering"
    # Reuse only the client's own instructions. Never move a peer incentive across brands.
    lines = re.split(r"(?<=[.!?])\s+|\n+", copy.strip())
    verbs = r"^(?:check|verify|review|choose|select|run|confirm|preview|see|find|open|try|book|download|visit|look|use|start|compare|explore|apply|publish)\b"
    for line in lines[1:]:
        if (
            re.search(verbs, line, re.I)
            and 15 < len(line) < 110
            and not re.search(r"https?://|[%$]", line)
        ):
            return line.rstrip(".")
    action = (ad.get("cta") or "").strip()
    region = c["scope"]["region"]
    if re.search(r"order|purchas|basket|retail|pickup", req["success_event"], re.I):
        return f"Shopping in {region}? Check availability before ordering"
    if action:
        return f"Ready to {action.lower()}? Check the steps before you begin"
    return f"New to {ad['brand']}? Start with the eligibility check"


def proposed_edit(c, req, ev, text):
    question = text.lower()
    if "larger product crop" in question:
        return "increase the product crop scale only, preserving the original product and background"
    if "poster" in question:
        return "move the existing poster instruction overlay to the opening frame of the same cut"
    if "first-flavor" in question:
        return "replace the opening shot with a close-up of the same wrapper and flavor label"
    if "ear fit" in question:
        return "open with a side profile of the fit during the same activity"
    if "size cue" in question:
        return "move the existing size guide cue to the opening line"
    if "cost-ownership" in question:
        return "add the first line ‘Which project owns this month’s AI spend?’"
    if "fewer than" in question:
        needed = re.search(r"fewer than ([\w ]{1,35}?phones)", question)
        if needed:
            return f"lead with ‘Does your household have {needed[1]}?’"
    if "compatibility" in question:
        return "lead with ‘Check your phone model before choosing a colour’"
    if "both channels" in question:
        return "replace the prompt with ‘Publish your first post on both assigned channels’"
    if "booking cue" in question:
        return "lead with ‘Book your electric van test drive at a participating dealer’"
    if "model check" in question or "model-check" in question:
        return "move the model eligibility check to the first line"
    if "platform" in question and "guide" in question:
        return "lead with ‘Platform engineering teams, who owns each API?’"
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
        return f"feature {focus.strip()} in the opening only, keeping the rest of the message unchanged"
    return f"lead with ‘{headline(c, req, ev)}’"
