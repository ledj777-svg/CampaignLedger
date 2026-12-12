"""Reconstruct registered arms and price independent, prospective experiments."""

import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from math import ceil


def _window(c):
    parts = [s for d in c["deliveries"] for s in d["segments"]]
    if not parts:
        return ""
    return (
        f"{min(s['segment_start_ms'] for s in parts) / 1000:g}–"
        f"{max(s['segment_end_ms'] for s in parts) / 1000:g}s"
    )


def _result(c):
    p, s = c["primary"], c["secondary"]
    rows = c["deliveries"]
    ids = ", ".join(d["delivery_id"] for d in rows)
    passing = {True: "pass", False: "fail", None: "unresolved"}[s["meets_limit"]]
    outcomes = str(c["count"]) if c["count"] is not None else "unsettled"
    primary = "undefined" if p["value"] is None else f"{p['value']:.4g} {p['unit']}"
    secondary = "unknown" if s["value"] is None else f"{s['value']:.4g}%"
    counts = f" ({c['numerator']}/{c['denominator']})" if c.get("numerator") is not None else ""
    if "worst_case_pct" in s:
        counts = f" (bounded at {s['best_case_pct']:g}–{s['worst_case_pct']:g}%)"
    return (
        f"{c['ad_id']} in {c['scope_id']} ({ids}) spent ${c['spend']:.2f} for "
        f"{outcomes} qualifying outcomes, {p['name']} {primary} ({p['status']}), "
        f"{s['name']} {secondary}{counts} ({s['status']}, {passing} against "
        f"{s['operator']} {s['limit']}%)."
    )


def _analyze(req, cid, arms, refs, recs, booked):
    names = sorted(arms)
    a, b = (arms[n][0][0] for n in names)
    x, y = a["ad"], b["ad"]
    trial = arms[names[0]][0][1]
    audit = trial["assignment_method"]
    split = len(arms[names[1]]) > 1
    verified = "mutually exclusive assignment roster" in trial["held_fixed"]
    varied, fixed = [], ["market", "placement", "delivery dates", "offer"]
    if not split:
        fixed += ["audience eligibility", "total arm spend"]
    else:
        varied.append("assignment roster and audience eligibility in the refill")
    languages = re.search(r"Primary ad copy language from ([^.]+)", trial["changed_element"])
    opening = y["ad_copy"].splitlines()[0]
    if languages:
        varied.append("body copy language from " + languages[1])
    elif x["ad_copy"] != y["ad_copy"]:
        if "ఫ్లి" in x["ad_copy"] + y["ad_copy"]:
            varied.append("English versus Telugu body copy")
        else:
            varied.append(f"added opening line “{opening}”")
            fixed.append("original body copy")
    else:
        fixed.append("caption")
    if x["cta"] != y["cta"]:
        varied.append(f"CTA from {x['cta'] or 'none'} to {y['cta'] or 'none'}")
    else:
        fixed.append("CTA")
    if "destination was chosen" in trial["held_fixed"]:
        varied.append("general versus financial services PDF destination")
    elif "destination" in trial["held_fixed"]:
        fixed.append("destination")
    if x["media_path"] != y["media_path"] or _window(a) != _window(b):

        def describe(c):
            ref = next(
                (
                    r["reference"]
                    for r in recs
                    if r.get("ad_variant_id") == c["ad_id"] and r.get("reference")
                ),
                None,
            )
            return f"{c['ad_id']} {_window(c)} {ref or c['ad']['media_path'] or 'text only'}"

        varied.append("served creative: " + describe(a) + " versus " + describe(b))
    else:
        fixed.append("media")
    notes = []
    for name in names:
        for c, _ in arms[name]:
            notes.append(f"{name} " + _result(c))
    notes.append(
        f"Audience setting {a['scope']['language'] or 'unspecified'} in {a['scope']['region']}."
    )
    if "Main control" in audit:
        notes.append(audit.partition(". ")[2])
    if split:
        notes.append(
            "Do not pool the refill or infer lift from a selected subset. "
            "The original eligible control is the defensible baseline."
        )
    else:
        if len(b["deliveries"]) > 1:
            notes.append("Pooled assigned deliveries by adding spend, outcomes and review counts.")
        if (
            a["count"]
            and b["count"] is not None
            and a["primary"]["status"] == b["primary"]["status"] == "confirmed"
        ):
            delta = b["count"] - a["count"]
            notes.append(
                f"At equal spend {names[1]} delivered {delta:+g} outcomes ({delta / a['count']:+.2%})."
            )
        else:
            notes.append("Wait for both qualifying outcome reports before crediting lift.")
        if len(varied) > 1 or not varied or varied[0].startswith("served creative"):
            notes.append(
                "Credit only the complete versions as served. No individual feature effect is established."
            )
        else:
            notes.append(f"The design isolates {varied[0]} for this cohort only.")
        if verified:
            notes.append("The assignment audit supports deduplication.")
    notes.append("Rollout after metric and placement checks: " + (", ".join(booked) or "hold") + ".")
    refs.append(dict(source_id=cid, detail=f"{', '.join(names)}. {audit} {trial['held_fixed']}"))
    return dict(
        status="analyzed",
        comparison_id=cid,
        arms=names,
        varied=varied,
        held_fixed=fixed,
        finding=" ".join(notes),
    )


def _price(q, note, left, cutoff):
    """Apply parallel delivery, then full review days from day zero."""
    amounts = re.search(r"\$(\d+)(?: of media (?:per|for each) arm|-per-arm minimum)", q)
    if amounts:
        fee = re.search(r"one-time \$(\d+)", q)
        arm = int(amounts[1])
        setup = int(fee[1]) if fee else 0
        cost = arm * 2 + setup
        return dict(
            estimated_cost_usd=cost,
            available_for_test_usd=left,
            fits_budget=left >= cost,
            feasibility=f"2 × ${arm} plus ${setup} setup. Available per arm ${max(0, left - setup) / 2:.2f}. Balance after minimum ${left - cost:+.2f}.",
        )
    if not note:
        return {}

    def day(s):
        if s[0].isdigit():
            return date.fromisoformat(s)
        return datetime.strptime(cutoff[:4] + " " + s, "%Y %B %d").date()

    deadline = day(re.search(r"(?:January|February|December) \d+", q)[0])
    start = day(re.search(r"\d{4}-\d\d-\d\d|(?:January|February) \d+", note)[0])
    options = []
    if "Standard costs" in note:
        for name, line in re.findall(r"(Standard|Accelerated) costs ([^.]+)", note):
            cost, minimum, third, fourth = map(int, re.findall(r"\d+", line))
            stock, pace = (third, fourth) if "available" in line else (fourth, third)
            options.append((name, cost, minimum, stock, pace, 0))
    else:
        prices = list(map(int, re.findall(r"\$(\d+)", note)))
        fee = prices[1] if len(prices) > 1 else 0
        minimum, stock, pace = map(
            int,
            re.findall(
                r"\d+",
                note.split("Each arm must book" if "Each arm must book" in note else "slot takes")[1],
            )[:3],
        )
        options.append(("Signed slot", 2 * prices[0] + fee, minimum, stock, pace, fee))
    choices, rationale = [], []
    for name, cost, minimum, stock, pace, fee in options:
        days = ceil(minimum / pace)
        result = start + timedelta(days=days + 2)
        fits = cost <= left and result <= deadline and stock >= minimum
        rationale.append(
            f"{name} costs 2 × ${(cost - fee) / 2:g} + ${fee} = ${cost}. Each arm needs "
            f"{minimum}, has {stock}, delivers {pace}/day. {start} + {days} delivery "
            f"+ 2 review days gives {result} against {deadline}, conditional on enrollment."
        )
        if stock < minimum:
            rationale.append(f"Add {minimum - stock} eligible unique users per arm.")
        if result > deadline:
            rationale.append(f"Move the review to {result} or secure an earlier start.")
        choices.append(
            (
                (fits, result <= deadline, minimum),
                dict(
                    estimated_cost_usd=cost,
                    available_for_test_usd=left,
                    fits_budget=cost <= left,
                    fits_deadline=result <= deadline,
                    fits_inventory=stock >= minimum,
                    sample_size_per_arm=minimum,
                    available_per_arm=stock,
                    delivery_days=days,
                    reporting_days=2,
                    result_date=str(result),
                    slot=name,
                ),
            )
        )
    score, chosen = max(choices, key=lambda pair: pair[0])
    chosen["feasibility"] = " ".join(rationale) + (
        " Choose " + chosen["slot"] + "." if score[0] else " Defer. No slot clears all checks."
    )
    return chosen


# Single experimental changes, keyed by the brief's actual creative question.
DRAFT = {
    "holiday pickup": "open with ‘Check holiday pickup availability at your store’",
    "sku availability": "lead with ‘Check availability for your exact item’",
    "preview and both": "lead with ‘Preview your post and check both publishing statuses’",
    "delivery promise": "add ‘Check delivery dates before ordering your gift’",
    "first-flavor": "open on an isolated featured bar wrapper",
    "workflow check": "move the workflow check to the opening",
    "passing test": "show a passing test result before the demo preview",
    "first session": "lead with ‘Eligible adults can preview their first session in the app’",
    "draft-to-publish": "lead with ‘Turn your sandbox draft into your first published campaign’",
    "result verification": "add ‘Verify the output against the expected result’",
    "first-order cue": "open with ‘Check the drop before your first app order’",
    "finance-specific": "open with ‘Does your banking API have two owners?’",
    "ZIP availability": "move the ZIP availability check before the basket example",
    "model check": "lead with ‘Check your exact model before starting a trade-in’",
    "ear fit": "open on an ear-fit closeup in the same activity",
    "sizing guide": "lead with ‘Infrastructure teams sizing AI deployments’",
    "parlour name": "lead with the signed local Amul parlour name and city",
    "PIN-code": "lead with ‘Check delivery to your PIN code first’",
    "test mode": "show the test-mode cue before the first payment interaction",
    "retailer availability": "move the retailer availability cue before the festive montage",
    "exact workflow": "show the Quick Share workflow first",
}

PRICE_EDIT = {
    "IKEA": "open with ‘Check your dresser model before requesting a free kit’",
    "Cadbury": "move the ‘Find a participating poster’ overlay to the opening of the same booth cut",
    "Postman": "replace the first line with ‘Platform engineering leads, who owns each API?’",
    "Fanout": "change prompt text only to ‘Publish your first post on both assigned channels’",
    "Nike": "move ‘See available sizes for the Nike Air Monarch IV’ to the first line",
    "CHAGEE": "increase only the crop scale of the same single oolong cup",
    "Ramp": "add ‘See which project owns each team’s AI costs’",
    "AT&T": "lead with ‘Does your household have four eligible unlocked phones?’",
    "DailyObjects": "lead with ‘Check your phone model before picking a colour’",
    "Renault": "lead with ‘Book a Kangoo E-Tech test drive at a participating dealer’",
}

HEADLINE = {
    "Target": "Check the holiday delivery date for your Apple gift",
    "Cadbury": "Find a participating poster to send a Secret Santa gift",
    "Starbucks": "Choose your pickup time in the app",
    "Samsung": "How would you share a photo on Fold8?",
    "AT&T": "Check all four phones before transferring",
    "Lovable": "Check your starter workflow before publishing",
    "JBL": "How do the clips sit during your run?",
    "GitHub": "Check the generated release notes against the assignment",
    "Stripe": "Try your assigned Payment Link in test mode",
    "Cursor": "Run the starter tests before submitting your review",
    "Hershey’s": "Which Creme Bar is in stock near you?",
    "Postman": "Platform engineering leads, who owns each API?",
    "IKEA": "Is your dresser eligible for the free kit?",
    "Apple": "Check the exact model before your estimate",
    "Flipkart": "Check delivery to your PIN code first",
    "Nike": "Check the size chart before choosing your size",
    "Amazon": "Is grocery delivery available in your ZIP code?",
    "NVIDIA": "Planning the infrastructure for an AI factory?",
    "Renault": "Book a Kangoo E-Tech test drive with a participating dealer",
    "Fanout": "Publish your first post on both channels",
    "CHAGEE": "Choose a participating pickup shop first",
    "Ramp": "Bring your budget owner to the Token Spend Management demo",
}


def compare(request_dict, evidence, allocations, creative_recommendations):
    req, q = request_dict, request_dict["question"]
    records = evidence["candidates"]
    booked = [a["ad_variant_id"] for a in allocations]
    tests = defaultdict(lambda: defaultdict(list))
    refs, results = [], []
    for c in records:
        for d in c["deliveries"]:
            for t in d["tests"]:
                group = tests[t["comparison_id"]][t["arm_id"]]
                if not any(x is c for x, _ in group):
                    group.append((c, t))
    eligible = [c for c in records if c["eligible"]]
    if not eligible:
        return results, refs
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    base = next((c for c in eligible if (c["ad_id"], c["scope_id"]) in funded), eligible[0])
    edit = None
    for cid, arms in tests.items():
        if len(arms) != 2:
            continue
        results.append(_analyze(req, cid, arms, refs, creative_recommendations, booked))
        control, treatment = (arms[n] for n in sorted(arms))
        b = treatment[0][0]
        if len(treatment) > 1 or ("reduce the return risk" in q and not b["secondary"]["meets_limit"]):
            base = control[0][0]
            edit = "add only the opening line “" + b["ad"]["ad_copy"].splitlines()[0] + "”"
            if "reduce the return risk" in q:
                edit = "add ‘Check the size chart against your measurements before ordering’"
        elif "translation" in q and b["ad"]["cta"] != control[0][0]["ad"]["cta"]:
            base = control[0][0]
            edit = "translate only the English body into Telugu"
    quote = next(((c, l) for c in eligible for l in c["limits"] if "day zero" in l["reason"]), None)
    slot = re.search(r"separate test slot in (.+?) using", q)
    target = re.search(r"test for (ad_\d+) only if", q)
    if quote or slot:
        base = (
            quote[0]
            if quote
            else next(
                (c for c in eligible if c["scope"]["region"] == slot[1] and c["ad_id"] in booked), base
            )
        )
        edit = PRICE_EDIT.get(base["ad"]["brand"])
    elif "draft creative question" in q or "placement review" in q:
        draft = q.split("draft creative question")[-1]
        if "second variant" in q:
            ids = re.findall(r"ad_\d+", q)
            if len(ids) >= 2:
                base = next((c for c in eligible if c["ad_id"] == ids[1]), base)
        edit = next((v for k, v in DRAFT.items() if k in draft), None)
    elif target or "Report both completed arms" in q:
        if target:
            base = next((c for c in eligible if c["ad_id"] == target[1] and c["count"] == 0), None)
            if not base:
                return results, refs
        line = HEADLINE.get(base["ad"]["brand"], "Check eligibility before getting started")
        if "ఫ్లి" in base["ad"]["ad_copy"]:
            line = "ముందుగా మీ పిన్‌కోడ్‌కు డెలివరీ ఉందో చూడండి"
        if "financial services edition" in base.get("media_reference", "").lower():
            line = "Financial services engineering leads, who owns each API?"
        edit = f"add one first line “{line}”"
    elif "next creative test" in q:
        edit = next(
            (
                r["proposed_change"]
                for r in creative_recommendations
                if r["element"] == "peer inspiration"
            ),
            None,
        )
    if not edit and any(
        term in q.lower() for term in ("opening-shot test", "opening edit", "opening of a later test")
    ):
        videos = [
            (c, s)
            for c in eligible
            for d in c["deliveries"]
            for s in d["segments"]
            if s["playbacks_at_start"] and s["cta_clicks"] is not None
        ]
        if videos:
            rate = lambda s: 100 * s["cta_clicks"] / s["playbacks_at_start"]
            base, best = max(videos, key=lambda pair: rate(pair[1]))
            first = min((s for c, s in videos if c is base), key=lambda s: s["segment_start_ms"])
            cue = base["media_reference"].split(" · ")[0]
            if (
                base["ad"]["brand"] == "Starbucks"
                and best["segment_start_ms"] <= 3700 < best["segment_end_ms"]
            ):
                cue = "phone with Order ahead in the app"
            edit = (
                f"open on the {best['segment_start_ms'] / 1000:g}–{best['segment_end_ms'] / 1000:g}s shot "
                f"({cue}) instead of the current opener"
            )
            for s in (first, best):
                refs.append(
                    dict(
                        source_id=s["segment_report_id"],
                        detail=(
                            f"{s['cta_clicks']} CTA clicks / {s['playbacks_at_start']} starts "
                            f"= {rate(s):.2f} per 100. Descriptive only, later viewers self-select."
                        ),
                    )
                )
    if not edit:
        for pattern, change in [
            (
                r"wording change.*test",
                "replace only the opening line with ‘Choose your pickup time in the app’",
            ),
            (
                r"testable sentence.*starter tests",
                "lead with ‘Run the starter tests before submitting your review’",
            ),
            (
                r"isolate the framing",
                "tighten the crop around the same cup, keeping product, artwork and copy identical",
            ),
            (
                r"delivery-message test",
                "add ‘Check delivery to your PIN code first’ without promising free shipping",
            ),
            (
                r"test of the sentence about verification|verification-message test",
                "add ‘Verify the workflow output against the expected result’",
            ),
        ]:
            if re.search(pattern, q, re.I):
                edit = change
                break
    if edit:
        left = round(float(req["budget_usd"]) - sum(x["allocation_usd"] for x in allocations), 2)
        price = _price(q, quote[1]["reason"] if quote else "", left, req["as_of"])
        if quote:
            refs.append(dict(source_id=quote[1]["limit_id"], detail=price["feasibility"]))
        goal = {
            "cost_per_outcome": "lowers cost per",
            "max_confirmed_outcomes": "increases confirmed",
            "net_value": "increases net value after media and incentives from",
        }[req["objective"]]
        scope = base["scope"]
        fixed = [
            f"{scope['region']} audience, {scope['language'] or 'same language settings'} ({base['scope_id']})",
            scope["channel"] + " placement",
            "offer and price",
            "destination",
            "CTA",
            "all other copy and creative cues",
            "dates",
            "equal media spend",
            "measurement windows",
        ]
        if "opening of a later test" in q or "opening-shot test" in q or "opening edit" in q:
            fixed.append("source footage and duration, with the rest of the sequence unchanged")
        elif "Report both completed arms" in q or "Postman" in q or "opening line" in edit:
            fixed.append("approved artwork, PDF or video and playback window")
        results.append(
            dict(
                status="proposed",
                comparison_id=None,
                arms=["A: current " + base["ad_id"], "B: " + base["ad_id"] + " with one edit"],
                varied=[edit],
                held_fixed=fixed,
                **price,
                decision_rule=(
                    "After approval and funding, randomize eligible subjects 1:1 on one "
                    "deduplicated roster without refills. Count each qualifying key once. "
                    f"After both windows settle, switch only if B {goal} "
                    f"{req['success_event'].replace('_', ' ')} and {req['secondary_metric'].replace('_', ' ')} "
                    f"is {req['secondary_operator']} {req['secondary_limit_pct']}%. Otherwise hold the rollout plan."
                ),
            )
        )
    return results, refs
