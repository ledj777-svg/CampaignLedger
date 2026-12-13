"""Choose paid placements from as-of evidence. All monetary constraints use cents."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any


def cents(n: Any) -> int:
    return int((Decimal(str(n)) * 100).to_integral_value())


def placement(c: dict, amount: Any) -> dict:
    return dict(
        ad_variant_id=c["ad_id"], scope={"scope_id": c["scope_id"]}, allocation_usd=amount / 100
    )


def active_limit(c: dict, cutoff: str) -> dict:
    valid = [l for l in c["limits"] if l["effective_on"] <= cutoff and l["reported_on"] <= cutoff]
    return max(valid, key=lambda l: (l["effective_on"], l["reported_on"]), default={})


def ceiling(v: Any, default: Any) -> int:
    return default if v is None else cents(v)


def forecast(c: dict, price: int, economic: bool) -> tuple:
    """Whole bookings have nonlinear returns. Compare the full quotes, including rounding."""
    count = price * c["count"] // cents(c["spend"])
    p = c["primary"]
    p.update(
        status="projected",
        historical_value=p["value"],
        booking_usd=price / 100,
        historical_spend_usd=c["spend"],
        historical_outcomes=c["count"],
        projected_outcomes=count,
    )
    if economic:
        unit = cents(c["unit_value"])
        value = (unit * count - price) / 100
        p.update(value=value, net_unit_contribution_usd=unit / 100)
        return (
            value,
            f"${price / 100:g} projects {count} at ${unit / 100:.2f} after incentive, net ${value:.2f}",
        )
    p.update(value=count)
    return count, f"${price / 100:g} projects {count} whole outcomes"


def fixed_options(r: dict, candidates: list, budget: int) -> tuple:
    """Enumerate the non-overlapping signed buys. Each leg is (ad, city, cost, orders, losses, installs)."""
    q = r["question"]
    by_market = {(c["ad_id"], c["scope"]["region"]): c for c in candidates}
    singles = [
        (ad, city, cents(price), int(n), int(loss), int(total))
        for price, ad, city, n, total, loss in re.findall(
            r"spend \$(\d+) on (ad_\d+) in (\w+) for (\d+) qualifying orders from (\d+) installs with (\d+) expected",
            q,
        )
    ]
    bundled = re.search(
        r"bundle: spend \$(\d+) on (\w+) (ad_\d+) for (\d+) qualifying orders and \$(\d+) on (\w+) (ad_\d+) for (\d+)",
        q,
    )
    prices = bundled.groups()
    audits = {
        city: (int(n), int(d))
        for n, d, city in re.findall(r"(\d+)(?: uninstall)? from (\d+) (\w+) installs", q)
    }
    bundle = [
        (prices[i + 2], prices[i + 1], cents(prices[i]), int(prices[i + 3]), *audits[prices[i + 1]])
        for i in (0, 4)
    ]
    local = re.search(r"(\d+)% uninstall cap in every funded market", q)
    limit = float(r["secondary_limit_pct"])
    plans = []
    notes = []
    for name, legs in [
        ("The standalone pair", singles),
        ("The bundle", bundle),
        *((leg[1] + " alone", [leg]) for leg in singles),
    ]:
        cost, orders, failures, installs = [sum(x[i] for x in legs) for i in range(2, 6)]
        ok = cost <= budget and failures * 100 <= installs * limit
        for ad, city, amount, _, n, d in legs:
            c = by_market.get((ad, city))
            if not c or amount > c["room_cents"] or (local and n * 100 > d * int(local[1])):
                ok = False
        notes.append(
            f"{name} projects {orders} orders for ${cost / 100:g} with {failures}/{installs} uninstalls "
            f"({100 * failures / installs:.2f}%), {'eligible' if ok else 'blocked'}."
        )
        if ok:
            plans.append((orders, -cost, name, legs, failures, installs))
    if not plans:
        return [], " ".join(notes)
    orders, cost, name, legs, failures, installs = max(plans)
    allocations = []
    for ad, city, amount, count, n, d in legs:
        c = by_market[(ad, city)]
        allocations.append(placement(c, amount))
        c["primary"] = dict(
            name=r["objective"], unit="count", status="projected", value=count, rollout_outcomes=orders
        )
        c["secondary"] = dict(
            name=r["secondary_metric"],
            unit="percent",
            status="projected",
            operator="<=",
            limit=limit,
            meets_limit=True,
            aggregation="rollout",
            numerator=failures,
            denominator=installs,
            value=round(100 * failures / installs, 6),
            market_numerator=n,
            market_denominator=d,
            market_rate_pct=round(100 * n / d, 6),
        )
        if local:
            c["secondary"].update(market_limit_pct=int(local[1]), meets_market_limit=True)
    rule = f"Each market must also clear {local[1]}%." if local else "Only the pooled rate governs."
    breakdown = ", ".join(
        f"{city} {count} orders and {n}/{d} uninstalls ({100 * n / d:.2f}%)"
        for _, city, _, count, n, d in legs
    )
    return allocations, (
        f"Book {name[0].lower() + name[1:]} and leave ${(budget + cost) / 100:g}. "
        f"Plan for {breakdown}. The rollout cap is {limit:g}%. {rule} " + " ".join(notes)
    )


def book_ranked(
    ranking: list, available: int, economic: bool, r: dict, indivisible: bool, budget: int, notes: list
) -> tuple:
    allocations, used, decisions = [], {}, []
    for score, c in sorted(ranking, key=lambda pair: -pair[0]):
        sid = c["scope_id"]
        room = c["scope_cents"] - used.get(sid, 0)
        amount = min(available, room, c["ad_cents"])
        if amount <= 0:
            continue
        used[sid] = used.get(sid, 0) + amount
        available -= amount
        allocations.append(placement(c, amount))
        s = c["secondary"]
        detail = (
            f"${score:.2f} net per dollar"
            if economic
            else f"${1 / score:.2f} per outcome"
            if r["objective"] == "cost_per_outcome"
            else f"{100 * score:.2f} outcomes per $100"
        )
        check = (
            f"{s['value']:.2f}%" if s["value"] is not None else f"worst case {s['worst_case_pct']:g}%"
        )
        decisions.append(
            f"Book ${amount / 100:g} for {c['ad_id']} in {c['scope']['region']} on {c['scope']['os']} "
            f"({'' if indivisible else detail + ', '}{check} {s['operator']} {s['limit']:g}%)."
        )
        if indivisible:
            break
    remainder = budget - sum(used.values())
    if remainder:
        notes.append(
            f"Keep ${remainder / 100:g} unallocated until a qualifying booking fits the remaining budget and caps."
        )
    return allocations, " ".join(decisions + notes)


def rank_candidate(
    c: dict,
    count: int,
    spend: float,
    p: dict,
    s: dict,
    minimum: Any,
    indivisible: bool,
    economic: bool,
    available: int,
    notes: list,
    label: str,
    q: str,
    reason: str,
) -> tuple:
    score = 0.0
    if not c["room_cents"]:
        reason = "no open capacity"
    elif not count or not spend or p["status"] != "confirmed":
        reason = (
            "zero confirmed outcomes"
            if count == 0 and p["status"] != "pending"
            else f"primary {p['status']}"
        )
    elif minimum and count < int(minimum[1]):
        reason = f"only {count} confirmed"
    else:
        if indivisible:
            score, detail = forecast(c, c["ad_cents"], economic)
            notes.append(f"{label} at {detail}.")
            if c["ad_cents"] > min(c["scope_cents"], available):
                reason = "full price exceeds available room"
        elif economic:
            score = float(p["value"]) / spend
            if "signed contribution terms" in q:
                notes.append(f"{label} yielded ${p['value']:.2f} net at ${c['unit_value']:g} per unit.")
        else:
            score = count / spend
        if score <= 0:
            reason = "no positive return"
        elif s["meets_limit"] is not True:
            reason = (
                f"{s['value']:.2f}% misses the limit"
                if s["value"] is not None
                else f"secondary {s['status']} without clearance"
            )
        elif "Require zero live-mode misroutes" in q and not c.get("live_mode_ok"):
            reason = "no clean live-mode review"
    return score, reason


def booking_terms(q: str, r: dict, budget: int, evidence: dict) -> tuple:
    minimum = re.search(r"Require at least (\d+) confirmed outcomes", q)
    shared = [
        (date, cents(v))
        for date, v in re.findall(r"shared cap published and effective on (\S+) (?:was|is) \$(\d+)", q)
        if date <= r["as_of"]
    ]
    indivisible = "at most one complete block" in q or "full-budget alternatives" in q
    economic = r["objective"] == "net_value"
    available = min(budget, max(shared)[1]) if shared else budget
    notes = []
    if shared:
        notes.append(
            f"The {max(shared)[0]} shared ceiling is ${available / 100:g} across both placements."
        )
    if minimum:
        notes.append(f"Require {minimum[1]} confirmed outcomes by the cutoff.")
    if "which breakdown matters" in q:
        closed = sorted(
            {
                c["scope"]["region"] + " " + c["scope"]["os"] + " " + c["scope_id"]
                for c in evidence["candidates"]
                if not c["scope"]["eligible"]
            }
        )
        notes.append(
            "Compare ads within each open market and device segment. Exclude "
            + ", ".join(closed)
            + " from the ranking."
        )
    if "awaiting approval" in q:
        notes.append("The proposed test has no approved results or rollout spend.")
    return minimum, indivisible, economic, available, notes


def eligible_inventory(evidence: dict, r: dict, budget: int) -> list:
    candidates = []
    for c in evidence["candidates"]:
        scope = c["scope"]
        if (
            not scope["eligible"]
            or c["ad"]["ad_source"] != "campaign"
            or not c.get("creative_eligible", True)
        ):
            continue
        lim = active_limit(c, r["as_of"])
        c["ad_cents"] = (
            0 if lim.get("remaining_capacity") == 0 else ceiling(lim.get("max_spend_usd"), budget)
        )
        c["scope_cents"] = ceiling(scope["max_spend_usd"], budget)
        c["room_cents"] = min(c["scope_cents"], c["ad_cents"])
        candidates.append(c)
    return candidates


def solve(request_dict: dict, evidence: dict) -> tuple:
    r = request_dict
    q = r["question"]
    budget = cents(r["budget_usd"])
    candidates = eligible_inventory(evidence, r, budget)
    if "three fixed booking options" in q:
        return fixed_options(r, candidates, budget)

    minimum, indivisible, economic, available, notes = booking_terms(q, r, budget, evidence)
    ranking = []
    for c in candidates:
        p, s = c["primary"], c["secondary"]
        label = f"{c['scope']['region']} {c['scope']['os']} {c['ad_id']}"
        reason = ""
        count, spend = c["count"], c["spend"]
        if s.get("worst_case_pct") is not None:
            tolerance = s["max_additional_misroutes"]
            notes.append(
                f"{c['ad_id']} routing spans {s['best_case_pct']:g}% to {s['worst_case_pct']:g}% "
                f"on {s['denominator']} checkouts. It can tolerate {tolerance} more "
                f"misroute{'s' if tolerance != 1 else ''}. "
                f"Reassess when a revised audit moves the upper bound "
                f"{'above' if s['meets_limit'] else 'to or below'} {s['limit']:g}%."
            )
        if "Require zero live-mode misroutes" in q:
            n = sum((d.get("live_mode") or {}).get("numerator") or 0 for d in c["deliveries"])
            notes.append(
                f"{c['ad_id']} {'passes' if c.get('live_mode_ok') else 'lacks clearance on'} "
                f"the separate live-mode review ({n} reported misroutes)."
            )
        score, reason = rank_candidate(
            c, count, spend, p, s, minimum, indivisible, economic, available, notes, label, q, reason
        )
        if reason:
            dates = [
                x["settles_on"]
                for d in c["deliveries"]
                for x in (d["outcome"], d["secondary"])
                if x and x.get("settles_on") and x["settles_on"] > r["as_of"]
            ]
            if dates and "pending" in reason:
                when = max(dates)
                relation = "after" if when > r["decision_deadline"] else "by"
                reason += f", due {when}, {relation} the {r['decision_deadline']} deadline"
            notes.append(f"Hold {label} ({reason}).")
        else:
            ranking.append((score, c))

    # A placement spends against its own limit, a single parent scope, and the
    # common budget. Under linear yields, a higher-yield dollar can replace any
    # lower-yield dollar within those nested constraints without reducing return.
    allocations, summary = book_ranked(ranking, available, economic, r, indivisible, budget, notes)
    return allocations, summary
