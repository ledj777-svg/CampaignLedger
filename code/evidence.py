"""Read-only campaign tools. Snapshots replace earlier reports for one delivery."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


@lru_cache(maxsize=3)
def _catalog(root: Path) -> tuple:
    """Index immutable input tables once. Copies returned to callers may be annotated."""
    tables = {}
    for table, key in (
        ("ads", "ad_id"),
        ("case_scopes", "case_id"),
        ("delivery_report", "scope_id"),
        ("outcome_reports", "delivery_id"),
        ("secondary_reports", "delivery_id"),
        ("ad_limits", "scope_id"),
        ("ab_tests", "delivery_id"),
        ("video_segment_metrics", "delivery_id"),
    ):
        index = defaultdict(list)
        url = (root / (table + ".sqlite")).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(url, uri=True)) as db:
            db.row_factory = sqlite3.Row
            for row in db.execute(f"SELECT * FROM {table}"):
                index[row[key]].append(dict(row))
        tables[table] = index
    briefs = {}
    for path in (root / "campaign_briefs").glob("*.md"):
        body = path.read_text(encoding="utf-8")
        briefs[re.search(r"campaign_\d+", body).group()] = body
    return tables, briefs


def _latest(rows: Iterable[dict]) -> dict | None:
    return max(rows, key=lambda x: (x.get("effective_on"), x["reported_on"]), default=None)


def _status(row: dict, key: str, cutoff: str) -> str:
    if row is None:
        return "unavailable"
    if row[key] is None or (row["settles_on"] or "") > cutoff:
        return "pending"
    if key == "numerator":
        if not row["denominator"]:
            return "unavailable"
        if row["metric"].startswith("seven_day_") and row["window_days"] < 7:
            return "partial_window"
    return "confirmed"


def _delivery(tables: dict, record: dict, request: dict, peer: bool) -> dict:
    cutoff = request["as_of"]
    did = record["delivery_id"]

    def published(table: str) -> list:
        return [dict(x) for x in tables[table].get(did, ()) if x["reported_on"] <= cutoff]

    reports = published("outcome_reports")
    applicable = [
        x
        for x in reports
        if x["stage"] == "outcome"
        and (peer or x["event"] == request["success_event"])
        and not (x["measurement_definition"] or "")
        .lower()
        .startswith(("operational dashboard", "dashboard placeholder", "provisional "))
    ]
    outcome = _latest(applicable)
    audits = published("secondary_reports")
    secondary = _latest(x for x in audits if peer or x["metric"] == request["secondary_metric"])
    live = _latest(x for x in audits if x["metric"] == "live_mode_misrouting_rate")
    return dict(
        record,
        outcome=outcome,
        secondary=secondary,
        live_mode=live,
        outcome_status=_status(outcome, "count", cutoff),
        secondary_status=_status(secondary, "numerator", cutoff),
        funnel=[x for x in reports if x["stage"] == "funnel"],
        tests=published("ab_tests"),
        segments=published("video_segment_metrics"),
    )


def _unit_value(request: dict, candidate: dict) -> float | None:
    value = request.get("outcome_value_usd")
    # Some product contracts state only the first ad's units before listing prices.
    signed = re.search(r"effective on (\d{4}-\d{2}-\d{2}) are ([^.]+)", request["question"])
    if signed and signed[1] <= request["as_of"]:
        for price, aid in re.findall(r"\$([\d.]+)(?: per qualifying unit)? for (ad_\d+)", signed[2]):
            if candidate["ad_id"] == aid:
                value = price
    for limit in candidate["limits"]:
        quote = re.search(r"Contribution is \$([\d.]+) per", limit["reason"], re.I)
        if quote:
            value = quote[1]
    if value is not None and value != "":
        return round(float(value) - float(request.get("incentive_cost_usd") or 0), 8)


def _summarize(request: dict, candidate: dict) -> None:
    ds = candidate["deliveries"]
    peer = candidate["ad"]["ad_source"] == "peer"
    spend = round(sum(d["spend_usd"] for d in ds), 2)
    objective = request["objective"]
    unit_value = _unit_value(request, candidate)

    def status(field: str) -> Any:
        return next(
            s
            for s in ("unavailable", "pending", "partial_window", "confirmed")
            if any(d[field] == s for d in ds)
        )

    ps = status("outcome_status")
    count = sum(d["outcome"]["count"] for d in ds) if ps == "confirmed" else None
    value = None
    if count is not None:
        if objective == "cost_per_outcome" and count > 0:
            value = spend / count
        elif objective == "max_confirmed_outcomes":
            value = count
        elif objective == "net_value" and unit_value is not None:
            value = round(count * unit_value - spend, 2)
        else:
            ps = "unavailable"
    primary = dict(
        name=objective,
        value=value,
        status=ps,
        unit="count" if objective == "max_confirmed_outcomes" else "USD",
    )

    ss = status("secondary_status")
    op, ceiling = request["secondary_operator"], float(request["secondary_limit_pct"])
    num = den = rate = meets = None
    if all(d["secondary"] and d["secondary"]["denominator"] is not None for d in ds):
        den = sum(d["secondary"]["denominator"] for d in ds)
    if ss in ("confirmed", "partial_window") and den:
        num = sum(d["secondary"]["numerator"] for d in ds)
        rate = num * 100 / den
        if ss == "confirmed" and not peer:
            meets = rate <= ceiling if op == "<=" else rate >= ceiling
    name = request["secondary_metric"]
    if peer and ds[0]["secondary"]:
        name = ds[0]["secondary"]["metric"]
    secondary = dict(
        name=name,
        value=rate,
        unit="percent",
        status=ss,
        operator=op,
        limit=ceiling,
        meets_limit=meets,
        numerator=num,
        denominator=den,
    )
    # A pending fixed-cohort audit can sometimes prove authorization without
    # asserting that the final observed rate is known.
    handoff = re.search(r"records (\d+) misroutes? among the (\d+) adjudicated", request["question"])
    if handoff and ss == "pending" and den and "worst-case" in request["question"]:
        known, reviewed = map(int, handoff.groups())
        high = known + den - reviewed
        secondary.update(
            best_case_pct=100 * known / den,
            worst_case_pct=100 * high / den,
            max_additional_misroutes=int(ceiling * den // 100) - known,
            meets_limit=100 * high <= ceiling * den,
        )
    clean = all(
        _status(d["live_mode"], "numerator", request["as_of"]) == "confirmed"
        and d["live_mode"]["numerator"] == 0
        for d in ds
    )
    candidate.update(
        primary=primary,
        secondary=secondary,
        spend=spend,
        count=count,
        numerator=num,
        denominator=den,
        unit_value=unit_value,
        live_mode_ok=clean,
    )


def _references(request: dict, candidates: list) -> list:
    notes = {}
    notes[request["case_id"]] = (
        f"${request['budget_usd']} for {request['objective']} through "
        f"{request['as_of']}, {request['secondary_metric']} "
        f"{request['secondary_operator']} {request['secondary_limit_pct']}%."
    )
    notes[request["campaign_id"]] = (
        f"Campaign brief and qualification rule for {request['success_event']}."
    )
    for c in candidates:
        s, a = c["scope"], c["ad"]
        room = (
            f"Eligible up to ${s['max_spend_usd']}."
            if s["max_spend_usd"] is not None
            else "Eligible with no separate scope ceiling."
        )
        notes[s["scope_id"]] = (
            f"{s['region']}, {s['channel']}, {s['language'] or 'language unspecified'}. "
            + (room if c["eligible"] else "Outside rollout.")
        )
        notes[a["ad_id"]] = f"{a['brand']} {a['ad_source']} creative, CTA {a['cta'] or 'unspecified'}."
        for lim in c["limits"]:
            cap = (
                f"cap ${lim['max_spend_usd']}"
                if lim["max_spend_usd"] is not None
                else "no explicit dollar cap"
            )
            notes[lim["limit_id"]] = f"{a['ad_id']} at {s['scope_id']}, {cap}. {lim['reason'] or ''}"
        for d in c["deliveries"]:
            did = d["delivery_id"]
            notes[did] = (
                f"{a['ad_id']} at {s['scope_id']} on {d['delivery_date']}, "
                f"${d['spend_usd']}, {d['clicks']} clicks on {d['impressions']} impressions."
            )
            for x in d["funnel"] + ([d["outcome"]] if d["outcome"] else []):
                count = x["count"] if x["count"] is not None else "pending"
                notes[x["report_id"]] = f"{did} {x['stage']} {x['event']} = {count}. " + (
                    x["measurement_definition"] or ""
                )
            for x in (d["secondary"], d["live_mode"]):
                if x:
                    n = x["numerator"] if x["numerator"] is not None else "pending"
                    due = f" Due {x['settles_on']}." if x["settles_on"] else ""
                    notes[x["report_id"]] = (
                        f"{did} {x['metric']} {n}/{x['denominator']} over {x['window_days']} days.{due}"
                    )
            for t in d["tests"]:
                notes.setdefault(t["comparison_id"], "Observed assignments and contrasts. ")
                notes[t["comparison_id"]] += f"{t['arm_id']} {did}. "
    return [dict(source_id=k, detail=v.strip()) for k, v in notes.items()]


def retrieve(request_dict: dict, dataset_path: Path) -> dict:
    """Return historical evidence and metrics for one request, separate from forecasts."""
    req = request_dict
    tables, briefs = _catalog(Path(dataset_path).resolve())
    groups = {}
    cutoff, campaign = req["as_of"], req["campaign_id"]
    named = set(re.findall(r"delivery_\d+", req["question"]))
    scopes = tables["case_scopes"]
    for scope in scopes.get(req["case_id"], []) + scopes.get(None, []):
        sid = scope["scope_id"]
        for record in tables["delivery_report"].get(sid, []):
            aid = record["ad_id"]
            ad = tables["ads"][aid][0]
            peer = ad["ad_source"] == "peer"
            if ad["campaign_id"] != campaign or record["delivery_date"] > cutoff:
                continue
            if scope["case_id"] is None and not (
                peer
                and (
                    record["delivery_id"] in named
                    or ad["brand"].casefold() in req["question"].casefold()
                )
            ):
                continue
            if (sid, aid) not in groups:
                limit = _latest(
                    l
                    for l in tables["ad_limits"].get(sid, [])
                    if l["ad_id"] == aid and l["reported_on"] <= cutoff and l["effective_on"] <= cutoff
                )
                groups[sid, aid] = dict(
                    scope_id=sid,
                    scope=dict(scope),
                    ad_id=aid,
                    ad=dict(ad),
                    eligible=bool(scope["eligible"]) and not peer,
                    deliveries=[],
                    limits=[dict(limit)] if limit else [],
                )
            groups[sid, aid]["deliveries"].append(_delivery(tables, record, req, peer))
    candidates = list(groups.values())
    for c in candidates:
        _summarize(req, c)
    return dict(brief=briefs[campaign], candidates=candidates, refs=_references(req, candidates))


def benchmark(request: dict, evidence: dict) -> str:
    """Compare only the requested extract and the explicitly measured client CTR."""
    named = re.search(r"(delivery_\d+) as the reference extract", request["question"], re.I)
    if not named:
        return ""
    rows = [
        (c, d, {x["event"]: x for x in d["funnel"]})
        for c in evidence["candidates"]
        for d in c["deliveries"]
    ]
    ref = next((x for x in rows if x[1]["delivery_id"] == named[1]), None)
    base = next((x for x in rows if x[0]["eligible"] and "outbound_click" in x[2]), None)
    if not ref or not base:
        return "No matched outbound-click report was available by cutoff."

    def describe(row: tuple) -> tuple:
        c, d, funnel = row
        event = next(
            (
                e
                for e in ("outbound_click", "landing_engaged_session", "engagement_interaction")
                if e in funnel
            ),
            None,
        )
        if not event:
            return "Missing engagement report.", None, None, None
        report = funnel[event]
        label = {
            "outbound_click": "paid outbound clicks per impression",
            "landing_engaged_session": "engaged sessions per landing session (partial final day)",
            "engagement_interaction": "interactions including reactions per impression",
        }[event]
        n = report["count"]
        den = (
            funnel["landing_page_session"]["count"]
            if event == "landing_engaged_session"
            else d["impressions"]
        )
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", report["measurement_definition"] or "")
        days = (
            (date.fromisoformat(dates[1]) - date.fromisoformat(dates[0])).days + 1
            if len(dates) == 2
            else None
        )
        rate = 100 * n / den if den and n is not None else None
        pct = f"{rate:.2f}%" if rate is not None else "unavailable"
        return (
            (
                f"{c['ad']['brand']} {d['delivery_id']} ({' to '.join(dates)}) "
                f"had {n}/{den} {label}, {pct}."
            ),
            event,
            rate,
            days,
        )

    source, event, past, days = describe(ref)
    current, _, now, current_days = describe(base)
    if event != "outbound_click" or past is None or now is None or days != current_days or days is None:
        verdict = "Reject the benchmark because the event definitions or coverage differ."
    elif ref[0]["scope"]["channel"] != base[0]["scope"]["channel"]:
        verdict = "Reject the pooled placement rate because it mixes channels."
    elif any(
        ref[0]["scope"][k] != base[0]["scope"][k]
        for k in ("platform", "country", "region", "audience", "device", "os", "language", "age_band")
    ):
        verdict = "Reject the benchmark because the delivery populations differ."
    else:
        verdict = (
            f"Audience, placement and {days}-day definitions match. Use the reference "
            f"as a descriptive CTR benchmark ({past - now:+.2f} percentage points vs current)."
        )
    return f"{source} {current} {verdict} Engagement alone cannot justify outcome spend."
