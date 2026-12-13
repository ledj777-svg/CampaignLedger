"""Replay emitted CSV against immutable source records and the agent's tool trace."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable


def rows(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(data: Path) -> dict:
    db = {}
    for name, key in [
        ("delivery_report", "delivery_id"),
        ("ads", "ad_id"),
        ("case_scopes", "scope_id"),
        ("outcome_reports", "report_id"),
        ("secondary_reports", "report_id"),
        ("ad_limits", "limit_id"),
        ("video_segment_metrics", "segment_report_id"),
        ("ab_tests", "delivery_id"),
    ]:
        with closing(
            sqlite3.connect((data / (name + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True)
        ) as con:
            con.row_factory = sqlite3.Row
            db[name] = {x[key]: dict(x) for x in con.execute("SELECT * FROM " + name)}
    db["briefs"] = {}
    for p in (data / "campaign_briefs").glob("*.md"):
        text = p.read_text(encoding="utf8")
        db["briefs"][re.search(r"campaign_\d+", text)[0]] = hashlib.sha256(text.encode()).hexdigest()
    db["deliveries"] = defaultdict(list)
    for delivery in db["delivery_report"].values():
        db["deliveries"][delivery["scope_id"]].append(delivery)
    db["reports"] = db["outcome_reports"] | db["secondary_reports"]
    db["by_scope"] = defaultdict(list)
    db["by_ad"] = defaultdict(list)
    db["history"] = defaultdict(list)
    for scope in db["case_scopes"].values():
        db["by_scope"][scope["case_id"]].append(scope["scope_id"])
    for lim in db["ad_limits"].values():
        db["by_ad"][lim["scope_id"], lim["ad_id"]].append(lim)
    for report in db["reports"].values():
        db["history"][report["delivery_id"]].append(report)
    return db


def key(a: Any) -> tuple:
    return a["ad_variant_id"], a["scope"]["scope_id"]


def money(x: Any) -> int:
    return round(float(x) * 100)


def decode(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k.endswith("_json"):
            a = json.loads(v)
            if not isinstance(a, list) or not all(isinstance(item, dict) for item in a):
                raise ValueError("Invalid array " + k)
            out[k[:-5]] = a
    return out


def check_trials(
    obj: dict, check: Callable, refs: set, tests: dict, r: dict, cutoff: str, left: int
) -> None:
    analyzed = set()
    for test in obj["comparisons"]:
        cid = test["comparison_id"]
        check(len(test["arms"]) == 2 and test["varied"] and test["held_fixed"], "contrast design")
        if test["status"] == "analyzed":
            analyzed.add(cid)
            check(
                cid in refs
                and set(test["arms"]) == tests[cid]
                and all(a in test["finding"] for a in test["arms"]),
                "missing comparison evidence",
            )
        else:
            check(
                cid is None
                and len(test["varied"]) == 1
                and r["secondary_limit_pct"] + "%" in test["decision_rule"],
                "switch rule",
            )
            if re.search(r"isolate (?:the )?framing", r["question"], re.I):
                check(
                    any(re.search(r"crop|fram|zoom", v, re.I) for v in test["varied"]),
                    "wrong visual treatment",
                )
            if "estimated_cost_usd" in test:
                arm = re.search(r"at least \$(\d+) of media per arm", r["question"])
                fee = re.search(r"one-time \$(\d+)", r["question"])
                if arm:
                    check(
                        test["estimated_cost_usd"] == 2 * int(arm[1]) + (int(fee[1]) if fee else 0),
                        "arm cost",
                    )
                check(
                    money(test["available_for_test_usd"]) == left
                    and test["fits_budget"] == (money(test["estimated_cost_usd"]) <= left),
                    "test funding",
                )
            if "result_date" in test:
                date_text = re.search(r"(?:January|February|December) \d+", r["question"])[0]
                deadline = datetime.strptime(cutoff[:4] + " " + date_text, "%Y %B %d").date()
                check(
                    test["fits_deadline"] == (date.fromisoformat(test["result_date"]) <= deadline),
                    "readout deadline",
                )
                check(
                    test["fits_inventory"] == (test["available_per_arm"] >= test["sample_size_per_arm"])
                    and test["reporting_days"] > 0
                    and date.fromisoformat(test["result_date"]) > date.fromisoformat(cutoff),
                    "test timing",
                )
    check(analyzed == {cid for cid, arms in tests.items() if len(arms) == 2}, "omitted comparison")


def check_priority(
    r: dict,
    cutoff: str,
    check: Callable,
    paid: dict,
    scores: dict,
    metrics: dict,
    caps: dict,
    db: dict,
    by_scope: Counter,
    groups: dict,
    visual: dict,
    budget: int,
    left: int,
) -> None:
    shared = [
        (day, int(n) * 100)
        for day, n in re.findall(
            r"shared cap published and effective on (\S+) (?:was|is) \$(\d+)", r["question"]
        )
        if day <= cutoff
    ]
    check(not shared or sum(paid.values()) <= max(shared)[1], "shared cap")
    minimum = re.search(r"at least (\d+) confirmed outcomes", r["question"])
    for k, score in scores.items():
        if (
            score <= 0
            or not metrics[k]["secondary"]["meets_limit"]
            or not visual[k]["eligible_creative"]
            or not db["case_scopes"][k[1]]["eligible"]
        ):
            continue
        if minimum and sum(x["count"] for _, x, _ in groups[k]) < int(minimum[1]):
            check(k not in paid, "minimum evidence")
            continue
        if "Require zero live-mode misroutes" in r["question"]:
            continue
        cap = caps.get(k, {})
        if cap.get("remaining_capacity") == 0 or (
            cap.get("max_spend_usd") is not None and paid.get(k, 0) >= money(cap["max_spend_usd"])
        ):
            continue
        room = db["case_scopes"][k[1]]["max_spend_usd"]
        for other in paid.keys() & scores.keys():
            if k[1] == other[1] or room is None or by_scope[k[1]] < money(room):
                check(score <= scores[other] + 1e-9, "higher yield available")


def check_payments(
    obj: dict,
    db: dict,
    metrics: dict,
    visual: dict,
    groups: dict,
    issues: list,
    r: dict,
    cutoff: str,
    check: Callable,
    paid: dict,
    caps: dict,
    by_scope: Counter,
) -> None:
    for a in obj["allocations"]:
        k = key(a)
        sid = k[1]
        scope = db["case_scopes"][sid]
        cost = money(a["allocation_usd"])
        if k not in metrics or k not in visual or k not in groups:
            issues.append("funding without evidence")
            continue
        if "Require zero live-mode misroutes" in r["question"]:
            for d, _, _ in groups[k]:
                live = max(
                    (
                        x
                        for x in db["history"][d["delivery_id"]]
                        if x.get("metric") == "live_mode_misrouting_rate" and x["reported_on"] <= cutoff
                    ),
                    key=lambda x: x["reported_on"],
                    default=None,
                )
                check(
                    live
                    and live["numerator"] == 0
                    and live["denominator"]
                    and (live["settles_on"] or "") <= cutoff,
                    "live-mode review",
                )
        check(
            k not in paid
            and cost > 0
            and k in metrics
            and scope["eligible"]
            and visual[k]["eligible_creative"],
            "duplicate, closed or ineligible",
        )
        cap = caps.get(k, {})
        check(
            cap.get("remaining_capacity") != 0
            and (cap.get("max_spend_usd") is None or money(cap["max_spend_usd"]) >= cost),
            "ad cap",
        )
        m = metrics[k]
        check(
            m["secondary"]["meets_limit"] is True
            and m["primary"]["status"] in ("confirmed", "projected")
            and m["primary"]["value"] > 0,
            "unqualified funding",
        )
        if "booking_usd" in m["primary"]:
            check(
                cost == money(m["primary"]["booking_usd"]) and len(obj["allocations"]) == 1,
                "split block",
            )
        paid[k] = cost
        by_scope[sid] += cost
        check(
            scope["max_spend_usd"] is None or by_scope[sid] <= money(scope["max_spend_usd"]),
            "scope cap",
        )


def check_creatives(t: dict, obj: dict, check: Callable, groups: dict, db: dict, refs: set) -> dict:
    visual = {(i["ad_id"], i["scope_id"]): i for i in t["screen"]["inspections"]}
    peer_edits = [x for x in obj["creative_recommendations"] if x["element"] == "peer inspiration"]
    peer_source = t["semantic_route"].get("peer_source")
    check(
        [x["source_id"] for x in peer_edits] == ([peer_source] if peer_source else []),
        "peer attribution",
    )
    for k in groups:
        check(k in visual, "missing inspection")
        if k not in visual:
            continue
        obs = visual[k]["observed"]
        files = {Path(p).name for p in db["ads"][k[0]]["media_path"].splitlines()}
        check(bool(files) == bool(obs) and all(frame["file"] in files for frame in obs), "wrong media")
        windows = [
            db["video_segment_metrics"][i]
            for rec in t["retrieve"]
            if (rec["ad"], rec["scope"]) == k
            for i in rec["segments"]
        ]
        if windows:
            check(
                all(
                    any(w["segment_start_ms"] <= frame["ms"] < w["segment_end_ms"] for w in windows)
                    for frame in obs
                    if frame["ms"] is not None
                ),
                "frame outside served window",
            )
    for rec in obj["creative_recommendations"]:
        check(
            rec["source_id"] in refs
            and any(
                i["ad_id"] == rec["source_id"] and i["reference"] == rec["reference"]
                for i in visual.values()
            ),
            "unsupported creative",
        )
    return visual


def check_guardrail(
    s: dict,
    ds: list,
    cutoff: str,
    issues: list,
    check: Callable,
    passes: Callable,
    r: dict,
    limit: float,
) -> None:
    if s["status"] in ("confirmed", "partial_window"):
        if not all(
            x and x["numerator"] is not None and (x["settles_on"] or "") <= cutoff for _, _, x in ds
        ):
            issues.append("premature guardrail")
            return
        n, d = [sum(x[field] for _, _, x in ds) for field in ("numerator", "denominator")]
        if d <= 0:
            issues.append("missing denominator")
            return
        check(
            d
            and math.isclose(100 * n / d, s["value"])
            and (n, d) == (s["numerator"], s["denominator"]),
            "rate",
        )
        check(
            s["meets_limit"] == (passes(100 * n / d) if s["status"] == "confirmed" else None),
            "pass flag",
        )
    elif s["status"] == "projected":
        check(
            passes(100 * s["numerator"] / s["denominator"])
            and s["market_rate_pct"] <= s.get("market_limit_pct", 100),
            "rollout guardrail",
        )
    else:
        if "worst_case_pct" in s:
            counts = re.search(r"(\d+) misroutes? among the (\d+) adjudicated", r["question"])
            denominator = sum(x["denominator"] or 0 for _, _, x in ds if x)
            if counts and denominator:
                already, reviewed = map(int, counts.groups())
                upper = already + denominator - reviewed
                check(
                    0 <= already <= reviewed <= denominator
                    and s["denominator"] == denominator
                    and math.isclose(s["best_case_pct"], 100 * already / denominator)
                    and math.isclose(s["worst_case_pct"], 100 * upper / denominator)
                    and s["max_additional_misroutes"] == math.floor(limit * denominator / 100) - already
                    and s["meets_limit"] == (100 * upper <= limit * denominator),
                    "pending cohort arithmetic",
                )
            else:
                issues.append("missing cohort evidence")
        check(
            s["value"] is None
            and (
                s["meets_limit"] is None
                or ("worst_case_pct" in s and passes(s["worst_case_pct"]) == s["meets_limit"])
            ),
            "unsettled rate",
        )


def check_metrics(
    metrics: dict,
    check: Callable,
    r: dict,
    limit: float,
    groups: dict,
    issues: list,
    cutoff: str,
    caps: dict,
    scores: dict,
    passes: Callable,
) -> None:
    for k, m in metrics.items():
        p, s = m["primary"], m["secondary"]
        check(
            p["name"] == r["objective"]
            and s["name"] == r["secondary_metric"]
            and s["operator"] == r["secondary_operator"]
            and s["limit"] == limit,
            "metric definition",
        )
        ds = groups[k]
        if not ds:
            issues.append("metric without delivery")
            continue
        spend = sum(d["spend_usd"] for d, _, _ in ds)
        settled = all(
            x and x["count"] is not None and (x["settles_on"] or "") <= cutoff for _, x, _ in ds
        )
        count = sum(x["count"] for _, x, _ in ds) if settled else None
        if not settled and p["status"] == "confirmed":
            issues.append("premature primary")
            continue
        if p["status"] == "projected" and "booking_usd" in p:
            estimate = money(p["booking_usd"]) * count // money(spend)
            expected = (
                estimate
                if p["unit"] == "count"
                else estimate * p["net_unit_contribution_usd"] - p["booking_usd"]
            )
            check(
                estimate == p["projected_outcomes"]
                and math.isclose(expected, p["value"], abs_tol=0.001),
                "forecast",
            )
        if p["status"] == "confirmed":
            check(settled, "premature primary")
            if r["objective"] == "cost_per_outcome":
                check(count and math.isclose(p["value"] * count, spend, abs_tol=0.005), "unit cost")
            elif r["objective"] == "max_confirmed_outcomes":
                check(p["value"] == count, "outcome count")
            elif r["outcome_value_usd"] and "Contribution is" not in caps.get(k, {}).get("reason", ""):
                unit = float(r["outcome_value_usd"]) - float(r["incentive_cost_usd"] or 0)
                check(money(unit * count - spend) == money(p["value"]), "net value")
            if spend:
                scores[k] = (p["value"] if r["objective"] == "net_value" else count) / spend
        if p["status"] in ("pending", "unavailable"):
            check(p["value"] is None, "unknown primary")
        check_guardrail(s, ds, cutoff, issues, check, passes, r, limit)


def check_sources(
    t: dict,
    db: dict,
    r: dict,
    seen: set,
    scope_ids: set,
    cutoff: str,
    check: Callable,
    caps: dict,
    tests: dict,
    groups: dict,
    refs: set,
) -> None:
    for rec in t["retrieve"]:
        did, aid, sid = rec["delivery"], rec["ad"], rec["scope"]
        d, ad = db["delivery_report"][did], db["ads"][aid]
        peer = ad["ad_source"] == "peer"
        check(
            did not in seen
            and d["ad_id"] == aid
            and d["scope_id"] == sid
            and ad["campaign_id"] == r["campaign_id"]
            and d["delivery_date"] <= cutoff
            and (sid in scope_ids or peer),
            "wrong delivery",
        )
        seen.add(did)
        check(
            {did, sid, aid, *rec["reports"], *rec["limits"], *rec["segments"]} <= refs,
            "uncited evidence",
        )
        limits = [
            l for l in db["by_ad"][sid, aid] if max(l["reported_on"], l["effective_on"]) <= cutoff
        ]
        if limits:
            lim = max(limits, key=lambda x: (x["effective_on"], x["reported_on"]))
            check(rec["limits"] == [lim["limit_id"]], "stale cap")
            caps[aid, sid] = lim
        reports = [db["reports"][i] for i in rec["reports"]]
        for x in reports + [db["video_segment_metrics"][i] for i in rec["segments"]]:
            check(x["reported_on"] <= cutoff and x["delivery_id"] == did, "late or unrelated report")
        ab = db["ab_tests"].get(did)
        if ab and ab["reported_on"] <= cutoff:
            tests[ab["comparison_id"]].add(ab["arm_id"])
            check([ab["comparison_id"], ab["arm_id"]] in rec["arms"], "missed assignment")
        if peer or (
            not db["case_scopes"][sid]["eligible"] and not (ab and ab["reported_on"] <= cutoff)
        ):
            continue
        history = [x for x in db["history"][did] if x["reported_on"] <= cutoff]
        primary = [
            x
            for x in history
            if x.get("stage") == "outcome"
            and x["event"] == r["success_event"]
            and not re.match(
                "operational dashboard|dashboard placeholder|provisional ",
                x["measurement_definition"] or "",
                re.I,
            )
        ]
        secondary = [x for x in history if x.get("metric") == r["secondary_metric"]]
        p, s = [max(xs, key=lambda x: x["reported_on"], default=None) for xs in (primary, secondary)]
        check(all(x in reports for x in (p, s) if x), "missing latest qualifying report")
        groups[aid, sid].append((d, p, s))


def check_policy(t: dict, row: dict, refs: set, check: Callable) -> None:
    policy = t["policy"]
    choice = policy.get("choice")
    check(len(policy["history"][2:]) <= 5, "tool budget")
    if choice:
        source = choice["source_id"]
        check(
            set(choice) == {"tool", "source_id"}
            and choice["tool"] in {"review_result", "review_limit", "review_placement"},
            "invalid action",
        )
        check(source in refs and f"[{source}]" in row["rationale"], "unbound policy citation")
        check(any(i["scope"] == source for i in t["retrieve"]), "foreign scope")
    else:
        check("deterministic_fallback" in policy["history"], "missing policy outcome")


def audit(r: dict, row: dict, t: dict, db: dict) -> tuple:
    issues = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            issues.append(message)

    obj = decode(row)
    case, cutoff = r["case_id"], r["as_of"]
    check(
        t["as_of"] == cutoff
        and t["brief"]["campaign"] == r["campaign_id"]
        and t["brief"]["sha256"] == db["briefs"].get(r["campaign_id"]),
        "brief or cutoff",
    )
    refs = {x["source_id"] for x in obj["evidence_refs"] if x["detail"]}
    check(
        {case, r["campaign_id"], *re.findall(r"delivery_\d+", r["question"])} <= refs, "missing source"
    )
    check_policy(t, row, refs, check)
    scope_ids = db["by_scope"][case]
    groups, tests, caps = defaultdict(list), defaultdict(set), {}
    seen = set()
    check_sources(t, db, r, seen, scope_ids, cutoff, check, caps, tests, groups, refs)
    expected = {
        d["delivery_id"]
        for sid in scope_ids
        for d in db["deliveries"][sid]
        if d["delivery_date"] <= cutoff and db["ads"][d["ad_id"]]["campaign_id"] == r["campaign_id"]
    }
    check(expected <= seen, "missing delivery")
    metrics = {key(m): m for m in obj["decision_metrics"]}
    check(
        set(groups) == set(metrics) and len(metrics) == len(obj["decision_metrics"]), "metrics coverage"
    )
    check(
        t["metrics"] == obj["decision_metrics"] and t["compare"] == obj["comparisons"], "trace mismatch"
    )
    limit = float(r["secondary_limit_pct"])
    passes = lambda rate: rate <= limit if r["secondary_operator"] == "<=" else rate >= limit
    scores = {}
    check_metrics(metrics, check, r, limit, groups, issues, cutoff, caps, scores, passes)
    visual = check_creatives(t, obj, check, groups, db, refs)
    paid, by_scope = {}, Counter()
    left, budget = money(row["unallocated_budget_usd"]), money(r["budget_usd"])
    check_payments(obj, db, metrics, visual, groups, issues, r, cutoff, check, paid, caps, by_scope)
    check(left >= 0 and sum(paid.values()) + left == budget, "budget mismatch")
    check(
        t["solve"] == obj["allocations"]
        and money(t["unallocated"]) == left
        and row["rationale"] == t["rationale"],
        "output mismatch",
    )
    check_priority(
        r, cutoff, check, paid, scores, metrics, caps, db, by_scope, groups, visual, budget, left
    )
    check_trials(obj, check, refs, tests, r, cutoff, left)
    check(bool(row["rationale"]), "missing explanation")
    reason = (
        f"{len(seen)} deliveries through {cutoff}, {len(metrics)} metrics pairs, "
        f"{len(obj['comparisons'])} comparisons. {len(paid)} funded, USD {left / 100:.2f} held. "
        + (" / ".join(t["semantic_route"]["diagnostics"]) or "core checks")
    )
    return issues, reason


def evaluate(data: Path, out: Path, folder: Path, sample: bool = False) -> None:
    requests = rows(data / ("sample_marketing_requests.csv" if sample else "marketing_requests.csv"))
    outputs = rows(out)
    traces = [
        json.loads(line) for line in (folder / "traces.jsonl").read_text(encoding="utf8").splitlines()
    ]
    ids = [r["case_id"] for r in requests]
    if len(set(ids)) != len(ids) or any(
        [r["case_id"] for r in group] != ids for group in [outputs, traces]
    ):
        raise ValueError("Coverage, order or duplicate error")
    if list(outputs[0]) != (data / "output.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(
        ","
    ):
        raise ValueError("Header mismatch")
    db = index(data)
    examples = {r["case_id"]: r for r in rows(data / "sample_output.csv")} if sample else {}
    matches = Counter()
    verdicts, failures = [], Counter()
    for r, row, t in zip(requests, outputs, traces, strict=True):
        issues, reason = audit(r, row, t, db)
        if sample:
            wanted = {key(v): v for v in decode(examples[r["case_id"]])["decision_metrics"]}
            actual = {key(v): v for v in decode(row)["decision_metrics"]}
            if set(wanted) != set(actual):
                issues.append("sample metric membership")
            for k in wanted.keys() & actual.keys():
                for side in ("primary", "secondary"):
                    for field in (
                        "name",
                        "unit",
                        "value",
                        "status",
                        "operator",
                        "limit",
                        "meets_limit",
                    ):
                        if field not in wanted[k][side]:
                            continue
                        a, b = wanted[k][side][field], actual[k][side].get(field)
                        if a == b:
                            continue
                        if (
                            field == "value"
                            and isinstance(a, (float, int))
                            and isinstance(b, (float, int))
                            and abs(a - b) <= 0.00501
                        ):
                            continue
                        issues.append("sample " + side + " " + field)

            def statuses(x: Any) -> Counter:
                return Counter(test["status"] for test in decode(x)["comparisons"])

            if statuses(row) != statuses(examples[r["case_id"]]):
                issues.append("sample comparison coverage")

            def normalized(x: Any) -> list:
                return sorted((key(a), money(a["allocation_usd"])) for a in decode(x)["allocations"])

            if normalized(row) != normalized(examples[r["case_id"]]):
                issues.append("sample allocation")
            target = examples[r["case_id"]]
            matches["spend"] += normalized(row) == normalized(target)
            matches["comparisons"] += statuses(row) == statuses(target)
            matches["error"] += abs(
                money(row["unallocated_budget_usd"]) - money(target["unallocated_budget_usd"])
            )
            matches["metrics"] += len(wanted)
            matches["metric_cases"] += not any(
                x.startswith("sample ") and not x.startswith(("sample allocation", "sample comparison"))
                for x in issues
            )
        failures.update(set(issues))
        verdicts.append(
            f"|{r['case_id']}|{'REVIEW' if issues else 'PASS'}|{', '.join(sorted(set(issues))) or reason}|"
        )
    summary = f"{len(verdicts)} cases. {sum('|PASS|' in v for v in verdicts)} passed automated checks. Flags {dict(failures)}"
    print(summary)
    report = [
        "# CampaignLedger evaluation",
        "",
        summary,
        "",
        "Replay checks report provenance, snapshot dates, measured rates, forecast arithmetic, arm coverage, creative citations, eligibility and budget conservation. See traces.jsonl for each decision. PASS is internal consistency. It cannot establish hidden label accuracy, visual semantics, causal validity or global optimality.",
        "",
        "|Case|Verdict|Checks or flags|",
        "|---|---|---|",
        *verdicts,
    ]
    if sample:
        n = len(outputs)
        detail = f"Worked examples ({n}): allocation matches {matches['spend']}/{n}, absolute unallocated error USD {matches['error'] / 100:.2f}, comparison status counts agree {matches['comparisons']}/{n}, metric checks pass {matches['metric_cases']}/{n} ({matches['metrics']} reference pairs)."
        print(detail)
        report.extend(["", detail])
        (folder / "worked.md").write_text(detail, encoding="utf8")
    elif Path("sample_eval/worked.md").exists():
        report.extend(
            ["", "## Previous sample run", Path("sample_eval/worked.md").read_text(encoding="utf8")]
        )
    (folder / "evaluation.md").write_text("\n".join(report) + "\n", encoding="utf8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    evaluate(Path("dataset"), Path("output.csv"), Path(__file__).resolve().parent)
