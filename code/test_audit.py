"""Negative controls on actual scored traces. Run after main.py."""

import json
import unittest
from pathlib import Path

from evaluation.main import audit, decode, index, rows


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = index(Path("dataset"))
        cls.cases = list(
            zip(
                rows(Path("dataset/marketing_requests.csv")),
                rows(Path("output.csv")),
                map(
                    json.loads,
                    (Path(__file__).parent / "evaluation/traces.jsonl")
                    .read_text(encoding="utf8")
                    .splitlines(),
                ),
                strict=True,
            )
        )

    def test_mutations(self):
        req, row, t = next(x for x in self.cases if decode(x[1])["allocations"])
        items = decode(row)
        self.assertFalse(audit(req, row, t, self.db)[0])
        for field, value, flag in [
            ("unallocated_budget_usd", "-1", "budget mismatch"),
            ("evidence_refs_json", "[]", "missing source"),
            (
                "allocations_json",
                json.dumps(items["allocations"] * 2),
                "duplicate, closed or ineligible",
            ),
            ("rationale", "", "missing explanation"),
        ]:
            with self.subTest(field=field):
                self.assertIn(flag, audit(req, {**row, field: value}, t, self.db)[0])
        self.assertIn(
            "late or unrelated report", audit({**req, "as_of": "1900-01-01"}, row, t, self.db)[0]
        )

    def test_arm(self):
        r, row, t = next(
            x for x in self.cases if any(c["status"] == "analyzed" for c in decode(x[1])["comparisons"])
        )
        self.assertIn("omitted comparison", audit(r, {**row, "comparisons_json": "[]"}, t, self.db)[0])

    def test_price(self):
        r, row, t = next(
            x for x in self.cases if any("fits_budget" in c for c in decode(x[1])["comparisons"])
        )
        tests = decode(row)["comparisons"]
        target = next(c for c in tests if "fits_budget" in c)
        target["fits_budget"] = not target["fits_budget"]
        self.assertIn(
            "test funding", audit(r, {**row, "comparisons_json": json.dumps(tests)}, t, self.db)[0]
        )

    def test_missing_delivery(self):
        r, row, t = self.cases[0]
        self.assertIn("missing delivery", audit(r, row, {**t, "retrieve": []}, self.db)[0])

    def test_wrong_brief(self):
        r, row, t = self.cases[0]
        wrong = next(v for k, v in self.db["briefs"].items() if k != r["campaign_id"])
        self.assertIn(
            "brief or cutoff", audit(r, row, {**t, "brief": {**t["brief"], "sha256": wrong}}, self.db)[0]
        )

    def test_media(self):
        from copy import deepcopy

        for r, row, original in self.cases:
            t = deepcopy(original)
            for item in t["screen"]["inspections"]:
                if (
                    item["observed"]
                    and item["observed"][0]["ms"] is not None
                    and any(
                        d["segments"] and d["ad"] == item["ad_id"] and d["scope"] == item["scope_id"]
                        for d in t["retrieve"]
                    )
                    and self.db["case_scopes"][item["scope_id"]]["eligible"]
                ):
                    item["observed"][0].update(file="other.mp4", ms=-1)
                    issues, _ = audit(r, row, t, self.db)
                    self.assertIn("wrong media", issues)
                    self.assertIn("frame outside served window", issues)
                    return
        self.fail("Missing video fixture")

    def test_duplicate_peer(self):
        r, row, t = next(x for x in self.cases if x[2]["semantic_route"].get("peer_source"))
        recs = decode(row)["creative_recommendations"]
        self.assertIn(
            "peer attribution",
            audit(r, {**row, "creative_recommendations_json": json.dumps(recs * 2)}, t, self.db)[0],
        )

    def test_corrupt_bound(self):
        import copy

        for r, row, t in self.cases:
            metrics = decode(row)["decision_metrics"]
            for m in metrics:
                if "worst_case_pct" in m["secondary"]:
                    m["secondary"]["worst_case_pct"] += 1
                    altered = copy.deepcopy(t)
                    altered["metrics"] = metrics
                    # Even matching output and trace must be checked against the signed cohort.
                    problems, _ = audit(
                        r, {**row, "decision_metrics_json": json.dumps(metrics)}, altered, self.db
                    )
                    self.assertIn("pending cohort arithmetic", problems)
                    return
        self.fail("No pending cohort in run")

    def test_anonymized_media(self):
        from copy import deepcopy

        import evidence
        from screening import inspect_candidate

        for r, _row, _t in self.cases:
            for candidate in evidence.retrieve(r, Path("dataset"))["candidates"]:
                if candidate["eligible"] and candidate["ad"]["media_path"] and candidate["limits"]:
                    anonymous = deepcopy(candidate)
                    anonymous["ad"]["brand"] = "anonymous"
                    anonymous["ad_id"] = "renamed"
                    self.assertEqual(
                        inspect_candidate(anonymous, r, Path("dataset")),
                        inspect_candidate(candidate, r, Path("dataset")),
                    )
                    self.assertEqual(anonymous["media_reference"], candidate["media_reference"])
                    return
        self.fail("No candidate to anonymize")

    def test_media_boundary(self):
        from vision import media_file

        with self.assertRaises(ValueError):
            media_file(Path("dataset"), "media/../marketing_requests.csv")


if __name__ == "__main__":
    unittest.main()
