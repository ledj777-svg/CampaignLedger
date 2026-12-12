"""Negative controls on actual scored traces. Run after main.py."""
import json
import unittest
from pathlib import Path
from evaluation.main import audit, rows, index, decode


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = index(Path("dataset"))
        cls.cases = list(zip(rows(Path("dataset/marketing_requests.csv")),rows(Path("output.csv")),
                             map(json.loads,(Path(__file__).parent/"evaluation/traces.jsonl").read_text(encoding="utf8").splitlines()),strict=True))

    def test_mutations(self):
        req,row,t = next(x for x in self.cases if decode(x[1])["allocations"])
        items = decode(row)
        self.assertFalse(audit(req,row,t,self.db)[0])
        for field,value,flag in [
            ("unallocated_budget_usd","-1","budget mismatch"),
            ("evidence_refs_json","[]","missing source"),
            ("allocations_json",json.dumps(items["allocations"]*2),"duplicate, closed or ineligible"),
            ("rationale","", "missing explanation")]:
            with self.subTest(field=field):
                self.assertIn(flag,audit(req,{**row,field:value},t,self.db)[0])
        self.assertIn("late or unrelated report",audit({**req,"as_of":"1900-01-01"},row,t,self.db)[0])

    def test_arm(self):
        r,row,t = next(x for x in self.cases if any(c["status"]=="analyzed" for c in decode(x[1])["comparisons"]))
        self.assertIn("omitted comparison",audit(r,{**row,"comparisons_json":"[]"},t,self.db)[0])

    def test_price(self):
        r,row,t = next(x for x in self.cases if any("fits_budget" in c for c in decode(x[1])["comparisons"]))
        tests = decode(row)["comparisons"]
        target = next(c for c in tests if "fits_budget" in c)
        target["fits_budget"] = not target["fits_budget"]
        self.assertIn("test funding",audit(r,{**row,"comparisons_json":json.dumps(tests)},t,self.db)[0])


if __name__=="__main__":
    unittest.main()
