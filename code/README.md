# CampaignLedger

A local campaign decision agent for HackerRank Orchestrate, December 2026.

**What can we safely book today, and what evidence would change that decision?** Each request produces a funded plan, a cash balance, source IDs, diagnostics, and where applicable a separate test proposal. It never buys ads.

## Reproduce

Use Python 3.12 on Linux. Install curl, ffmpeg, tesseract-ocr and tesseract-ocr-eng (tested with English LSTM). Place the official [starter dataset](https://github.com/interviewstreet/hackerrank-orchestrate-december26) in dataset/ beside code/. Extract the submission ZIP into code/ if using the archive. Run commands from the parent of both folders. Use a fresh virtual environment.

    python -m pip install -r code/requirements.txt
    python code/main.py

If running directly from the flat archive in a folder with dataset/, use python main.py and omit the code/ prefix elsewhere. The first run fetches the quantized [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) encoder and tokenizer via curl and verifies both hashes before loading them. For offline use set CAMPAIGN_MODELS to a folder containing onnx/model_quantized.onnx saved as intent.onnx and tokenizer.json. Checksums are in intent.py. No API key required. Run one writer at a time in each checkout.

The command writes output.csv and runs the evaluator. See code/evaluation/traces.jsonl for one record per request, evaluation.md for verdicts and usage_report.md for inference counts and CSV checksum. A failed audit exits nonzero. For additional checks run

    python code/main.py --sample
    python code/test_audit.py
    python code/evaluation/main.py

Sample mode writes separate sample_output.csv and sample_eval/ and loads worked answers only during evaluation. Mutation tests corrupt in-memory copies of scored plans, including budget, citations, duplicate spend, rationale, cutoff, comparison coverage and price feasibility.

## How the decision works

1. MiniLM embeds the question alongside seven diagnostic prompts in batches of 16. Cosine similarity prioritizes a supporting calculation that has evidence, such as funnel losses or the number of adverse reclassifications the service limit could absorb. Explicit placement and funnel questions retain priority. The encoder selects analysis, while financial authorization uses exact constraints.
2. Read-only SQLite tools connect case scopes to deliveries, outcomes, audits, caps, comparisons and segment records. The campaign brief is retrieved and fingerprinted. Structured request fields define the objective, qualifying event and limit. New snapshots replace old ones. Pending observations remain unknown. A fixed-cohort worst case can authorize spend only when explicitly requested and provable.
3. FFmpeg extracts frames in the supplied time windows. Pillow measures image properties and Tesseract recognizes text. The visual vocabulary uses human-reviewed descriptions and brand-specific cues for this inventory. Copy, CTA, crop rules and signed placement requirements affect eligibility before optimization.
4. For flexible buys, rank by confirmed outcomes or net contribution per dollar. Each dollar consumes placement, scope and overall room. Under linear response and nested caps, a higher yield can replace a lower one wherever capacity remains. For indivisible quotes, floor projected outcomes and compare whole bookings. For linked offers enumerate the allowed combinations and check pooled and local rates.
5. Reconstruct assigned arms, isolate copy or language changes only when supported, and distinguish refills from an original cohort. Proposed experiments have separate media, setup, enrollment and reporting checks where supplied. They never consume today's rollout balance.
6. An independent replay reads CSV, traces and the original tables. It checks source membership, latest reports, metric math, selected caps, higher-yield alternatives for ordinary flexible plans, guardrails, comparison arms, citation alignment and test feasibility. The sample comparison tests allocation amounts by variant and scope.

## Coverage and peer selection

The encoder also ranks unique peer captions against a query combining the brief and the request. A similarity score selects one source for inspiration. A separate check of definitions, populations, channels and time windows determines whether a named comparison can support a performance benchmark. No peer can receive funds.

The trace keeps closed scopes for reproducibility. The decision table includes eligible alternatives and campaign ads needed to reconstruct registered arms, including ineligible refills. The evaluator independently enumerates scoped deliveries, binds brief hashes to campaign IDs and verifies that frame observations fall within reported playback windows. Sample checks include exact placement membership, metrics within rounding tolerance, comparison counts by status and budget allocation amounts. Additional tests perturb the delivery set, campaign brief, media files, timestamps and peer attribution.

## Boundaries

This is a batch decision aid for the supplied data contract. Historical yield is a planning assumption. Changing response curves, unrelated inventories, new contract wording or different measurement rules require validation. Language templates, annotated visual cues and time anchors are inventory-specific. OCR and quantized encoder scores can vary across builds. The evaluator checks consistency and provenance, not every natural-language inference or the causal effect of an edit. A human should review creative clearance and forecasts before real spending. No real media account, payments, hosted inference or user-facing web service is connected.
