# CampaignLedger

A local campaign decision agent for HackerRank Orchestrate, December 2026.

**What can we safely book today, and what evidence would change that decision?** Each request produces a funded plan, a cash balance, source IDs, diagnostics, and where applicable a separate test proposal. It never buys ads.

## Reproduce

Use Python 3.12 on Linux. Install curl, ffmpeg, tesseract-ocr and tesseract-ocr-eng (tested with English LSTM). Place the official [starter dataset](https://github.com/interviewstreet/hackerrank-orchestrate-december26) in dataset/ beside code/. Extract the submission ZIP into code/ if using the archive. Run commands from the parent of both folders. Use a fresh virtual environment.

    python -m pip install -r code/requirements.txt
    python code/main.py --sample
    python code/main.py

If running directly from the flat archive in a folder with dataset/, use python main.py and omit the code/ prefix elsewhere. The first run downloads about 305 MiB of weights and tokenizers using curl. It verifies all seven SHA-256 digests. Use a single writer per checkout. No API key or hosted model service is required.

For offline inference, prepare the following files in one directory before running the agent and set CAMPAIGN_MODELS to its absolute path. The default cache is ~/.cache/campaignledger. Populate it on a connected system by running the following command from the code directory after installing requirements.

    python -c "import intent, vision, agent; agent.load_model(); [intent.verified(n) for n in intent.FILES]; [vision.model(n[5:]) for n in vision.FILES]"

|Model source|Remote file|Local cache name|
|---|---|---|
|[MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2)|onnx/model_quantized.onnx|intent.onnx|
|MiniLM|tokenizer.json|tokenizer.json|
|[CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32)|onnx/vision_model_quantized.onnx|clip_vision_model_quantized.onnx|
|CLIP|onnx/text_model_quantized.onnx|clip_text_model_quantized.onnx|
|CLIP|tokenizer.json|clip_tokenizer.json|
|[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)|onnx/model_quantized.onnx|smol_model_quantized.onnx|
|SmolLM2|tokenizer.json|smol_tokenizer.json|

The model cache is excluded from the submission. Install the system binaries separately. Missing or corrupted MiniLM or CLIP weights stop execution. A language policy failure is recorded and leaves the deterministic explanation or treatment in place.

The command writes output.csv and runs the evaluator. See code/evaluation/traces.jsonl for one record per request, evaluation.md for verdicts and usage_report.md for inference counts and CSV checksum. A failed audit exits nonzero. For additional checks run

    python code/main.py --sample
    python code/test_audit.py
    python code/evaluation/main.py

Sample mode writes separate sample_output.csv and sample_eval/ and loads worked answers only during evaluation. Mutation tests corrupt in-memory copies of scored plans, including budget, citations, duplicate spend, rationale, cutoff, comparison coverage and price feasibility.

## Bounded local policy

The caller binds the campaign brief and retrieves the dated evidence before batching MiniLM inference. The remaining loop in agent.py allows five transitions. Media inspection and budget solving are required. SmolLM2 then chooses a result, guardrail or placement review. The comparison tool runs next. Where a proposed experiment has two supported phrasings, the fifth step selects between them. No remote endpoint or API key is used.

The language model performs constrained decoding. Each call returns one action token selected from an allowed set using next-token logits. Python renders the final text from source fields. The model does not write arbitrary prose, plan the mandatory tool order, change money or invent a source ID. The caller binds the review to a retrieved scope and validates it with a strict Pydantic schema. The evaluator checks that the source is both cited and retrieved. Text sent to the language policy is escaped, delimited and truncated at 100 characters per field. Delimiters alone cannot guarantee safety. The model has no write access to the allocation table.

A shared policy allowance begins after the solver. Its default is 30 seconds. Local inference uses a cancellation timer and retries transient I/O errors with short exponential delays. Model loading and media processing have separate timing and are outside this inference limit. See .env.example for optional shell variables. The program reads the environment directly.

The local .campaign-cache folder stores the model manifest and prompt digest as the filename, with prompt, selected symbol, token counts and zero API cost in each record. Treat it as sensitive. Keep it outside the archive. To measure fresh calls, use an empty CAMPAIGN_CACHE folder. Warm cache runs will report fewer calls. Decoding is greedy. Numerical variation across runtimes, OCR differences, timeouts or cache state may change wording or diagnostics. Visual screening can also affect eligibility.

Run sample mode before the scored batch in the same clean checkout to include the previous worked-example report. Agreement on comparison counts by status does not judge the meaning of every test. The evaluator separately checks design fields, timing, cost, arm coverage and a framing-specific regression. Worked answers never enter inference.

## How the decision works

1. MiniLM embeds the question alongside seven diagnostic prompts in batches of 16. Cosine similarity prioritizes a supporting calculation that has evidence, such as funnel losses or the number of adverse reclassifications the service limit could absorb. Explicit placement and funnel questions retain priority. The encoder selects analysis, while financial authorization uses exact constraints.
2. Read-only SQLite tools connect case scopes to deliveries, outcomes, audits, caps, comparisons and segment records. The campaign brief is retrieved and fingerprinted. Structured request fields define the objective, qualifying event and limit. New snapshots replace old ones. Pending observations remain unknown. A fixed-cohort worst case can authorize spend only when explicitly requested and provable.
3. CLIP ranks actual served images and sampled video frames against a placement clause or the ad copy. OCR corroborates words from the supplied text. Explicit format, language, crop, duration and document conditions constrain the ranking. See the visual review section below.
4. For flexible buys, rank by confirmed outcomes or net contribution per dollar. Each dollar consumes placement, scope and overall room. Under linear response and nested caps, a higher yield can replace a lower one wherever capacity remains. For indivisible quotes, floor projected outcomes and compare whole bookings. For linked offers enumerate the allowed combinations and check pooled and local rates.
5. Reconstruct assigned arms, isolate copy or language changes only when supported, and distinguish refills from an original cohort. Proposed experiments have separate media, setup, enrollment and reporting checks where supplied. They never consume today's rollout balance.
6. An independent replay reads CSV, traces and the original tables. It checks source membership, latest reports, metric math, selected caps, higher-yield alternatives for ordinary flexible plans, guardrails, comparison arms, citation alignment and test feasibility. The sample comparison tests allocation amounts by variant and scope.

## Coverage and peer selection

The encoder also ranks unique peer captions against a query combining the brief and the request. A similarity score selects one source for inspiration. A separate check of definitions, populations, channels and time windows determines whether a named comparison can support a performance benchmark. No peer can receive funds.

The trace keeps closed scopes for reproducibility. The decision table includes eligible alternatives and campaign ads needed to reconstruct registered arms, including ineligible refills. The evaluator independently enumerates scoped deliveries, binds brief hashes to campaign IDs and verifies that frame observations fall within reported playback windows. Sample checks include exact placement membership, metrics within rounding tolerance, comparison counts by status and budget allocation amounts. Additional tests perturb the delivery set, campaign brief, media files, timestamps and peer attribution.

## Visual review and decision evidence

vision.py reads every gallery card and one midpoint per reported playback interval. When no segment record exists, the fallback is a half-second sample. A second crop supports cover inspection. Model input uses aspect-preserving padding and CLIP normalization. screening.py extracts a positive visual query and combines CLIP cosine similarity with bounded lexical signals. Distinct formats, filenames and brands are never used as lookup keys for winning decisions. The comparison is relative within an explicitly constrained placement. Exact ties are held. The trace records the query, similarity, checks, score and frame positions. Raw OCR transcripts stay out of the submitted rows. Only recognized words also present in the supplied text are quoted.

CLIP is a contrastive vision-language encoder. It produces embeddings, with no generated prose or billed output tokens. edits.py derives an experimental treatment from the requested change or the client’s own message. Explanations use measured contrasts and evidence-selected diagnostics. This separation keeps budget approval independent of generated text. For pending routing audits, the evaluator recomputes both endpoints using adjudicated events, remaining checkouts and the fixed denominator. A mutation test corrupts both the trace and the answer together to verify that replay still catches the error.

## Boundaries

This is a batch decision aid for the supplied data contract. Historical yield is a planning assumption. Changing response curves, unrelated inventories, new contract wording or different measurement rules require validation. The query parser and experiment wording are designed around the supplied contract language. Similarity is a ranking signal, not proof that a scene or a legal disclosure is present. A single frame can miss a short event and a top-ranked creative can still be a poor fit. OCR and quantized encoder scores can vary across builds. The evaluator checks consistency and provenance, not every natural-language inference or the causal effect of an edit. A human should review creative clearance and forecasts before real spending. No real media account, payments, hosted inference or user-facing web service is connected.
