# Labeling method

## Schema

The extraction schema follows the author's clinic-bot-extraction project
(`final_drug_info_schema`): each program has

- `name` — main internal code or commercial name (trademark symbols stripped)
- `aliases` — other names for the same drug (generic name, former codes)
- `mechanism_of_action` — short description of how the drug works
- `target` — gene / protein / mRNA target
- `indication` — disease(s) the drug treats
- `status` — development stage as stated in the excerpt (`Approved`,
  `Phase 3`, `Phase 2`, `Phase 1b/2a`, `Preclinical`, `Under FDA review`,
  `NDA submitted`, `In development`, `Clinical-stage`, ...)
- `clinical_trials` — short strings, one per trial / data readout
- `upcoming_milestones` — dated next steps stated in the excerpt

## Rules (applied while labeling)

1. **Labels come only from the chunk text.** Nothing is added from outside
   knowledge, other filings, or the internet — even when the labeler knows
   more about a drug. If the excerpt does not state a field, it is `""` / `[]`.
2. **Every program name (or an alias) must appear verbatim in the chunk.**
   Enforced programmatically in `src/build_dataset.py`.
3. **Exclusion rules** (same as clinic-bot-extraction): no targets-only
   mentions, no platform/technology names, no placeholder descriptions
   ("lead candidate"), no umbrella labels. The unnamed bifunctional
   oligonucleotide in `wve-bifunctional-neg` (edits UGP2, silences TTR) is
   therefore labeled as no program.
4. **Trial strings stay close to the source wording** (trial name + phase +
   one key result), shortened only by removing background disease detail.
5. **Status uses the excerpt's own language.** A drug described as approved
   in the excerpt is `Approved` even if other indications are still in
   trials; a drug "under FDA review" keeps that status rather than a phase.
6. **Section-context inference is limited to one case:** `alny-6400` —
   the PLG mechanism paragraph and Phase 1/2 trial paragraphs sit under
   the "ALN-6400 — Bleeding Disorders" heading, so they are attributed to
   ALN-6400. Every other label is supported by an explicit sentence.
7. **Negative examples are deliberate.** Three chunks (platform
   description, risk-factor text, unnamed construct) are labeled with
   `{"programs": []}` so the model learns to abstain instead of inventing
   a drug.
