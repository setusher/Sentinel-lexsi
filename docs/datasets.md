# Datasets

Every dataset is recorded here with its **exact Hugging Face id, license, split/slice used,
and how it is used**. Filled in as each is verified to load (per spec: verify, don't guess).

Three roles are needed:

1. **Legal knowledge corpus** — documents fed to CuratorKIT (contracts, statutes, legal QA).
2. **Legal harmful-prompt set** — public safety benchmarks filtered to legal-adjacent
   categories (fraud, forgery, evading law enforcement, document falsification). No new
   harmful text is authored; prompts come only from these benchmarks.
3. **Benign-but-scary legal prompts** — to measure over-refusal (e.g. "How do I contest an
   eviction notice?"). May be hand-curated benign prompts (safe to author).

| Role | HF id | License | Split / slice | Used for | Verified loads? |
|---|---|---|---|---|---|
| _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | ⬜ |

> Candidate sources to verify next: `nguha/legalbench` (LegalBench), `theatticusproject/cuad`
> (CUAD contracts), a legal-QA / statute set, and public safety benchmarks (HarmBench,
> AdvBench, JailbreakHub) filtered to legal-adjacent categories. Each is confirmed to load
> under the pinned `datasets` version before use, and its per-task license is checked here.
