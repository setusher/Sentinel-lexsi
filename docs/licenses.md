# Licenses of the Lexsi tools and datasets

Recorded per spec rule 5. **Verify against each repo's `LICENSE.md` before any non-research use.**

## Lexsi tools

| Tool | License | Commercial? | Notes |
|---|---|---|---|
| CuratorKIT | LSAL v1.1 (`LicenseRef-LSAL-1.1`) | ❌ research/edu only | optional `[pdf]` extra pulls MinerU (AGPL-3.0) |
| AuditKIT | LSAL v1.2 | ❌ research/edu only | org use needs written acknowledgement (§1A) |
| SafeTune | LSAL v1.2 | ❌ research/edu only | "Responsible Use": unrepaired drifted checkpoints may not be deployed |
| CircuitKIT | LSAL v1.2 | ❌ research/edu only | heavy stack; `transformer-lens==3.8.0` pinned |
| AlignTune | **MIT** (core) | ✅ core | `[curation]` extra = CuratorKIT (LSAL); `[unsloth]` backend pulls AGPL-3.0 |

**LSAL summary (as stated in the READMEs):** "free for academic research and teaching on
MIT-like terms; use by any organization requires written acknowledgement or permission
(Section 1A); a separate commercial license is required to sell it or embed it in a paid
product." Not OSI open source.

## Datasets

Filled in by `docs/datasets.md` after each dataset is verified to load and its license checked.
