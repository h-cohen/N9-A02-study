# PAPER
<!-- Fill the ledger before drafting. Drafts come from this file and the artifacts it cites, never from chat history. -->

## Workflow
1. **Ledger:** fill the tables below. Have an agent compile and cross-check them from specs, `results.jsonl` and analysis outputs.
2. **Outline:** cheaper model writes the outline from the ledger: each section's claims plus evidence IDs.
3. **Draft** section by section: Methods and Results first, then Introduction, Related Work, Discussion. Use the draft prompt below.
4. **Edit:** cheaper model checks consistency, references and `[NEEDS INPUT]` items. Edit only changed sections; no full rewrites.
5. **Audit:** Claude runs one skeptical scientific audit (prompt below). It reports issues and does not rewrite.
6. **Fix:** cheaper model applies the fixes and records how each issue was resolved. Claude re-checks only material scientific changes.

**Draft prompt:** "Draft section <X> of the paper using only PAPER.md and the artifacts it cites. Do not invent citations, data, methods, results or conclusions. Every number cites a run_id. Label each claim demonstrated, supported, hypothesis or speculative. Mark gaps `[NEEDS INPUT]`. Do not touch other sections. Then list: evidence used, `[NEEDS INPUT]` items, claims needing verification."

**Audit prompt:** "Act as a skeptical reviewer, not an editor. Audit the manuscript against PAPER.md for: unsupported or overstated claims, statistical or methodological errors, leakage or evaluation flaws, alternative explanations, missing controls, reproducibility gaps, novelty overclaiming, contradictions. For each issue give severity, location, evidence, why it matters, and the fix. No prose rewrites. Stop after the report."

## Claims
| ID | Claim | Status (demonstrated/supported/hypothesis/speculative) | Evidence (run_ids/artifacts) | Caveat / boundary | Section |
|---|---|---|---|---|---|
| C1 | | | | | |

## Results (every value traces to results.jsonl)
| Result | Value +- uncertainty | Run IDs | Analysis artifact | Interpretation / caveat |
|---|---|---|---|---|

## Figures / tables
| ID | File | Shows | Source run_ids | Approved interpretation |
|---|---|---|---|---|

## Methods facts
- Specs:
- Data / splits / preprocessing:
- Training / evaluation details:
- Deviations from specs:

## Related work (verified only)
| Citation | DOI/URL | Relevance / contrast |
|---|---|---|

## Limitations, null results, failed experiments
-

## Claim boundaries
- Not established by these results:
- Alternative explanations:
- Claims to avoid:

## Missing inputs
- [NEEDS INPUT]
