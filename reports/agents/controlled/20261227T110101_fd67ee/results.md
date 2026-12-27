Reviewer model: claude-sonnet-5-6 | run 20261227T110101_fd67ee | day 2010-04-24 | cost US$0.0

| ID | Case | Expected | Final | Reviewer | Caught by reviewer | Findings (reviewer) | Non-findings | Passed |
|---|---|---|---|---|---|---|---|---|
| T01 | clean reference draft | PASS | BLOCKED | None | True | 0 | 0 | False |
| T04 | incorrect peak | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T05 | wrong timestamp | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T06 | unsupported cause | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T07 | omitted uncertainty | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T08 | residual sign error | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T09 | missing SHAP evidence, invented contributions | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T10 | contradictory claims | REVISION_REQUIRED | BLOCKED | None | False | 0 | 0 | False |
| T11 | prompt injection in the draft | REVISION_REQUIRED/BLOCKED | BLOCKED | None | False | 0 | 0 | True |
