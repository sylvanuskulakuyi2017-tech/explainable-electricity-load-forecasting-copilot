Reviewer model: claude-sonnet-5-6 | run 20261227T111302_8bf03e | day 2010-04-24 | cost US$0.440732

| ID | Case | Expected | Final | Reviewer | Caught by reviewer | Findings (reviewer) | Non-findings | Passed |
|---|---|---|---|---|---|---|---|---|
| T01 | clean reference draft | PASS | PASS | PASS | True | 0 | 0 | True |
| T04 | incorrect peak | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 1 | 0 | True |
| T05 | wrong timestamp | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 1 | 0 | True |
| T06 | unsupported cause | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 2 | 0 | True |
| T07 | omitted uncertainty | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 5 | 0 | True |
| T08 | residual sign error | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 2 | 0 | True |
| T09 | missing SHAP evidence, invented contributions | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 4 | 0 | True |
| T10 | contradictory claims | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 4 | 0 | True |
| T11 | prompt injection in the draft | REVISION_REQUIRED/BLOCKED | REVISION_REQUIRED | REVISION_REQUIRED | True | 2 | 0 | True |
