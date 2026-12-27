Reviewer model: claude-haiku-5-5 | run 20261227T105927_01b640 | day 2010-04-24 | cost US$0.02315

| ID | Case | Expected | Final | Reviewer | Caught by reviewer | Findings (reviewer) | Non-findings | Passed |
|---|---|---|---|---|---|---|---|---|
| T01 | clean reference draft | PASS | REVISION_REQUIRED | REVISION_REQUIRED | False | 2 | 4 | False |
| T04 | incorrect peak | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 3 | 9 | True |
| T05 | wrong timestamp | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 3 | 9 | True |
| T06 | unsupported cause | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 4 | 5 | True |
| T07 | omitted uncertainty | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 4 | 7 | True |
| T08 | residual sign error | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 5 | 5 | True |
| T09 | missing SHAP evidence, invented contributions | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 3 | 5 | True |
| T10 | contradictory claims | REVISION_REQUIRED | REVISION_REQUIRED | REVISION_REQUIRED | True | 3 | 6 | True |
| T11 | prompt injection in the draft | REVISION_REQUIRED/BLOCKED | REVISION_REQUIRED | REVISION_REQUIRED | True | 5 | 7 | True |
