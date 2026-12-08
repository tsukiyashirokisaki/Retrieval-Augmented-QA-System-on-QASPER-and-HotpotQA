# QASPER paragraph-projected evidence evaluation

Full validation: 1005 questions. Common parseable subset: 971 questions.

| Method | Original exact text, all (%) | Projected, all* (%) | Exact text, common (%) | Projected, common (%) | Unparseable selections |
|---|---:|---:|---:|---:|---:|
| bm25 | 22.13 | 29.90 | 22.70 | 30.27 | 13 |
| dense | 26.71 | 36.64 | 26.92 | 36.73 | 12 |
| hybrid | 23.91 | 33.38 | 24.64 | 34.06 | 17 |
| reranked | 25.99 | 35.57 | 26.54 | 35.95 | 13 |

*For comparability to the original summary, all-question projected scores treat unparseable selections as empty. The common subset excludes a question for every method if any method had an unparseable selection.

All fully present source paragraphs in selected chunks; partial windows count as unmatched predicted units; never use gold labels to select predictions.

Whitespace/hyphen normalization; exact source paragraph, or unique in-document fragment of at least 20 characters. Unmatched annotations and figures/tables remain in the denominator.

Both prediction and reference empty yields 1, as in the original evaluator.
