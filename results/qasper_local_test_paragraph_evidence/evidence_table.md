# QASPER paragraph-projected evidence evaluation

Full test split: 1451 questions. Common parseable subset: 1407 questions.

| Method | Original exact text, all (%) | Projected, all* (%) | Exact text, common (%) | Projected, common (%) | Unparseable selections |
|---|---:|---:|---:|---:|---:|
| bm25 | 21.34 | 32.17 | 21.60 | 32.43 | 17 |
| dense | 26.69 | 40.07 | 27.06 | 40.62 | 19 |
| hybrid | 23.49 | 35.93 | 23.63 | 36.27 | 21 |
| reranked | 25.52 | 38.74 | 25.92 | 39.17 | 19 |

*All-question scores use the recorded evidence selections, including any valid selections retained from partially malformed responses. The common subset excludes a question for every method if any method had an unparseable selection.

All fully present source paragraphs in selected chunks; partial windows count as unmatched predicted units; never use gold labels to select predictions.

Whitespace/hyphen normalization; exact source paragraph, or unique in-document fragment of at least 20 characters. Unmatched annotations and figures/tables remain in the denominator.

Both prediction and reference empty yields 1, as in the original evaluator.
