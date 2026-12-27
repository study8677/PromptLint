# Metrics

The evaluator measures consistency and adherence. Agreement between models cannot establish factual correctness.

| Measure | Weight | Calculation |
| --- | ---: | --- |
| Constraint adherence | 0.3 | Mean of per-run weighted constraint scores. Failed runs contribute zero. |
| Cross-model consistency | 0.3 | Compare distinct provider/model pairs with identical temperature, top_p, max_tokens and seed. |
| Cross-temperature stability | 0.2 | Compare distinct temperatures for the same provider/model, top_p, max_tokens and seed. |
| Task alignment | 0.1 | Fraction matching prompt metadata `expected_format`. Failed runs contribute zero. |
| Success rate | 0.1 | Successful generations divided by attempted generations. |

Only successful outputs enter comparisons. Each group averages all eligible pairs, then groups receive equal weight. A higher tier denotes a larger model and controls result order. All tiers have equal scoring weight.

A comparison without a valid pair, adherence without positive-weight constraints, or alignment without an expected format has `has_signal: false` and weight zero. The aggregator skips those measures. If all runs fail, the overall score is zero.

## Pair similarity

Text similarity combines character sequence similarity (50%), token Jaccard similarity (30%) and structural similarity (20%). Structure covers line lengths and counts, bullets, numbered lines, JSON and code blocks. If either text exceeds 8,192 characters, the sequence term uses character frequency overlap, which ignores order.

For two finite embeddings of equal dimensions, the score is `0.7 * cosine + 0.3 * text_similarity`. Cosine is clipped to [0, 1], with zero for a zero vector. Missing or incompatible vectors use text alone. Dimension mismatches appear in measure details. A failed embedding batch leaves generation results intact and records `embedding_error` in the affected run metadata.

## Aggregation

Positive-weight measures use a weighted geometric mean with a score floor of 1e-6, except that zero success forces zero overall. The stability multiplier is `1 - min(0.3, 0.4 * (max_score - min_score))`. Constraint adherence below 0.7 applies a further multiplier of 0.85. Run details include weights and penalties.
