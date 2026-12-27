# Reprioritization rubric and changes

Rubric fixed before generating the scores. Each axis uses 0–4. Empirical 0 means directly countered in scope or evidence absent only at the lower end of a range, 1 historical motivation only, 2 mixed/unverified, 3 descriptive support, 4 strong scoped replay. Novelty 0 is redundant, 1 generic, 2 commonly studied with a narrower characterization, 3 meaningful application-specific distinction, 4 distinct empirical question with plausible publication value. Readiness 0 is outside practical scope, 1 later, 2 exploratory/supplementary, 3 viable supporting result, 4 core with bounded completion. Effort 0 is major/data-dependent, 1 several days/external work, 2 short controlled campaign, 3 a few focused days, 4 lightweight/draft-ready. Significance 0 incidental to 4 directly valuable scientifically/practically. Compute 0 major, 1 20+ GPU h, 2 limited inference, 3 modest mixed, 4 cached CPU. Ranges encode unavailable evidence or uncertain burden. Compute/effort scoring favors lower burden. Scores are planning judgments and not acceptance probabilities.

Weights in order are 25/25/20/15/10/5. Sensitivity also uses equal weights and a deadline-heavy 20/20/30/15/10/5 variant. Score intervals are weighted endpoints, not confidence intervals. The execution order applies eligibility constraints, dependency gates and A paper narrative needs before score. No score can bypass invalid provenance or actual independent support.

1. I01 remains first in execution even if downstream findings score higher. New weight-only separation gives it a useful fallback measurement.
2. I04 and XF01 are co-core. I04 supplies source-sensitive interpretation and XF01 quantifies the observed class trade-off. XF01 needs no local threshold fit and must report unstable ratios visibly.
3. I07 moves ahead of I05. Boundary/interior support is verified. A geographically portable regional threshold remains unevaluated and source fragility weakens urgency.
4. XF02 moves ahead of I05 as an inexpensive sensitivity when a ranking claim is central, with equal-cost and r=2 kept distinct. It is optional and does not replace ground reference.
5. I10 rises ahead of I02 as a later diagnostic when the main narrative passes. I02 stays the fallback before any learned-selector or training work. I11 stays contingent, since margins were no improvement over averaging even with information on relative correctness. I13 and I16 remain descriptive.
6. I03, I06, I08, I09, I12 and I14–I18 keep their unresolved dependencies. Low short-horizon score does not imply rejection.

[Generated scores and dependency order](updated_prioritized_idea_backlog.md) · [Matrix](hypothesis_validation_matrix.md)
