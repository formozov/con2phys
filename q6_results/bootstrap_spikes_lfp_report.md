# Q6: exploratory spikes-to-LFP bootstrap comparisons

Paired mouse bootstrap for 1->2, 3->2 and 3->1; 15 complete primary-cohort mice.

**Exploratory comparison of fitted GC scores, including diagnostic-warning epochs. This does not establish valid biological directionality or repair model diagnostics.**

| Direction | Mean mouse median GC | Pointwise 95% bootstrap CI |
|---|---:|---|
| 1->2 | 0.0022235 | 0.0019747 to 0.0025135 |
| 3->2 | 0.0187023 | 0.0115929 to 0.0269511 |
| 3->1 | 0.0256223 | 0.0163722 to 0.0358221 |

| A | B | Mean difference A - B | Pointwise 95% CI | Bootstrap p | Holm p | Reject at 0.05 |
|---|---|---:|---|---:|---:|---|
| 1->2 | 3->2 | -0.0164788 | -0.0248022 to -0.0093176 | 0.0115999 | 0.0231998 | True |
| 1->2 | 3->1 | -0.0233988 | -0.0336713 to -0.0140894 | 0.00448996 | 0.0134699 | True |
| 3->2 | 3->1 | -0.0069200 | -0.0106420 to -0.0036902 | 0.0142499 | 0.0231998 | True |

## Method

Use each mouse's saved median GC over fitted epochs, with equal mouse weights. Retain only complete mice across all three requested directions; preserve pairing when resampling. Primary-cohort duplicate and timing exclusions are inherited from Q6.

For each contrast, compute d_i = GC_i(A) - GC_i(B), and t = mean(d)/(sd(d)/sqrt(n)). Center d at zero, draw 100,000 paired mouse resamples with replacement, and recompute t. The two-sided approximate p value is (count(|t_null| >= |t_observed|) + 1)/(B + 1). Test seed: 6. Holm adjustment covers exactly the three pairwise contrasts requested here, as a separate exploratory family; it does not cover other Q6 analyses.

Confidence intervals use a separate uncentered paired mouse bootstrap with 100,000 resamples (seed 7), taking the 2.5th and 97.5th percentiles. These intervals are pointwise, not simultaneous or Holm-adjusted.

Assumptions: independent mice, representative sampling, finite nonzero contrast variance, and adequate approximation of the sampling distribution by the empirical mouse distribution. The procedure conditions on the saved mouse medians and does not propagate within-mouse epoch-estimation uncertainty. It cannot correct biased GC scores from inadequate VAR models. The original qualified-only analysis and its missing p values are unchanged.

## Reproduce

`python q6_bootstrap.py --resamples 100000 --seed 6 --alpha 0.05`

Inputs, mouse IDs, software versions and SHA-256 hashes: `bootstrap_spikes_lfp_config.json`.
