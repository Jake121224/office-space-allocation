# Instance-level analysis, budget protocol

The unit is the problem instance: the ten runs on each instance are averaged first, and the comparison is then made across instances. This is what Demsar (2006) recommends.

## Friedman omnibus test

11 candidate algorithms x 8 instances: chi2 = 55.00, p = 3.15e-08

excluding the toy instance game (7 instances): chi2 = 62.31, p = 1.32e-09

## Paired comparisons (unit = instance, n = 8)

| Comparison | Question | Instances where the first is better | p | Holm-adjusted | Family |
|---|---|---|---|---|---|
| SA vs IIA | which of the two single-solution algorithms is better | 7/8 | 0.03906 | - | exploratory |
| SA vs IGA | single-solution against population, best against best | 7/8 | 0.01796 | 0.03592 | primary |
| IGA vs GA | do Zhang's improvements actually work | 7/8 | 0.01796 | - | exploratory |
| IGA-Fixed vs IGA | does correcting the defects improve performance | 0/8 | 0.01796 | 0.03592 | primary |
| SA vs ABC | single-solution against artificial bee colony | 7/8 | 0.01796 | - | exploratory |
| SA vs HS | single-solution against harmony search | 7/8 | 0.01796 | - | exploratory |
| SA vs LNS | small neighbourhood against large neighbourhood | 8/8 | 0.007812 | - | exploratory |
| ALNS vs LNS | does adaptive operator selection help | 4/8 | 0.2367 | - | exploratory |
| LNS vs IGA | large neighbourhood search against the best population algorithm | 1/8 | 0.07812 | - | exploratory |
| IGA-NormOnly vs IGA | net effect of the normalisation fix alone | 0/8 | 0.01796 | 0.07184 | ablation |
| IGA-PenOnly vs IGA | net effect of the adaptive penalty alone | 2/8 | 0.7353 | 1 | ablation |
| IGA-Fixed vs IGA-NormOnly | adding the penalty on top of the normalisation fix | 4/8 | 0.7353 | 1 | ablation |
| IGA-Fixed vs IGA-PenOnly | adding the normalisation fix on top of the penalty | 0/8 | 0.01796 | 0.07184 | ablation |
| LNS-tuned vs LNS | does retuning improve LNS | 7/8 | 0.02344 | - | exploratory |
| SA vs LNS-tuned | does the tuned LNS catch up with SA | 8/8 | 0.007812 | 0.02344 | primary |

Holm correction is applied within families: the primary family holds three distinct research questions and the ablation family four follow-up questions. Exploratory comparisons report uncorrected p values and should be read with that in mind. With eight instances the smallest two-sided p Wilcoxon can return is 0.0078, so this level of analysis has limited power, and the consistency of direction (how many instances favour the first algorithm) matters as much as the p value.
