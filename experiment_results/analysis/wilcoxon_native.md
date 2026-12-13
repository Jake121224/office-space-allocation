# Paired Wilcoxon signed-rank tests, native protocol

Null hypothesis: the two algorithms' penalty distributions do not differ.
The significance level is 0.05; p < 0.05 means the difference is unlikely
to be random variation.

Pairing: the two results with the same (instance, run index) form a pair,
because the design gives them the same initial solution.

## SA vs IIA

**Question: which of the two single-solution algorithms is better**

| Scope | Pairs | mean SA | mean IIA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 1790.1 | 1443.7 | 3.869e-06 | **IIA significantly better** |
| game | 10 | 55.3 | 153.6 | 0.02043 | **SA significantly better** |
| nott | 10 | 2560.4 | 2338.5 | 0.5566 | no significant difference |
| p000_n025 | 10 | 1943.3 | 1583.8 | 0.08398 | no significant difference |
| p025_n000 | 10 | 1856.0 | 1421.7 | 0.005859 | **IIA significantly better** |
| s000_v000 | 10 | 1989.8 | 1512.2 | 0.03711 | **IIA significantly better** |
| s000_v100 | 10 | 1892.8 | 1478.7 | 0.06445 | no significant difference |
| s100_v000 | 10 | 1905.4 | 1483.3 | 0.01367 | **IIA significantly better** |
| s100_v100 | 10 | 2117.8 | 1577.6 | 0.02734 | **IIA significantly better** |

## SA vs IGA

**Question: single-solution against population, best against best**

| Scope | Pairs | mean SA | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 1790.1 | 2612.1 | 1.004e-12 | **SA significantly better** |
| game | 10 | 55.3 | 47.5 | 0.06789 | no significant difference |
| nott | 10 | 2560.4 | 4834.1 | 0.003906 | **SA significantly better** |
| p000_n025 | 10 | 1943.3 | 2747.8 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 1856.0 | 2504.3 | 0.003906 | **SA significantly better** |
| s000_v000 | 10 | 1989.8 | 2778.3 | 0.005859 | **SA significantly better** |
| s000_v100 | 10 | 1892.8 | 2854.7 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 1905.4 | 2513.2 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 2117.8 | 2617.1 | 0.02734 | **SA significantly better** |

## IGA vs GA

**Question: do Zhang's improvements actually work**

| Scope | Pairs | mean IGA | mean GA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 2612.1 | 4045.5 | 1.233e-12 | **IGA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 4834.1 | 6811.2 | 0.01953 | **IGA significantly better** |
| p000_n025 | 10 | 2747.8 | 4021.9 | 0.001953 | **IGA significantly better** |
| p025_n000 | 10 | 2504.3 | 4301.2 | 0.001953 | **IGA significantly better** |
| s000_v000 | 10 | 2778.3 | 3825.3 | 0.003906 | **IGA significantly better** |
| s000_v100 | 10 | 2854.7 | 4217.2 | 0.003906 | **IGA significantly better** |
| s100_v000 | 10 | 2513.2 | 4410.2 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 2617.1 | 4729.5 | 0.001953 | **IGA significantly better** |

## IGA-Fixed vs IGA

**Question: does correcting the defects improve performance**

| Scope | Pairs | mean IGA-Fixed | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3834.9 | 2612.1 | 5.542e-12 | **IGA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 5464.1 | 4834.1 | 0.1934 | no significant difference |
| p000_n025 | 10 | 4388.1 | 2747.8 | 0.001953 | **IGA significantly better** |
| p025_n000 | 10 | 4170.7 | 2504.3 | 0.003906 | **IGA significantly better** |
| s000_v000 | 10 | 4000.8 | 2778.3 | 0.001953 | **IGA significantly better** |
| s000_v100 | 10 | 4468.8 | 2854.7 | 0.001953 | **IGA significantly better** |
| s100_v000 | 10 | 4056.8 | 2513.2 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 4082.2 | 2617.1 | 0.001953 | **IGA significantly better** |

## SA vs ABC

**Question: single-solution against artificial bee colony**

| Scope | Pairs | mean SA | mean ABC | p | Verdict |
|---|---|---|---|---|---|

## SA vs HS

**Question: single-solution against harmony search**

| Scope | Pairs | mean SA | mean HS | p | Verdict |
|---|---|---|---|---|---|

## SA vs LNS

**Question: small neighbourhood against large neighbourhood**

| Scope | Pairs | mean SA | mean LNS | p | Verdict |
|---|---|---|---|---|---|

## ALNS vs LNS

**Question: does adaptive operator selection help**

| Scope | Pairs | mean ALNS | mean LNS | p | Verdict |
|---|---|---|---|---|---|

## LNS vs IGA

**Question: large neighbourhood search against the best population algorithm**

| Scope | Pairs | mean LNS | mean IGA | p | Verdict |
|---|---|---|---|---|---|

## IGA-NormOnly vs IGA

**Question: net effect of the normalisation fix alone**

| Scope | Pairs | mean IGA-NormOnly | mean IGA | p | Verdict |
|---|---|---|---|---|---|

## IGA-PenOnly vs IGA

**Question: net effect of the adaptive penalty alone**

| Scope | Pairs | mean IGA-PenOnly | mean IGA | p | Verdict |
|---|---|---|---|---|---|

## IGA-Fixed vs IGA-NormOnly

**Question: adding the penalty on top of the normalisation fix**

| Scope | Pairs | mean IGA-Fixed | mean IGA-NormOnly | p | Verdict |
|---|---|---|---|---|---|

## IGA-Fixed vs IGA-PenOnly

**Question: adding the normalisation fix on top of the penalty**

| Scope | Pairs | mean IGA-Fixed | mean IGA-PenOnly | p | Verdict |
|---|---|---|---|---|---|

## LNS-tuned vs LNS

**Question: does retuning improve LNS**

| Scope | Pairs | mean LNS-tuned | mean LNS | p | Verdict |
|---|---|---|---|---|---|

## SA vs LNS-tuned

**Question: does the tuned LNS catch up with SA**

| Scope | Pairs | mean SA | mean LNS-tuned | p | Verdict |
|---|---|---|---|---|---|

