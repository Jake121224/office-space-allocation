# Paired Wilcoxon signed-rank tests, budget protocol

Null hypothesis: the two algorithms' penalty distributions do not differ.
The significance level is 0.05; p < 0.05 means the difference is unlikely
to be random variation.

Pairing: the two results with the same (instance, run index) form a pair,
because the design gives them the same initial solution.

## SA vs IIA

**Question: which of the two single-solution algorithms is better**

| Scope | Pairs | mean SA | mean IIA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 915.6 | 0.08026 | no significant difference |
| game | 10 | 47.5 | 153.6 | 0.01715 | **SA significantly better** |
| nott | 10 | 1054.0 | 1121.6 | 0.625 | no significant difference |
| p000_n025 | 10 | 952.8 | 1151.3 | 0.2324 | no significant difference |
| p025_n000 | 10 | 833.5 | 882.2 | 1 | no significant difference |
| s000_v000 | 10 | 735.3 | 943.8 | 0.2324 | no significant difference |
| s000_v100 | 10 | 894.9 | 1059.7 | 0.4922 | no significant difference |
| s100_v000 | 10 | 984.2 | 929.0 | 0.9219 | no significant difference |
| s100_v100 | 10 | 1050.7 | 1083.3 | 0.9219 | no significant difference |

## SA vs IGA

**Question: single-solution against population, best against best**

| Scope | Pairs | mean SA | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 2681.0 | 3.559e-13 | **SA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 1054.0 | 4918.2 | 0.001953 | **SA significantly better** |
| p000_n025 | 10 | 952.8 | 2777.3 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 833.5 | 2583.4 | 0.001953 | **SA significantly better** |
| s000_v000 | 10 | 735.3 | 2951.2 | 0.001953 | **SA significantly better** |
| s000_v100 | 10 | 894.9 | 2938.8 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 984.2 | 2582.5 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 1050.7 | 2649.5 | 0.001953 | **SA significantly better** |

## IGA vs GA

**Question: do Zhang's improvements actually work**

| Scope | Pairs | mean IGA | mean GA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 2681.0 | 3816.2 | 2.115e-11 | **IGA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 4918.2 | 6218.2 | 0.04883 | **IGA significantly better** |
| p000_n025 | 10 | 2777.3 | 3767.1 | 0.001953 | **IGA significantly better** |
| p025_n000 | 10 | 2583.4 | 4066.0 | 0.001953 | **IGA significantly better** |
| s000_v000 | 10 | 2951.2 | 3621.8 | 0.01367 | **IGA significantly better** |
| s000_v100 | 10 | 2938.8 | 4017.8 | 0.009766 | **IGA significantly better** |
| s100_v000 | 10 | 2582.5 | 4278.0 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 2649.5 | 4512.9 | 0.001953 | **IGA significantly better** |

## IGA-Fixed vs IGA

**Question: does correcting the defects improve performance**

| Scope | Pairs | mean IGA-Fixed | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3936.3 | 2681.0 | 5.542e-12 | **IGA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 5795.6 | 4918.2 | 0.1309 | no significant difference |
| p000_n025 | 10 | 4431.5 | 2777.3 | 0.001953 | **IGA significantly better** |
| p025_n000 | 10 | 4199.2 | 2583.4 | 0.003906 | **IGA significantly better** |
| s000_v000 | 10 | 4112.7 | 2951.2 | 0.001953 | **IGA significantly better** |
| s000_v100 | 10 | 4594.2 | 2938.8 | 0.001953 | **IGA significantly better** |
| s100_v000 | 10 | 4133.2 | 2582.5 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 4176.2 | 2649.5 | 0.001953 | **IGA significantly better** |

## SA vs ABC

**Question: single-solution against artificial bee colony**

| Scope | Pairs | mean SA | mean ABC | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 5597.8 | 3.559e-13 | **SA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 1054.0 | 8890.4 | 0.001953 | **SA significantly better** |
| p000_n025 | 10 | 952.8 | 6071.5 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 833.5 | 5877.6 | 0.001953 | **SA significantly better** |
| s000_v000 | 10 | 735.3 | 6050.9 | 0.001953 | **SA significantly better** |
| s000_v100 | 10 | 894.9 | 6011.0 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 984.2 | 5852.3 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 1050.7 | 5981.5 | 0.001953 | **SA significantly better** |

## SA vs HS

**Question: single-solution against harmony search**

| Scope | Pairs | mean SA | mean HS | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 7120.6 | 3.559e-13 | **SA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 1054.0 | 11372.5 | 0.001953 | **SA significantly better** |
| p000_n025 | 10 | 952.8 | 7445.1 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 833.5 | 7700.6 | 0.001953 | **SA significantly better** |
| s000_v000 | 10 | 735.3 | 7675.6 | 0.001953 | **SA significantly better** |
| s000_v100 | 10 | 894.9 | 7892.4 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 984.2 | 7310.6 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 1050.7 | 7520.0 | 0.001953 | **SA significantly better** |

## SA vs LNS

**Question: small neighbourhood against large neighbourhood**

| Scope | Pairs | mean SA | mean LNS | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 3967.6 | 1.149e-14 | **SA significantly better** |
| game | 10 | 47.5 | 355.9 | 0.007686 | **SA significantly better** |
| nott | 10 | 1054.0 | 3186.8 | 0.001953 | **SA significantly better** |
| p000_n025 | 10 | 952.8 | 4744.7 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 833.5 | 3840.4 | 0.001953 | **SA significantly better** |
| s000_v000 | 10 | 735.3 | 4246.1 | 0.001953 | **SA significantly better** |
| s000_v100 | 10 | 894.9 | 4145.0 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 984.2 | 5799.8 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 1050.7 | 5422.3 | 0.001953 | **SA significantly better** |

## ALNS vs LNS

**Question: does adaptive operator selection help**

| Scope | Pairs | mean ALNS | mean LNS | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3787.2 | 3967.6 | 0.3721 | no significant difference |
| game | 10 | 355.9 | 355.9 | - | identical results |
| nott | 10 | 3482.9 | 3186.8 | 0.3223 | no significant difference |
| p000_n025 | 10 | 4355.7 | 4744.7 | 0.4922 | no significant difference |
| p025_n000 | 10 | 3628.6 | 3840.4 | 1 | no significant difference |
| s000_v000 | 10 | 4396.1 | 4246.1 | 0.6953 | no significant difference |
| s000_v100 | 10 | 4280.2 | 4145.0 | 0.6953 | no significant difference |
| s100_v000 | 10 | 4872.3 | 5799.8 | 0.1055 | no significant difference |
| s100_v100 | 10 | 4925.4 | 5422.3 | 0.2754 | no significant difference |

## LNS vs IGA

**Question: large neighbourhood search against the best population algorithm**

| Scope | Pairs | mean LNS | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3967.6 | 2681.0 | 2.675e-08 | **IGA significantly better** |
| game | 10 | 355.9 | 47.5 | 0.007686 | **IGA significantly better** |
| nott | 10 | 3186.8 | 4918.2 | 0.001953 | **LNS significantly better** |
| p000_n025 | 10 | 4744.7 | 2777.3 | 0.001953 | **IGA significantly better** |
| p025_n000 | 10 | 3840.4 | 2583.4 | 0.005859 | **IGA significantly better** |
| s000_v000 | 10 | 4246.1 | 2951.2 | 0.005859 | **IGA significantly better** |
| s000_v100 | 10 | 4145.0 | 2938.8 | 0.001953 | **IGA significantly better** |
| s100_v000 | 10 | 5799.8 | 2582.5 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 5422.3 | 2649.5 | 0.001953 | **IGA significantly better** |

## IGA-NormOnly vs IGA

**Question: net effect of the normalisation fix alone**

| Scope | Pairs | mean IGA-NormOnly | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3981.2 | 2681.0 | 3.55e-11 | **IGA significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 5089.9 | 4918.2 | 0.6953 | no significant difference |
| p000_n025 | 10 | 4068.5 | 2777.3 | 0.003906 | **IGA significantly better** |
| p025_n000 | 10 | 4472.3 | 2583.4 | 0.001953 | **IGA significantly better** |
| s000_v000 | 10 | 4339.1 | 2951.2 | 0.001953 | **IGA significantly better** |
| s000_v100 | 10 | 4388.4 | 2938.8 | 0.003906 | **IGA significantly better** |
| s100_v000 | 10 | 4682.1 | 2582.5 | 0.001953 | **IGA significantly better** |
| s100_v100 | 10 | 4761.5 | 2649.5 | 0.001953 | **IGA significantly better** |

## IGA-PenOnly vs IGA

**Question: net effect of the adaptive penalty alone**

| Scope | Pairs | mean IGA-PenOnly | mean IGA | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 2658.5 | 2681.0 | 0.6251 | no significant difference |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 4933.6 | 4918.2 | 0.9219 | no significant difference |
| p000_n025 | 10 | 2787.3 | 2777.3 | 1 | no significant difference |
| p025_n000 | 10 | 2606.7 | 2583.4 | 0.6953 | no significant difference |
| s000_v000 | 10 | 2586.9 | 2951.2 | 0.04883 | **IGA-PenOnly significantly better** |
| s000_v100 | 10 | 2849.9 | 2938.8 | 0.625 | no significant difference |
| s100_v000 | 10 | 2644.7 | 2582.5 | 0.4316 | no significant difference |
| s100_v100 | 10 | 2811.4 | 2649.5 | 0.2324 | no significant difference |

## IGA-Fixed vs IGA-NormOnly

**Question: adding the penalty on top of the normalisation fix**

| Scope | Pairs | mean IGA-Fixed | mean IGA-NormOnly | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3936.3 | 3981.2 | 0.5723 | no significant difference |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 5795.6 | 5089.9 | 0.04883 | **IGA-NormOnly significantly better** |
| p000_n025 | 10 | 4431.5 | 4068.5 | 0.4316 | no significant difference |
| p025_n000 | 10 | 4199.2 | 4472.3 | 0.5566 | no significant difference |
| s000_v000 | 10 | 4112.7 | 4339.1 | 0.5566 | no significant difference |
| s000_v100 | 10 | 4594.2 | 4388.4 | 0.375 | no significant difference |
| s100_v000 | 10 | 4133.2 | 4682.1 | 0.009766 | **IGA-Fixed significantly better** |
| s100_v100 | 10 | 4176.2 | 4761.5 | 0.1309 | no significant difference |

## IGA-Fixed vs IGA-PenOnly

**Question: adding the normalisation fix on top of the penalty**

| Scope | Pairs | mean IGA-Fixed | mean IGA-PenOnly | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3936.3 | 2658.5 | 9.159e-13 | **IGA-PenOnly significantly better** |
| game | 10 | 47.5 | 47.5 | - | identical results |
| nott | 10 | 5795.6 | 4933.6 | 0.04883 | **IGA-PenOnly significantly better** |
| p000_n025 | 10 | 4431.5 | 2787.3 | 0.001953 | **IGA-PenOnly significantly better** |
| p025_n000 | 10 | 4199.2 | 2606.7 | 0.001953 | **IGA-PenOnly significantly better** |
| s000_v000 | 10 | 4112.7 | 2586.9 | 0.001953 | **IGA-PenOnly significantly better** |
| s000_v100 | 10 | 4594.2 | 2849.9 | 0.001953 | **IGA-PenOnly significantly better** |
| s100_v000 | 10 | 4133.2 | 2644.7 | 0.001953 | **IGA-PenOnly significantly better** |
| s100_v100 | 10 | 4176.2 | 2811.4 | 0.001953 | **IGA-PenOnly significantly better** |

## LNS-tuned vs LNS

**Question: does retuning improve LNS**

| Scope | Pairs | mean LNS-tuned | mean LNS | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 3017.8 | 3967.6 | 2.597e-06 | **LNS-tuned significantly better** |
| game | 10 | 302.5 | 355.9 | 0.2733 | no significant difference |
| nott | 10 | 3557.3 | 3186.8 | 0.1934 | no significant difference |
| p000_n025 | 10 | 3699.3 | 4744.7 | 0.01367 | **LNS-tuned significantly better** |
| p025_n000 | 10 | 2809.3 | 3840.4 | 0.1934 | no significant difference |
| s000_v000 | 10 | 2937.6 | 4246.1 | 0.04883 | **LNS-tuned significantly better** |
| s000_v100 | 10 | 3548.8 | 4145.0 | 0.1934 | no significant difference |
| s100_v000 | 10 | 3522.8 | 5799.8 | 0.005859 | **LNS-tuned significantly better** |
| s100_v100 | 10 | 3764.7 | 5422.3 | 0.001953 | **LNS-tuned significantly better** |

## SA vs LNS-tuned

**Question: does the tuned LNS catch up with SA**

| Scope | Pairs | mean SA | mean LNS-tuned | p | Verdict |
|---|---|---|---|---|---|
| all instances pooled | 80 | 819.1 | 3017.8 | 1.148e-14 | **SA significantly better** |
| game | 10 | 47.5 | 302.5 | 0.00711 | **SA significantly better** |
| nott | 10 | 1054.0 | 3557.3 | 0.001953 | **SA significantly better** |
| p000_n025 | 10 | 952.8 | 3699.3 | 0.001953 | **SA significantly better** |
| p025_n000 | 10 | 833.5 | 2809.3 | 0.001953 | **SA significantly better** |
| s000_v000 | 10 | 735.3 | 2937.6 | 0.001953 | **SA significantly better** |
| s000_v100 | 10 | 894.9 | 3548.8 | 0.001953 | **SA significantly better** |
| s100_v000 | 10 | 984.2 | 3522.8 | 0.001953 | **SA significantly better** |
| s100_v100 | 10 | 1050.7 | 3764.7 | 0.001953 | **SA significantly better** |

