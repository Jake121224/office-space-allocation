# Budget sensitivity, budget protocol

## When each algorithm first produces a solution on every instance

| Algorithm | Evaluations before first solution |
|---|---|
| IIA | 2,372 |
| SA | 2,372 |
| GA | 120,922 |
| IGA | 120,922 |
| IGA-Fixed | 120,922 |
| ABC | 120,922 |
| HS | 120,922 |
| LNS | 2,372 |
| ALNS | 2,372 |
| LNS-tuned | 2,372 |
| ALNS-tuned | 2,372 |

The population-based algorithms spend their first hundred thousand or more
evaluations constructing an initial population, during which they have no
solution to report at all. Ranking is therefore only meaningful from
150,000 evaluations onward, and that is where the table below starts.

## Mean rank across the eight instances (1 = best)

| Budget | IIA | SA | GA | IGA | IGA-Fixed | ABC | HS | LNS | ALNS | LNS-tuned | ALNS-tuned |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 150,000 | 2.50 | 1.81 | 7.19 | 4.81 | 5.56 | 7.44 | 9.19 | 8.38 | 9.25 | 4.06 | 5.81 |
| 200,000 | 2.50 | 1.81 | 6.94 | 3.81 | 5.81 | 7.81 | 9.81 | 8.38 | 8.12 | 4.81 | 6.19 |
| 250,000 | 2.50 | 1.81 | 6.94 | 3.81 | 5.69 | 8.31 | 9.81 | 8.25 | 8.00 | 4.56 | 6.31 |
| 300,000 | 2.50 | 1.81 | 6.94 | 3.81 | 5.94 | 8.31 | 9.94 | 8.25 | 7.50 | 4.56 | 6.44 |
| 350,000 | 2.50 | 1.81 | 7.06 | 3.81 | 6.19 | 8.81 | 9.94 | 8.00 | 7.00 | 4.69 | 6.19 |
| 400,000 | 2.50 | 1.81 | 6.56 | 3.94 | 6.44 | 8.94 | 9.94 | 7.50 | 7.25 | 5.06 | 6.06 |
| 450,000 | 2.50 | 1.81 | 6.06 | 3.81 | 6.94 | 9.06 | 9.94 | 7.38 | 7.12 | 4.94 | 6.44 |
| 500,000 | 2.50 | 1.81 | 6.19 | 3.94 | 7.19 | 9.06 | 9.94 | 7.25 | 7.00 | 4.81 | 6.31 |

## Rank reversals

A reversal is reported only when the mean-rank gap between two algorithms
exceeds 0.25 in one direction at one budget and exceeds 0.25 in the other
direction at another, so that ties and noise are excluded.

| A | B | Budget | rank A | rank B | Budget | rank A | rank B |
|---|---|---|---|---|---|---|---|
| GA | IGA-Fixed | 150,000 | 7.19 | 5.56 | 500,000 | 6.19 | 7.19 |
| GA | ALNS-tuned | 150,000 | 7.19 | 5.81 | 450,000 | 6.06 | 6.44 |
| IGA | LNS-tuned | 150,000 | 4.81 | 4.06 | 500,000 | 3.94 | 4.81 |
| IGA-Fixed | ALNS-tuned | 200,000 | 5.81 | 6.19 | 500,000 | 7.19 | 6.31 |
| ABC | LNS | 150,000 | 7.44 | 8.38 | 500,000 | 9.06 | 7.25 |
| ABC | ALNS | 150,000 | 7.44 | 9.25 | 500,000 | 9.06 | 7.00 |
| LNS | ALNS | 150,000 | 8.38 | 9.25 | 350,000 | 8.00 | 7.00 |
