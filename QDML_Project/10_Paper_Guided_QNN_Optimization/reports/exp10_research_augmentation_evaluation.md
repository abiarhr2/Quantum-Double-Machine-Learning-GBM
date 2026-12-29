# Experiment 10 extension — held-out augmentation results

I compared the settings selected with real training data alone with the settings selected among positive augmentation ratios. I evaluated both on the same real outer test patients. The values below are means across seeds 1, 42, and 123. Combined log loss is the average of the subtype and edema log losses.

| Model | Training condition | Subtype log loss | Edema log loss | Combined log loss | DML estimate |
|---|---|---:|---:|---:|---:|
| MLP | Real only | 0.52027 | 0.38793 | 0.45410 | 0.13162 |
| MLP | Selected augmentation | 0.52433 | 0.38265 | 0.45349 | 0.15361 |
| QNN | Real only | 0.51693 | 0.39209 | 0.45451 | 0.16425 |
| QNN | Selected augmentation | 0.51430 | 0.40235 | 0.45833 | 0.16678 |

For the MLP, augmentation lowered mean edema log loss by 0.00528 and increased subtype log loss by 0.00406. Combined log loss fell by 0.00061, with an improvement in one of three seeds. For the QNN, augmentation lowered mean subtype log loss by 0.00263 and increased edema log loss by 0.01026. Combined log loss increased by 0.00381, with an improvement in one of three seeds. I found no consistent held-out gain across targets and seeds.

The mean DML estimate increased by about 0.0220 for the MLP and 0.0025 for the QNN. All three seed-specific paired 95% bootstrap intervals for the change included zero for each model. I used 1,000 paired patient resamples per seed with the held-out predictions fixed.
