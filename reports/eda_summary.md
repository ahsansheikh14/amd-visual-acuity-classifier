# EDA summary (train set)

## Descriptive statistics of OCT features (raw voxels)

|                   |   count |             mean |      std |              min |              25% |              50% |             75% |            max |
|:------------------|--------:|-----------------:|---------:|-----------------:|-----------------:|-----------------:|----------------:|---------------:|
| Neurosensory      |   92369 |      6.22302e+06 | 699079   |      1.03854e+06 |      5.84731e+06 |      6.24884e+06 |      6.5996e+06 |    1.67195e+07 |
| RPE               |   92369 | 537845           |  80326.6 | 100587           | 498794           | 543324           | 586434          |    1.01205e+06 |
| IRF               |   92369 |  43137.6         | 310986   |      0           |      4.8         |     94.8         |   2032.4        |    1.24186e+07 |
| SRF               |   92369 |  56121.3         | 225310   |      0           |     13.6         |    488.8         |  10355.6        |    8.57454e+06 |
| SHRM              |   92369 |  80240.2         | 234714   |      0           |     35.2         |   2900           |  44813.2        |    4.88651e+06 |
| Drusenoid_PED     |   92369 |  46347.4         |  65725.2 |      0           |   7543.6         |  24730.8         |  61105.6        |    1.34251e+06 |
| Serous_PED        |   92369 |    974           |  10569.8 |      0           |      0           |      0           |     16.8        |    1.36891e+06 |
| Fibrovascular_PED |   92369 | 256436           | 510827   |      0           |   3693.2         |  56538.4         | 279211          |    1.39262e+07 |
| DaysSinceBaseline |   92369 |    577.5         |    506.1 |  -1465           |    174           |    465           |    891          | 3416           |


## Skewness (raw vs log1p)

|                   |   raw |   log1p | used by model   |
|:------------------|------:|--------:|:----------------|
| Neurosensory      |  0.98 |   -1.38 | raw (scaled)    |
| RPE               | -0.78 |   -2.09 | raw (scaled)    |
| IRF               | 16.2  |    0.42 | log1p           |
| SRF               | 10.63 |    0    | log1p           |
| SHRM              |  6.26 |   -0.39 | log1p           |
| Drusenoid_PED     |  4.83 |   -1.66 | log1p           |
| Serous_PED        | 58.53 |    1.57 | log1p           |
| Fibrovascular_PED |  4.85 |   -1.24 | log1p           |


## Spearman correlation of each feature with VA (0 = worst, 3 = best)

|                   |    rho |
|:------------------|-------:|
| SHRM              | -0.52  |
| Fibrovascular_PED | -0.409 |
| IRF               | -0.356 |
| SRF               | -0.253 |
| DaysSinceBaseline |  0.006 |
| Drusenoid_PED     |  0.028 |
| Serous_PED        |  0.05  |
| Neurosensory      |  0.232 |
| RPE               |  0.409 |