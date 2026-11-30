# Final test-set results

Model: **Gradient Boosting**, settings `{'min_samples_leaf': 50, 'max_leaf_nodes': 63, 'max_iter': 100, 'learning_rate': 0.03, 'l2_regularization': 0.1}`

Trained on 92,369 rows / 14 features; tested on 22,667 rows from 643 unseen patients.

| Metric | Train | CV (3d) | **Test** | Baseline |
|---|---|---|---|---|
| accuracy | 0.632 | - | **0.531** | 0.443 |
| balanced_accuracy | 0.617 | - | **0.492** | 0.250 |
| f1_macro | 0.598 | 0.488 | **0.483** | 0.154 |
| within one class | | | **0.869** | |

95% CI of test macro-F1 (bootstrap over patients): **0.466 - 0.500**

## Classification report

```
              precision    recall  f1-score   support

        0-35      0.582     0.622     0.601      3832
       36-52      0.219     0.322     0.261      2549
       53-69      0.401     0.375     0.388      6240
        ge70      0.724     0.646     0.683     10046

    accuracy                          0.531     22667
   macro avg      0.481     0.492     0.483     22667
weighted avg      0.554     0.531     0.540     22667

```

## ROC AUC (one-vs-rest)

- 0-35: 0.882
- 36-52: 0.710
- 53-69: 0.653
- ge70: 0.817

## Permutation importance (drop in macro-F1)

| feature           |   mean |    std |
|:------------------|-------:|-------:|
| SHRM              | 0.0906 | 0.0016 |
| RPE               | 0.042  | 0.0012 |
| IRF               | 0.0302 | 0.0029 |
| Neurosensory      | 0.0125 | 0.0007 |
| IsFirstTreatedEye | 0.0119 | 0.0014 |
| grouped_age       | 0.0075 | 0.0015 |
| SRF               | 0.0068 | 0.0007 |
| DaysSinceBaseline | 0.0065 | 0.0015 |
| Drusenoid_PED     | 0.0015 | 0.0018 |
| grouped_ethnicity | 0.0015 | 0.0006 |
| Gender            | 0.001  | 0.0004 |
| Serous_PED        | 0.0009 | 0.0002 |
| Fibrovascular_PED | 0.0007 | 0.001  |
| Eye               | 0.0005 | 0.0007 |