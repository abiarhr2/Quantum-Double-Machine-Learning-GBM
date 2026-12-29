# Experiment 10 extension — augmentation search

I tested whether adding synthetic patients to the training data improved inner-validation performance for the MLP and the QNN. In each outer fold, I used the architectures selected during the real-data screening and tested synthetic-to-real training ratios of 0%, 25%, 50%, 75%, 100%, 150%, and 200%. The validation patients were real. I selected the best positive ratio and the best 0% configuration separately using the mean inner-validation log loss across tumor subtype, edema, and the three seeds.

| Outer fold | MLP at 0% | MLP selected ratio | MLP with augmentation | QNN at 0% | QNN selected ratio | QNN with augmentation |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.4277 | 200% | 0.4213 | 0.4474 | 25% | 0.4423 |
| 2 | 0.4376 | 150% | 0.4340 | 0.4289 | 75% | 0.4362 |
| 3 | 0.4517 | 50% | 0.4514 | 0.4655 | 50% | 0.4596 |
| 4 | 0.4751 | 25% | 0.4808 | 0.4794 | 150% | 0.4716 |
| 5 | 0.4327 | 200% | 0.4385 | 0.4367 | 25% | 0.4444 |

The table reports inner-validation log loss, so lower values are better. For both models, the best positive ratio lowered log loss in three of five outer folds. The selected ratio varied from 25% to 200% for the MLP and from 25% to 150% for the QNN. Averaged equally across the five folds, augmentation increased MLP log loss by 0.0002 and reduced QNN log loss by 0.0008. I found little average change at the selection stage. I use the outer test results to assess whether the selected settings improve held-out predictions or change the DML estimate.
