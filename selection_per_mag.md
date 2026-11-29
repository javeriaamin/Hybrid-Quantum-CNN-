| task   |   mag | model                        | preproc   | stain   |   ft |   n_folds | acc         | bal_acc     | macro_f1    | auc           | patient_rr   |
|:-------|------:|:-----------------------------|:----------|:--------|-----:|----------:|:------------|:------------|:------------|:--------------|:-------------|
| binary |    40 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 87.7 ± 7.7  | 84.7 ± 11.4 | 84.9 ± 10.7 | 0.906 ± 0.096 | 87.7 ± 7.5   |
| binary |    40 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 88.3 ± 6.6  | 85.4 ± 9.5  | 85.8 ± 8.6  | 0.906 ± 0.087 | 88.3 ± 6.4   |
| binary |    40 | resnet50+linear              | squash    | none    |    4 |         5 | 87.2 ± 7.8  | 84.6 ± 11.5 | 84.3 ± 10.7 | 0.914 ± 0.075 | 87.3 ± 7.6   |
| binary |   100 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 85.6 ± 9.1  | 83.9 ± 10.1 | 83.5 ± 10.6 | 0.907 ± 0.089 | 84.7 ± 9.2   |
| binary |   100 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 87.5 ± 8.4  | 85.3 ± 10.8 | 85.2 ± 10.4 | 0.915 ± 0.081 | 87.5 ± 8.7   |
| binary |   100 | resnet50+linear              | squash    | none    |    4 |         5 | 87.3 ± 7.7  | 85.7 ± 9.5  | 85.2 ± 9.1  | 0.922 ± 0.071 | 86.9 ± 8.0   |
| binary |   200 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 86.9 ± 6.8  | 85.5 ± 8.3  | 84.8 ± 8.2  | 0.920 ± 0.077 | 86.8 ± 7.6   |
| binary |   200 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 87.4 ± 7.5  | 85.2 ± 9.2  | 85.1 ± 9.3  | 0.911 ± 0.077 | 86.6 ± 8.9   |
| binary |   200 | resnet50+linear              | squash    | none    |    4 |         5 | 87.1 ± 5.5  | 85.2 ± 6.8  | 84.8 ± 6.8  | 0.926 ± 0.057 | 86.0 ± 6.3   |
| binary |   400 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 85.6 ± 6.1  | 84.4 ± 5.6  | 83.8 ± 6.4  | 0.917 ± 0.055 | 85.8 ± 7.0   |
| binary |   400 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 86.6 ± 5.3  | 85.1 ± 5.3  | 84.9 ± 5.7  | 0.925 ± 0.049 | 86.8 ± 6.3   |
| binary |   400 | resnet50+linear              | squash    | none    |    4 |         5 | 84.8 ± 6.9  | 84.4 ± 5.2  | 83.3 ± 7.1  | 0.923 ± 0.047 | 85.1 ± 8.3   |
| eight  |    40 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 57.8 ± 6.3  | 44.0 ± 5.2  | 35.4 ± 4.6  | 0.805 ± 0.059 | 58.6 ± 4.1   |
| eight  |    40 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 53.3 ± 6.9  | 42.1 ± 7.6  | 34.7 ± 6.0  | 0.786 ± 0.084 | 55.5 ± 6.7   |
| eight  |    40 | resnet50+linear              | squash    | none    |    4 |         5 | 54.3 ± 6.0  | 42.9 ± 6.6  | 34.7 ± 3.8  | 0.823 ± 0.018 | 56.2 ± 3.7   |
| eight  |   100 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 45.4 ± 13.1 | 33.7 ± 4.7  | 25.1 ± 3.9  | 0.731 ± 0.069 | 45.1 ± 10.7  |
| eight  |   100 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 46.7 ± 7.8  | 38.2 ± 10.1 | 29.7 ± 9.8  | 0.772 ± 0.047 | 48.6 ± 5.8   |
| eight  |   100 | resnet50+linear              | squash    | none    |    4 |         5 | 50.0 ± 8.2  | 41.1 ± 6.0  | 33.4 ± 5.3  | 0.801 ± 0.032 | 51.5 ± 5.5   |
| eight  |   200 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 44.6 ± 7.1  | 33.1 ± 6.6  | 27.4 ± 4.8  | 0.730 ± 0.087 | 43.1 ± 6.1   |
| eight  |   200 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 44.4 ± 9.7  | 33.7 ± 9.2  | 27.2 ± 7.4  | 0.771 ± 0.066 | 43.5 ± 11.6  |
| eight  |   200 | resnet50+linear              | squash    | none    |    4 |         5 | 47.6 ± 3.2  | 39.2 ± 7.8  | 31.6 ± 5.9  | 0.779 ± 0.054 | 47.0 ± 3.6   |
| eight  |   400 | resnet18+classical+KD        | squash    | none    |    4 |         5 | 39.7 ± 8.7  | 27.5 ± 15.6 | 22.2 ± 13.3 | 0.713 ± 0.101 | 40.6 ± 11.5  |
| eight  |   400 | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 |         5 | 41.2 ± 5.4  | 35.3 ± 11.0 | 28.2 ± 8.7  | 0.746 ± 0.102 | 41.5 ± 7.0   |
| eight  |   400 | resnet50+linear              | squash    | none    |    4 |         5 | 43.1 ± 2.7  | 33.3 ± 11.2 | 27.5 ± 8.3  | 0.730 ± 0.092 | 42.6 ± 3.1   |