| task   | model                        | preproc   | stain   |   ft | acc        | bal_acc     | macro_f1   |   auc |
|:-------|:-----------------------------|:----------|:--------|-----:|:-----------|:------------|:-----------|------:|
| binary | resnet18+classical           | squash    | none    |   34 | 87.1 ± 5.7 | 85.1 ± 7.4  | 84.8 ± 7.1 | 0.924 |
| binary | resnet18+classical+KD        | squash    | none    |   34 | 86.1 ± 7.1 | 84.5 ± 8.4  | 84.0 ± 8.4 | 0.915 |
| binary | resnet18+identity            | squash    | none    |   34 | 86.7 ± 6.4 | 84.4 ± 8.4  | 84.2 ± 8.1 | 0.919 |
| binary | resnet18+linear              | squash    | none    |   34 | 85.9 ± 7.4 | 83.8 ± 9.6  | 83.4 ± 9.4 | 0.911 |
| binary | resnet18+mlp                 | squash    | none    |   34 | 87.1 ± 6.0 | 85.2 ± 7.9  | 84.8 ± 7.7 | 0.929 |
| binary | resnet18+pm16                | squash    | none    |   34 | 87.1 ± 6.4 | 84.6 ± 9.6  | 84.4 ± 8.8 | 0.926 |
| binary | resnet18+pm16+KD             | squash    | none    |   34 | 87.8 ± 7.3 | 85.1 ± 9.9  | 85.2 ± 9.6 | 0.913 |
| binary | resnet18+quantum-8q-L2-ry    | squash    | none    |   34 | 87.3 ± 6.3 | 85.3 ± 8.6  | 84.9 ± 8.2 | 0.902 |
| binary | resnet18+quantum-8q-L2-ry+KD | squash    | none    |   34 | 86.3 ± 7.0 | 84.3 ± 8.9  | 84.0 ± 8.7 | 0.9   |
| binary | resnet50+linear              | squash    | none    |   34 | 87.1 ± 5.9 | 84.9 ± 7.3  | 84.8 ± 7.1 | 0.921 |
| eight  | resnet18+classical           | squash    | none    |   34 | 38.2 ± 7.3 | 34.0 ± 4.1  | 27.2 ± 3.9 | 0.752 |
| eight  | resnet18+classical+KD        | squash    | none    |   34 | 46.8 ± 5.0 | 33.8 ± 8.5  | 27.1 ± 7.8 | 0.741 |
| eight  | resnet18+identity            | squash    | none    |   34 | 43.0 ± 6.5 | 36.6 ± 6.3  | 29.0 ± 5.7 | 0.75  |
| eight  | resnet18+linear              | squash    | none    |   34 | 47.9 ± 5.2 | 39.0 ± 5.5  | 32.1 ± 5.4 | 0.755 |
| eight  | resnet18+mlp                 | squash    | none    |   34 | 47.1 ± 6.1 | 38.0 ± 6.3  | 31.2 ± 6.0 | 0.768 |
| eight  | resnet18+pm16                | squash    | none    |   34 | 41.9 ± 5.2 | 37.3 ± 10.5 | 29.9 ± 7.2 | 0.756 |
| eight  | resnet18+pm16+KD             | squash    | none    |   34 | 47.6 ± 3.0 | 34.8 ± 7.7  | 29.4 ± 6.9 | 0.751 |
| eight  | resnet18+quantum-8q-L2-ry    | squash    | none    |   34 | 40.1 ± 8.5 | 33.3 ± 4.7  | 26.6 ± 5.9 | 0.724 |
| eight  | resnet18+quantum-8q-L2-ry+KD | squash    | none    |   34 | 47.5 ± 9.3 | 34.3 ± 6.1  | 27.6 ± 4.8 | 0.754 |
| eight  | resnet50+linear              | squash    | none    |   34 | 48.7 ± 6.8 | 38.2 ± 4.9  | 31.9 ± 4.9 | 0.766 |