| task   | model                        | preproc   | stain   |   ft | acc        | bal_acc    | macro_f1   |   auc |
|:-------|:-----------------------------|:----------|:--------|-----:|:-----------|:-----------|:-----------|------:|
| binary | resnet18+classical+KD        | squash    | none    |    4 | 86.4 ± 7.0 | 84.6 ± 8.4 | 84.2 ± 8.5 | 0.913 |
| binary | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 | 87.5 ± 6.8 | 85.2 ± 8.5 | 85.3 ± 8.3 | 0.914 |
| binary | resnet50+linear              | squash    | none    |    4 | 86.6 ± 6.3 | 85.0 ± 7.7 | 84.4 ± 7.8 | 0.921 |
| eight  | resnet18+classical+KD        | squash    | none    |    4 | 46.9 ± 5.6 | 34.6 ± 6.2 | 27.5 ± 5.5 | 0.745 |
| eight  | resnet18+quantum-8q-L2-ry+KD | squash    | none    |    4 | 46.4 ± 4.1 | 37.3 ± 8.0 | 29.9 ± 6.5 | 0.769 |
| eight  | resnet50+linear              | squash    | none    |    4 | 48.7 ± 4.1 | 39.1 ± 6.9 | 31.8 ± 5.0 | 0.783 |