| task   | model                                         | preproc   | stain   |   ft | acc        | bal_acc    | macro_f1   |   auc |
|:-------|:----------------------------------------------|:----------|:--------|-----:|:-----------|:-----------|:-----------|------:|
| binary | resnet18+quantum-8q-L2-ry+KD(alpha=0.3,T=4.0) | squash    | none    |   34 | 86.5 ± 6.7 | 83.7 ± 9.3 | 83.8 ± 8.8 | 0.911 |
| binary | resnet18+quantum-8q-L2-ry+KD(alpha=0.5,T=2.0) | squash    | none    |   34 | 86.8 ± 6.0 | 84.6 ± 8.6 | 84.3 ± 7.9 | 0.911 |
| binary | resnet18+quantum-8q-L2-ry+KD(alpha=0.5,T=8.0) | squash    | none    |   34 | 86.9 ± 7.1 | 84.6 ± 9.2 | 84.4 ± 9.0 | 0.915 |
| binary | resnet18+quantum-8q-L2-ry+KD(alpha=0.7,T=4.0) | squash    | none    |   34 | 87.3 ± 7.2 | 85.8 ± 9.1 | 85.3 ± 8.8 | 0.912 |
| eight  | resnet18+quantum-8q-L2-ry+KD(alpha=0.3,T=4.0) | squash    | none    |   34 | 46.9 ± 4.7 | 36.5 ± 6.5 | 29.1 ± 6.1 | 0.752 |
| eight  | resnet18+quantum-8q-L2-ry+KD(alpha=0.5,T=2.0) | squash    | none    |   34 | 50.2 ± 8.2 | 36.0 ± 6.4 | 29.7 ± 6.7 | 0.759 |
| eight  | resnet18+quantum-8q-L2-ry+KD(alpha=0.5,T=8.0) | squash    | none    |   34 | 45.8 ± 7.2 | 34.3 ± 8.8 | 27.4 ± 8.6 | 0.746 |
| eight  | resnet18+quantum-8q-L2-ry+KD(alpha=0.7,T=4.0) | squash    | none    |   34 | 48.0 ± 6.6 | 33.9 ± 6.8 | 27.4 ± 5.1 | 0.761 |