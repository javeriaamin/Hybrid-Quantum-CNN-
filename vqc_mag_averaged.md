| task   | model                                | preproc   | stain   |   ft | acc        | bal_acc    | macro_f1   |   auc |
|:-------|:-------------------------------------|:----------|:--------|-----:|:-----------|:-----------|:-----------|------:|
| binary | resnet18+quantum-4q-L2-ry            | squash    | none    |   34 | 86.6 ± 6.6 | 84.8 ± 9.0 | 84.3 ± 8.3 | 0.899 |
| binary | resnet18+quantum-8q-L1-ry            | squash    | none    |   34 | 86.5 ± 6.1 | 85.0 ± 8.4 | 84.3 ± 7.8 | 0.907 |
| binary | resnet18+quantum-8q-L2-ry-reupload   | squash    | none    |   34 | 86.1 ± 5.9 | 84.0 ± 7.6 | 83.8 ± 7.3 | 0.895 |
| binary | resnet18+quantum-8q-L2-ryrz          | squash    | none    |   34 | 86.9 ± 7.4 | 84.9 ± 9.4 | 84.6 ± 9.3 | 0.897 |
| binary | resnet18+quantum-8q-L4-ry            | squash    | none    |   34 | 85.3 ± 7.3 | 83.3 ± 9.1 | 82.8 ± 9.2 | 0.887 |
| binary | resnet18+quantum-8q-L4-ryrz-reupload | squash    | none    |   34 | 86.4 ± 6.7 | 84.6 ± 8.2 | 84.1 ± 8.2 | 0.909 |
| eight  | resnet18+quantum-4q-L2-ry            | squash    | none    |   34 | 37.5 ± 4.2 | 33.5 ± 3.9 | 25.7 ± 3.2 | 0.721 |
| eight  | resnet18+quantum-8q-L1-ry            | squash    | none    |   34 | 38.6 ± 4.8 | 33.8 ± 4.8 | 26.2 ± 3.7 | 0.737 |
| eight  | resnet18+quantum-8q-L2-ry-reupload   | squash    | none    |   34 | 36.9 ± 5.4 | 32.3 ± 4.5 | 25.2 ± 3.7 | 0.728 |
| eight  | resnet18+quantum-8q-L2-ryrz          | squash    | none    |   34 | 39.5 ± 4.7 | 34.6 ± 6.2 | 26.6 ± 4.5 | 0.743 |
| eight  | resnet18+quantum-8q-L4-ry            | squash    | none    |   34 | 36.9 ± 6.6 | 31.0 ± 2.8 | 24.3 ± 3.3 | 0.71  |
| eight  | resnet18+quantum-8q-L4-ryrz-reupload | squash    | none    |   34 | 42.5 ± 6.6 | 31.5 ± 2.1 | 25.1 ± 2.0 | 0.715 |