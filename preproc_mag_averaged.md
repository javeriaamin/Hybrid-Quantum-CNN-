| task   | model                     | preproc   | stain   |   ft | acc        | bal_acc    | macro_f1   |   auc |
|:-------|:--------------------------|:----------|:--------|-----:|:-----------|:-----------|:-----------|------:|
| binary | resnet18+classical        | aspect    | none    |   34 | 88.0 ± 6.5 | 85.7 ± 8.5 | 85.8 ± 8.2 | 0.926 |
| binary | resnet18+classical        | native    | none    |   34 | 87.8 ± 6.0 | 86.4 ± 7.1 | 85.8 ± 7.1 | 0.918 |
| binary | resnet18+classical        | squash    | hedaug  |   34 | 87.5 ± 6.0 | 85.5 ± 7.2 | 85.4 ± 7.2 | 0.926 |
| binary | resnet18+classical        | squash    | macenko |   34 | 81.3 ± 4.3 | 80.6 ± 5.3 | 78.9 ± 4.8 | 0.886 |
| binary | resnet18+quantum-8q-L2-ry | aspect    | macenko |   34 | 83.6 ± 5.4 | 81.9 ± 6.4 | 81.2 ± 6.3 | 0.886 |
| binary | resnet18+quantum-8q-L2-ry | aspect    | none    |   34 | 87.1 ± 6.6 | 85.1 ± 8.8 | 84.8 ± 8.4 | 0.912 |
| binary | resnet18+quantum-8q-L2-ry | native    | none    |   34 | 87.1 ± 5.4 | 86.2 ± 7.3 | 85.2 ± 6.7 | 0.92  |
| binary | resnet18+quantum-8q-L2-ry | squash    | hedaug  |   34 | 87.0 ± 6.1 | 85.0 ± 8.1 | 84.8 ± 7.7 | 0.905 |
| binary | resnet18+quantum-8q-L2-ry | squash    | macenko |   34 | 79.6 ± 4.1 | 78.5 ± 4.8 | 76.9 ± 4.3 | 0.868 |
| eight  | resnet18+classical        | aspect    | none    |   34 | 42.2 ± 8.5 | 35.1 ± 8.3 | 28.3 ± 6.8 | 0.741 |
| eight  | resnet18+classical        | native    | none    |   34 | 39.9 ± 6.1 | 30.0 ± 8.6 | 25.2 ± 8.6 | 0.733 |
| eight  | resnet18+classical        | squash    | hedaug  |   34 | 40.8 ± 6.4 | 35.8 ± 6.5 | 28.6 ± 6.6 | 0.744 |
| eight  | resnet18+classical        | squash    | macenko |   34 | 32.6 ± 6.6 | 32.6 ± 7.3 | 25.5 ± 6.0 | 0.716 |
| eight  | resnet18+quantum-8q-L2-ry | aspect    | macenko |   34 | 38.4 ± 9.6 | 38.2 ± 5.3 | 30.0 ± 3.7 | 0.741 |
| eight  | resnet18+quantum-8q-L2-ry | aspect    | none    |   34 | 36.2 ± 9.5 | 32.9 ± 8.5 | 24.8 ± 6.5 | 0.739 |
| eight  | resnet18+quantum-8q-L2-ry | native    | none    |   34 | 32.7 ± 7.3 | 26.9 ± 8.3 | 22.1 ± 6.2 | 0.718 |
| eight  | resnet18+quantum-8q-L2-ry | squash    | hedaug  |   34 | 37.6 ± 8.7 | 31.9 ± 6.0 | 25.0 ± 5.2 | 0.719 |
| eight  | resnet18+quantum-8q-L2-ry | squash    | macenko |   34 | 34.9 ± 6.3 | 33.0 ± 4.8 | 25.1 ± 3.1 | 0.714 |