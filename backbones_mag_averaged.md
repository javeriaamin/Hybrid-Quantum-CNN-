| task   | model                     | preproc   | stain   | ft   | acc        | bal_acc     | macro_f1    |   auc |
|:-------|:--------------------------|:----------|:--------|:-----|:-----------|:------------|:------------|------:|
| binary | convnext_tiny+linear      | squash    | none    | all  | 88.8 ± 7.2 | 86.6 ± 9.7  | 86.5 ± 9.3  | 0.937 |
| binary | densenet121+linear        | squash    | none    | all  | 87.1 ± 6.1 | 84.7 ± 7.9  | 84.6 ± 7.7  | 0.925 |
| binary | efficientnet_b0+linear    | squash    | none    | all  | 85.2 ± 5.9 | 82.9 ± 7.8  | 82.5 ± 7.4  | 0.909 |
| binary | mobilenet_v3_large+linear | squash    | none    | all  | 85.4 ± 6.7 | 82.4 ± 9.0  | 82.5 ± 8.7  | 0.908 |
| binary | resnet18+linear           | squash    | none    | all  | 86.0 ± 7.8 | 82.8 ± 10.1 | 83.1 ± 10.2 | 0.914 |
| binary | resnet50+linear           | squash    | none    | all  | 87.0 ± 7.0 | 84.2 ± 9.3  | 84.3 ± 9.2  | 0.924 |
| binary | swin_t+linear             | squash    | none    | all  | 88.1 ± 7.3 | 86.3 ± 9.1  | 86.0 ± 9.0  | 0.93  |
| binary | vit_b_16+linear           | squash    | none    | all  | 84.2 ± 6.6 | 81.0 ± 9.0  | 81.0 ± 8.9  | 0.894 |
| eight  | convnext_tiny+linear      | squash    | none    | all  | 49.8 ± 4.9 | 38.0 ± 8.2  | 31.4 ± 7.8  | 0.786 |
| eight  | densenet121+linear        | squash    | none    | all  | 50.3 ± 6.2 | 37.9 ± 6.3  | 31.8 ± 6.8  | 0.765 |
| eight  | efficientnet_b0+linear    | squash    | none    | all  | 49.2 ± 4.8 | 36.3 ± 7.0  | 30.7 ± 7.8  | 0.751 |
| eight  | mobilenet_v3_large+linear | squash    | none    | all  | 49.4 ± 5.7 | 34.0 ± 5.4  | 28.6 ± 6.4  | 0.745 |
| eight  | resnet18+linear           | squash    | none    | all  | 47.4 ± 6.2 | 36.3 ± 8.1  | 30.1 ± 8.4  | 0.757 |
| eight  | resnet50+linear           | squash    | none    | all  | 47.6 ± 5.0 | 36.1 ± 6.6  | 28.9 ± 5.5  | 0.759 |
| eight  | swin_t+linear             | squash    | none    | all  | 50.8 ± 5.9 | 38.8 ± 10.6 | 32.1 ± 9.4  | 0.78  |
| eight  | vit_b_16+linear           | squash    | none    | all  | 47.9 ± 4.8 | 35.4 ± 9.2  | 29.2 ± 8.2  | 0.743 |