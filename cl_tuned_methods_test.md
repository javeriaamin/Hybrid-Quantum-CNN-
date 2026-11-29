| family         | config                                          | task   | ACC         | BWT         | FGT        | LA          |   dACC_vs_ft |   p_vs_ft |
|:---------------|:------------------------------------------------|:-------|:------------|:------------|:-----------|:------------|-------------:|----------:|
| derpp|quantum  | derpp|quantum|m200|T4.0|lr1.0|lkd1.0|der0.3/0.5 | binary | 85.4 ± 7.5  | -1.8 ± 2.0  | 2.5 ± 2.0  | 86.7 ± 7.7  |         5.57 |    0.1004 |
| derpp|quantum  | derpp|quantum|m200|T4.0|lr1.0|lkd1.0|der0.3/0.5 | eight  | 41.0 ± 9.4  | -0.6 ± 3.6  | 2.2 ± 3.5  | 41.5 ± 10.7 |         6    |    0.1044 |
| erkd|classical | erkd|classical|m200|T4.0|lr1.0|lkd1.0           | binary | 84.9 ± 7.9  | -3.0 ± 3.7  | 3.5 ± 3.2  | 87.2 ± 7.3  |         5.11 |    0.1384 |
| erkd|classical | erkd|classical|m200|T4.0|lr1.0|lkd1.0           | eight  | 43.5 ± 5.6  | -3.6 ± 9.1  | 4.0 ± 8.9  | 46.1 ± 6.0  |         8.42 |    0.0842 |
| erkd|quantum   | erkd|quantum|m400|T4.0|lr1.0|lkd1.0             | binary | 85.6 ± 6.0  | -1.6 ± 3.4  | 2.4 ± 3.1  | 86.9 ± 6.9  |         5.85 |    0.0468 |
| erkd|quantum   | erkd|quantum|m400|T4.0|lr1.0|lkd1.0             | eight  | 34.6 ± 8.5  | -6.7 ± 7.9  | 8.8 ± 8.0  | 39.6 ± 12.0 |        -0.43 |    0.5969 |
| er|quantum     | er|quantum|m400|T4.0|lr1.0|lkd1.0               | binary | 84.4 ± 6.9  | -3.9 ± 5.2  | 4.6 ± 4.9  | 87.3 ± 7.6  |         4.59 |    0.1549 |
| er|quantum     | er|quantum|m400|T4.0|lr1.0|lkd1.0               | eight  | 41.7 ± 3.6  | -1.1 ± 8.7  | 2.3 ± 7.9  | 42.5 ± 6.9  |         6.62 |    0.081  |
| ewc|quantum    | ewc|quantum|m200|T4.0|lr1.0|lkd1.0|ewc1000.0    | binary | 81.7 ± 8.0  | -6.8 ± 2.8  | 7.3 ± 2.3  | 86.8 ± 7.5  |         1.92 |    0.5559 |
| ewc|quantum    | ewc|quantum|m200|T4.0|lr1.0|lkd1.0|ewc1000.0    | eight  | 35.0 ± 8.0  | -5.8 ± 11.8 | 7.1 ± 11.5 | 39.4 ± 9.5  |         0.01 |    0.9989 |
| ft|quantum     | ft|quantum|m200|T4.0|lr1.0|lkd1.0               | binary | 79.8 ± 1.9  | -7.4 ± 7.2  | 7.9 ± 6.8  | 85.4 ± 7.1  |       nan    |  nan      |
| ft|quantum     | ft|quantum|m200|T4.0|lr1.0|lkd1.0               | eight  | 35.0 ± 7.9  | -7.0 ± 5.0  | 8.2 ± 3.5  | 40.3 ± 10.3 |       nan    |  nan      |
| joint|quantum  | joint|quantum|m200|T4.0|lr1.0|lkd1.0            | binary | 86.5 ± 8.3  | –           | –          | –           |         6.69 |    0.0824 |
| joint|quantum  | joint|quantum|m200|T4.0|lr1.0|lkd1.0            | eight  | 38.5 ± 16.0 | –           | –          | –           |         3.46 |    0.5244 |
| lwf|quantum    | lwf|quantum|m200|T4.0|lr1.0|lkd1.0              | binary | 86.5 ± 7.4  | -1.1 ± 1.0  | 1.8 ± 1.0  | 87.4 ± 7.8  |         6.75 |    0.0607 |
| lwf|quantum    | lwf|quantum|m200|T4.0|lr1.0|lkd1.0              | eight  | 37.1 ± 9.4  | -5.9 ± 7.1  | 6.8 ± 6.2  | 41.6 ± 12.4 |         2.09 |    0.3205 |