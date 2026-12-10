# WP31a: head-room audit, 12 kHz v1.1.1 features (notes/40; diagnostic only)

Leave-one-condition-out logistic regression on the 135 z (oracle, uses the set's own labels) vs max z,
same windows. Units with >= 2 conditions holding both healthy and faulty windows.

| set | oracle AUC | max-z AUC | gap |
|---|---|---|---|
| cwru | 0.963 | 0.946 | +0.017 |
| dirg | 0.673 | 0.676 | -0.004 |
| jnu | 0.940 | 0.673 | +0.267 |
| mafaulda | 0.732 | 0.650 | +0.081 |
| pu | 0.880 | 0.880 | -0.000 |
| saarland | 0.877 | 0.769 | +0.108 |
| sdust | 0.989 | 0.975 | +0.015 |
| sqv | 0.935 | 0.923 | +0.012 |
| upm_a | 0.889 | 0.904 | -0.015 |
| upm_b | 0.974 | 0.960 | +0.015 |
| **mean** | 0.885 | 0.836 | +0.049 |
