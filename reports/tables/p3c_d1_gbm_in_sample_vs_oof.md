| model                                                                       | reference          |   mix_MAE_diff |   common_MAE_diff | verdict                 |
|:----------------------------------------------------------------------------|:-------------------|---------------:|------------------:|:------------------------|
| E4a residual GBM, IN-SAMPLE residuals (Phase 2A, on the Phase 2A incumbent) | Phase 2A incumbent |          3.050 |             3.499 | worse                   |
| B2 residual GBM, out-of-fold effects (Phase 3B)                             | candidate-final    |         -2.606 |            -2.805 | adopted                 |
| B4d Huber-objective GBM (Phase 3B)                                          | candidate-final    |         -2.482 |            -2.672 | adopted                 |
| K1 C3b + L2 residual GBM (Phase 3C)                                         | candidate-final    |         -3.457 |            -3.692 | see p3c_family_vs_final |
| K5 C3b + Huber residual GBM (Phase 3C)                                      | candidate-final    |         -5.040 |            -5.238 | see p3c_family_vs_final |