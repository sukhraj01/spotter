| implementation                                | variant                       |   R1_MAE |   R2_MAE |   R3_MAE |   R4_MAE |   R5_MAE |   R6_MAE |   common_MAE |
|:----------------------------------------------|:------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------------:|
| original                                      | own delta (re-run)            |  155.790 |  199.737 |  179.227 |  108.043 |   97.541 |  103.793 |      103.125 |
| original                                      | own delta (cached P2A_E1a_T2) |  155.790 |  199.737 |  179.227 |  108.043 |   97.541 |  103.793 |      103.125 |
| original                                      | delta forced eps=1.1          |  155.790 |  200.507 |  179.216 |  108.034 |   97.641 |  103.691 |      103.122 |
| original                                      | delta forced eps=1.35         |  154.990 |  199.737 |  178.505 |  107.927 |   97.541 |  103.793 |      103.087 |
| original                                      | delta forced eps=2.0          |  153.345 |  198.988 |  178.891 |  108.043 |   97.464 |  104.025 |      103.177 |
| original                                      | delta forced eps=3.0          |  152.899 |  198.974 |  179.227 |  108.093 |   97.439 |  104.062 |      103.198 |
| original code + independent optimiser         | own delta                     |  155.786 |  200.517 |  179.225 |  108.042 |   97.541 |  103.792 |      103.125 |
| original code + converged reference optimiser | own delta                     |  155.791 |  200.511 |  179.228 |  108.042 |   97.541 |  103.793 |      103.125 |
| original code + converged reference optimiser | delta forced eps=1.1          |  155.791 |  200.511 |  179.217 |  108.035 |   97.642 |  103.698 |      103.125 |
| original code + converged reference optimiser | delta forced eps=1.35         |  154.993 |  199.739 |  178.507 |  107.926 |   97.541 |  103.793 |      103.087 |
| original code + converged reference optimiser | delta forced eps=2.0          |  153.341 |  198.981 |  178.892 |  108.042 |   97.465 |  104.022 |      103.177 |
| original code + converged reference optimiser | delta forced eps=3.0          |  152.902 |  198.971 |  179.228 |  108.094 |   97.439 |  104.061 |      103.198 |
| original                                      | T0 (L2, no robust loss)       |  154.141 |  201.347 |  182.179 |  108.695 |   97.663 |  104.747 |      103.702 |
| independent                                   | own delta (A5 cache E1a_T2)   |  155.780 |  200.510 |  179.230 |  108.038 |   97.541 |  103.793 |      103.124 |
| independent                                   | delta forced eps=1.1          |  155.780 |  200.510 |  179.216 |  108.034 |   97.641 |  103.699 |      103.125 |
| independent                                   | delta forced eps=1.35         |  154.990 |  199.737 |  178.506 |  107.927 |   97.541 |  103.793 |      103.087 |
| independent                                   | delta forced eps=2.0          |  153.345 |  198.983 |  178.894 |  108.038 |   97.464 |  104.026 |      103.176 |
| independent                                   | delta forced eps=3.0          |  152.903 |  198.974 |  179.230 |  108.087 |   97.439 |  104.063 |      103.196 |