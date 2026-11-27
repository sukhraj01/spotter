| implementation                                | variant                       |   R1_eps |   R2_eps |   R3_eps |   R4_eps |   R5_eps |   R6_eps |
|:----------------------------------------------|:------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|
| original                                      | own delta (re-run)            |    1.100 |    1.350 |    3.000 |    2.000 |    1.350 |    1.350 |
| original                                      | own delta (cached P2A_E1a_T2) |    1.100 |    1.350 |    3.000 |    2.000 |    1.350 |    1.350 |
| original                                      | delta forced eps=1.1          |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |
| original                                      | delta forced eps=1.35         |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |
| original                                      | delta forced eps=2.0          |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |
| original                                      | delta forced eps=3.0          |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |
| original code + independent optimiser         | own delta                     |    1.100 |    1.100 |    3.000 |    2.000 |    1.350 |    1.350 |
| original code + converged reference optimiser | own delta                     |    1.100 |    1.100 |    3.000 |    2.000 |    1.350 |    1.350 |
| original code + converged reference optimiser | delta forced eps=1.1          |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |
| original code + converged reference optimiser | delta forced eps=1.35         |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |
| original code + converged reference optimiser | delta forced eps=2.0          |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |
| original code + converged reference optimiser | delta forced eps=3.0          |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |
| independent                                   | delta forced eps=1.1          |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |    1.100 |
| independent                                   | delta forced eps=1.35         |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |    1.350 |
| independent                                   | delta forced eps=2.0          |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |    2.000 |
| independent                                   | delta forced eps=3.0          |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |    3.000 |