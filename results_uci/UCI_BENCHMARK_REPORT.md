# Standard UCI Benchmark Report (Regression & Binary Classification — All 10 Folds)

- **Rows completed:** 720 / 720 (`ok = 720`)
- **Symbolic-LBBNN strict MPM nesting:** 80 / 80 `TRUE`
- **GLMM convergence with pdHess:** per-dataset 432/432, pooled 122/122

## 1. Regression Accuracy & Parsimony (Mean RMSE (SD) | R² | Active Terms)

| Method | Abalone | Concrete | Airfoil | Energy |
| :--- | :---: | :---: | :---: | :---: |
| Symbolic-LBBNN | 2.145 (0.116) \| 0.553 \| 3.0 | 6.028 (0.677) \| 0.867 \| 5.9 | 3.268 (0.325) \| 0.769 \| 5.7 | 0.870 (0.435) \| 0.991 \| 5.2 |
| FBMS-BGNLM | 2.144 (0.130) ns \| 0.555 \| 8.7 | 7.197 (1.549) *** \| 0.805 \| 7.6 | 4.817 (0.246) *** \| 0.500 \| 5.0 | 2.965 (0.267) *** \| 0.911 \| 4.9 |
| SR-PySR | 2.472 (0.173) * \| 0.409 \| 1.0 | 8.711 (1.023) *** \| 0.720 \| 2.4 | 4.611 (0.716) *** \| 0.535 \| 1.5 | 2.796 (0.567) *** \| 0.917 \| 1.8 |
| SR-Operon | 2.191 (0.115) ns \| 0.534 \| 2.1 | 8.918 (0.625) *** \| 0.709 \| 3.3 | 4.510 (0.242) *** \| 0.562 \| 2.2 | 2.929 (0.585) *** \| 0.911 \| 3.4 |
| MARS | 2.574 (1.484) ** \| 0.180 \| 18.7 | 6.577 (1.416) ns \| 0.834 \| 18.9 | 2.934 (0.177) *** \| 0.814 \| 17.7 | 0.502 (0.062) *** \| 0.997 \| 15.4 |
| GAM | 2.125 (0.119) ns \| 0.562 \| 22.8 | 6.497 (0.532) ns \| 0.845 \| 26.4 | 4.581 (0.285) *** \| 0.548 \| 14.9 | 1.046 (0.128) * \| 0.989 \| 16.0 |
| Lasso | 2.256 (0.158) ns \| 0.508 \| 5.8 | 10.621 (0.907) *** \| 0.587 \| 6.7 | 4.917 (0.232) *** \| 0.480 \| 5.0 | 3.072 (0.352) *** \| 0.904 \| 4.4 |
| RandomForest | 2.133 (0.136) ns \| 0.560 \| — | 5.181 (0.891) *** \| 0.901 \| — | 2.198 (0.180) *** \| 0.896 \| — | 1.081 (0.136) * \| 0.988 \| — |
| ReLU-LBBNN | 2.121 (0.139) ns \| 0.564 \| — | 6.129 (0.737) ns \| 0.862 \| — | 2.604 (0.169) *** \| 0.853 \| — | 2.155 (0.645) *** \| 0.949 \| — |

## 2. Regression Held-Out NLL & 95% PI Calibration (Mean NLL (SD) | Cov [Width])

| Method | Abalone | Concrete | Airfoil | Energy |
| :--- | :---: | :---: | :---: | :---: |
| Symbolic-LBBNN | 2.182 (0.055) \| 0.938 [8.21] | 3.221 (0.128) \| 0.937 [23.09] | 2.603 (0.100) \| 0.941 [12.60] | 1.189 (0.467) \| 0.934 [3.26] |
| FBMS-BGNLM | 2.179 (0.058) ns \| 0.940 [8.35] | 3.386 (0.188) ** \| 0.953 [28.71] | 2.992 (0.052) *** \| 0.945 [19.01] | 2.510 (0.090) *** \| 0.893 [11.61] |
| SR-PySR | 2.323 (0.067) *** \| 0.947 [9.77] | 3.587 (0.121) *** \| 0.944 [34.37] | 2.939 (0.160) *** \| 0.950 [18.23] | 2.433 (0.223) *** \| 0.921 [11.30] |
| SR-Operon | 2.200 (0.051) ns \| 0.940 [8.59] | 3.613 (0.068) *** \| 0.943 [35.43] | 2.925 (0.054) *** \| 0.943 [17.67] | 2.486 (0.199) *** \| 0.917 [11.57] |
| MARS | 2.235 (0.237) ns \| 0.938 [8.24] | 3.317 (0.250) ns \| 0.948 [23.88] | 2.496 (0.061) *** \| 0.936 [11.56] | 0.738 (0.129) *** \| 0.932 [1.98] |
| GAM | 2.168 (0.053) ns \| 0.941 [8.32] | 3.291 (0.090) ns \| 0.956 [25.37] | 2.942 (0.065) *** \| 0.945 [18.10] | 1.468 (0.111) ** \| 0.938 [4.13] |
| Lasso | 2.230 (0.066) ns \| 0.943 [8.84] | 3.787 (0.092) *** \| 0.949 [41.92] | 3.013 (0.049) *** \| 0.955 [19.39] | 2.546 (0.115) *** \| 0.900 [12.06] |
| RandomForest | 2.179 (0.064) ns \| 0.943 [8.42] | 3.082 (0.192) ** \| 0.958 [20.69] | 2.210 (0.079) *** \| 0.942 [8.76] | 1.504 (0.127) ** \| 0.956 [4.28] |
| ReLU-LBBNN | 2.172 (0.065) ns \| 0.938 [8.18] | 3.237 (0.124) ns \| 0.944 [24.13] | 2.375 (0.063) *** \| 0.941 [10.15] | 2.144 (0.342) *** \| 0.918 [8.57] |

## 3. Binary Classification Discrimination & Parsimony (Mean AUROC | Acc | Terms)

| Method | Breast Cancer | Raisin | Gallstone | Pima |
| :--- | :---: | :---: | :---: | :---: |
| Symbolic-LBBNN | 0.991 \| 0.967 \| 2.1 | 0.920 \| 0.852 \| 1.2 | 0.771 \| 0.693 \| 4.4 | 0.817 \| 0.762 \| 2.8 |
| FBMS-BGNLM | 0.989 ns \| 0.968 \| 5.4 | 0.933 *** \| 0.869 \| 2.9 | 0.843 *** \| 0.778 \| 9.6 | 0.825 ns \| 0.763 \| 4.0 |
| SR-PySR | 0.991 ns \| 0.952 \| 1.0 | 0.914 ns \| 0.857 \| 1.0 | 0.669 *** \| 0.646 \| 1.5 | 0.792 ns \| 0.748 \| 1.0 |
| SR-Operon | 0.984 * \| 0.942 \| 1.9 | 0.923 ns \| 0.860 \| 1.5 | 0.752 ns \| 0.705 \| 3.6 | 0.825 ns \| 0.760 \| 3.7 |
| MARS | 0.949 *** \| 0.945 \| 38.7 | 0.930 ns \| 0.868 \| 18.4 | 0.787 ns \| 0.702 \| 41.1 | 0.823 ns \| 0.756 \| 19.3 |
| GAM | 0.980 ** \| 0.967 \| 13.4 | 0.937 *** \| 0.872 \| 7.4 | 0.837 *** \| 0.768 \| 18.5 | 0.848 *** \| 0.767 \| 12.6 |
| Lasso | 0.993 ns \| 0.968 \| 10.0 | 0.926 ns \| 0.862 \| 2.7 | 0.811 ** \| 0.725 \| 14.6 | 0.820 ns \| 0.760 \| 4.4 |
| RandomForest | 0.989 ns \| 0.960 \| — | 0.928 ns \| 0.868 \| — | 0.847 *** \| 0.756 \| — | 0.825 ns \| 0.764 \| — |
| ReLU-LBBNN | 0.985 ns \| 0.951 \| — | 0.924 ns \| 0.869 \| — | 0.765 ns \| 0.702 \| — | 0.827 ns \| 0.764 \| — |

## 4. Binary Classification NLL & Calibration (Mean Log-Loss (SD) | ECE | Brier)

| Method | Breast Cancer | Raisin | Gallstone | Pima |
| :--- | :---: | :---: | :---: | :---: |
| Symbolic-LBBNN | 0.112 (0.054) \| 0.045 \| 0.028 | 0.368 (0.089) \| 0.077 \| 0.107 | 0.567 (0.084) \| 0.173 \| 0.194 | 0.497 (0.068) \| 0.112 \| 0.164 |
| FBMS-BGNLM | 0.115 (0.108) ns \| 0.038 \| 0.026 | 0.346 (0.105) ns \| 0.076 \| 0.099 | 0.513 (0.187) ns \| 0.165 \| 0.158 | 0.491 (0.054) ns \| 0.102 \| 0.159 |
| SR-PySR | 0.368 (0.027) *** \| 0.267 \| 0.097 | 0.509 (0.018) *** \| 0.222 \| 0.162 | 0.640 (0.059) ns \| 0.105 \| 0.224 | 0.564 (0.033) *** \| 0.146 \| 0.188 |
| SR-Operon | 0.135 (0.063) ns \| 0.054 \| 0.040 | 0.343 (0.062) ns \| 0.084 \| 0.105 | 0.592 (0.100) ns \| 0.185 \| 0.200 | 0.496 (0.070) ns \| 0.105 \| 0.163 |
| MARS | 0.684 (0.475) *** \| 0.055 \| 0.054 | 0.327 (0.078) ** \| 0.075 \| 0.099 | 0.988 (0.301) *** \| 0.244 \| 0.219 | 0.565 (0.132) *** \| 0.122 \| 0.163 |
| GAM | 0.332 (0.221) *** \| 0.033 \| 0.033 | 0.310 (0.063) *** \| 0.073 \| 0.095 | 0.568 (0.201) ns \| 0.204 \| 0.167 | 0.462 (0.066) * \| 0.112 \| 0.151 |
| Lasso | 0.098 (0.045) ns \| 0.056 \| 0.025 | 0.375 (0.077) ns \| 0.105 \| 0.109 | 0.533 (0.064) ns \| 0.170 \| 0.179 | 0.506 (0.043) ns \| 0.113 \| 0.166 |
| RandomForest | 0.136 (0.066) ns \| 0.062 \| 0.032 | 0.348 (0.100) ns \| 0.083 \| 0.100 | 0.512 (0.050) ns \| 0.165 \| 0.168 | 0.483 (0.049) ns \| 0.110 \| 0.160 |
| ReLU-LBBNN | 0.147 (0.075) ns \| 0.066 \| 0.039 | 0.352 (0.085) ns \| 0.076 \| 0.104 | 0.612 (0.135) ns \| 0.193 \| 0.203 | 0.488 (0.063) ns \| 0.100 \| 0.161 |

## 5. Pooled Cross-Dataset GLMM Contrasts (Ref: Symbolic-LBBNN)

| Scope | Metric | Method | Effect (Ratio/OR or ΔNLL) | 95% CI (link) | p-value | pdHess |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| pooled_regression | test_rel_rmse | FBMS-BGNLM | 1.570x | [0.063, 0.839] | 0.023 | TRUE |
| pooled_regression | test_rel_rmse | SR-PySR | 1.664x | [0.121, 0.897] | 0.010 | TRUE |
| pooled_regression | test_rel_rmse | SR-Operon | 1.635x | [0.103, 0.880] | 0.013 | TRUE |
| pooled_regression | test_rel_rmse | MARS | 0.908x | [-0.485, 0.292] | 0.626 | TRUE |
| pooled_regression | test_rel_rmse | GAM | 1.164x | [-0.237, 0.540] | 0.444 | TRUE |
| pooled_regression | test_rel_rmse | Lasso | 1.779x | [0.188, 0.964] | 0.004 | TRUE |
| pooled_regression | test_rel_rmse | RandomForest | 0.923x | [-0.469, 0.308] | 0.685 | TRUE |
| pooled_regression | test_rel_rmse | ReLU-LBBNN | 1.191x | [-0.213, 0.563] | 0.377 | TRUE |
| pooled_regression | test_r2 | FBMS-BGNLM | 0.377x | [-1.622, -0.327] | 0.003 | TRUE |
| pooled_regression | test_r2 | SR-PySR | 0.305x | [-1.843, -0.533] | <0.001 | TRUE |
| pooled_regression | test_r2 | SR-Operon | 0.346x | [-1.708, -0.414] | 0.001 | TRUE |
| pooled_regression | test_r2 | MARS | 0.477x | [-1.455, -0.023] | 0.043 | TRUE |
| pooled_regression | test_r2 | GAM | 0.727x | [-0.963, 0.326] | 0.333 | TRUE |
| pooled_regression | test_r2 | Lasso | 0.264x | [-1.976, -0.688] | <0.001 | TRUE |
| pooled_regression | test_r2 | RandomForest | 1.316x | [-0.374, 0.922] | 0.407 | TRUE |
| pooled_regression | test_r2 | ReLU-LBBNN | 0.784x | [-0.892, 0.405] | 0.462 | TRUE |
| pooled_regression | test_nll | FBMS-BGNLM | +0.468 | [0.084, 0.852] | 0.017 | TRUE |
| pooled_regression | test_nll | SR-PySR | +0.522 | [0.138, 0.906] | 0.008 | TRUE |
| pooled_regression | test_nll | SR-Operon | +0.507 | [0.123, 0.891] | 0.010 | TRUE |
| pooled_regression | test_nll | MARS | -0.102 | [-0.486, 0.282] | 0.602 | TRUE |
| pooled_regression | test_nll | GAM | +0.169 | [-0.215, 0.553] | 0.389 | TRUE |
| pooled_regression | test_nll | Lasso | +0.595 | [0.211, 0.979] | 0.002 | TRUE |
| pooled_regression | test_nll | RandomForest | -0.055 | [-0.439, 0.329] | 0.779 | TRUE |
| pooled_regression | test_nll | ReLU-LBBNN | +0.183 | [-0.201, 0.567] | 0.350 | TRUE |
| pooled_regression | pi95_cov | FBMS-BGNLM | 0.958x | [-0.288, 0.202] | 0.733 | TRUE |
| pooled_regression | pi95_cov | SR-PySR | 1.060x | [-0.195, 0.312] | 0.652 | TRUE |
| pooled_regression | pi95_cov | SR-Operon | 0.980x | [-0.280, 0.239] | 0.878 | TRUE |
| pooled_regression | pi95_cov | MARS | 1.017x | [-0.245, 0.279] | 0.900 | TRUE |
| pooled_regression | pi95_cov | GAM | 1.151x | [-0.118, 0.400] | 0.287 | TRUE |
| pooled_regression | pi95_cov | Lasso | 1.004x | [-0.257, 0.264] | 0.977 | TRUE |
| pooled_regression | pi95_cov | RandomForest | 1.271x | [-0.044, 0.523] | 0.098 | TRUE |
| pooled_regression | pi95_cov | ReLU-LBBNN | 0.969x | [-0.328, 0.264] | 0.833 | TRUE |
| pooled_regression | pi95_abs_err | FBMS-BGNLM | 1.307x | [-0.101, 0.637] | 0.155 | TRUE |
| pooled_regression | pi95_abs_err | SR-PySR | 0.989x | [-0.371, 0.350] | 0.954 | TRUE |
| pooled_regression | pi95_abs_err | SR-Operon | 1.208x | [-0.151, 0.529] | 0.277 | TRUE |
| pooled_regression | pi95_abs_err | MARS | 1.015x | [-0.359, 0.390] | 0.936 | TRUE |
| pooled_regression | pi95_abs_err | GAM | 0.930x | [-0.435, 0.290] | 0.695 | TRUE |
| pooled_regression | pi95_abs_err | Lasso | 1.298x | [-0.111, 0.632] | 0.169 | TRUE |
| pooled_regression | pi95_abs_err | RandomForest | 0.874x | [-0.503, 0.233] | 0.473 | TRUE |
| pooled_regression | pi95_abs_err | ReLU-LBBNN | 1.188x | [-0.201, 0.545] | 0.366 | TRUE |
| pooled_regression | active_terms | FBMS-BGNLM | 1.316x | [0.021, 0.528] | 0.033 | TRUE |
| pooled_regression | active_terms | SR-PySR | 0.338x | [-1.413, -0.759] | <0.001 | TRUE |
| pooled_regression | active_terms | SR-Operon | 0.556x | [-0.878, -0.297] | <0.001 | TRUE |
| pooled_regression | active_terms | MARS | 3.595x | [1.045, 1.514] | <0.001 | TRUE |
| pooled_regression | active_terms | GAM | 4.005x | [1.155, 1.620] | <0.001 | TRUE |
| pooled_regression | active_terms | Lasso | 1.106x | [-0.158, 0.360] | 0.445 | TRUE |
| pooled_regression | active_vars | FBMS-BGNLM | 0.906x | [-0.286, 0.089] | 0.304 | TRUE |
| pooled_regression | active_vars | SR-PySR | 0.479x | [-0.963, -0.510] | <0.001 | TRUE |
| pooled_regression | active_vars | SR-Operon | 0.564x | [-0.787, -0.357] | <0.001 | TRUE |
| pooled_regression | active_vars | MARS | 0.996x | [-0.187, 0.179] | 0.963 | TRUE |
| pooled_regression | active_vars | GAM | 1.192x | [0.000, 0.351] | 0.049 | TRUE |
| pooled_regression | active_vars | Lasso | 0.936x | [-0.252, 0.120] | 0.485 | TRUE |
| pooled_regression | active_vars | RandomForest | 1.068x | [-0.114, 0.246] | 0.473 | TRUE |
| pooled_regression | active_vars | ReLU-LBBNN | 1.000x | [-0.183, 0.183] | 0.999 | TRUE |
| pooled_classification | test_auroc | FBMS-BGNLM | 1.156x | [-0.214, 0.503] | 0.429 | TRUE |
| pooled_classification | test_auroc | SR-PySR | 0.732x | [-0.675, 0.050] | 0.091 | TRUE |
| pooled_classification | test_auroc | SR-Operon | 0.886x | [-0.473, 0.230] | 0.499 | TRUE |
| pooled_classification | test_auroc | MARS | 0.750x | [-0.646, 0.072] | 0.117 | TRUE |
| pooled_classification | test_auroc | GAM | 1.103x | [-0.258, 0.454] | 0.590 | TRUE |
| pooled_classification | test_auroc | Lasso | 1.142x | [-0.218, 0.482] | 0.458 | TRUE |
| pooled_classification | test_auroc | RandomForest | 1.181x | [-0.190, 0.522] | 0.360 | TRUE |
| pooled_classification | test_auroc | ReLU-LBBNN | 0.945x | [-0.407, 0.293] | 0.749 | TRUE |
| pooled_classification | test_acc | FBMS-BGNLM | 1.196x | [0.025, 0.332] | 0.023 | TRUE |
| pooled_classification | test_acc | SR-PySR | 0.865x | [-0.299, 0.009] | 0.064 | TRUE |
| pooled_classification | test_acc | SR-Operon | 0.957x | [-0.186, 0.099] | 0.550 | TRUE |
| pooled_classification | test_acc | MARS | 0.972x | [-0.174, 0.117] | 0.703 | TRUE |
| pooled_classification | test_acc | GAM | 1.187x | [0.025, 0.318] | 0.021 | TRUE |
| pooled_classification | test_acc | Lasso | 1.077x | [-0.063, 0.212] | 0.291 | TRUE |
| pooled_classification | test_acc | RandomForest | 1.119x | [-0.026, 0.251] | 0.112 | TRUE |
| pooled_classification | test_acc | ReLU-LBBNN | 1.010x | [-0.134, 0.154] | 0.889 | TRUE |
| pooled_classification | test_logloss | FBMS-BGNLM | 0.919x | [-0.469, 0.301] | 0.669 | TRUE |
| pooled_classification | test_logloss | SR-PySR | 1.619x | [0.097, 0.867] | 0.014 | TRUE |
| pooled_classification | test_logloss | SR-Operon | 1.048x | [-0.338, 0.432] | 0.812 | TRUE |
| pooled_classification | test_logloss | MARS | 1.769x | [0.185, 0.955] | 0.004 | TRUE |
| pooled_classification | test_logloss | GAM | 1.205x | [-0.198, 0.572] | 0.342 | TRUE |
| pooled_classification | test_logloss | Lasso | 0.964x | [-0.422, 0.348] | 0.851 | TRUE |
| pooled_classification | test_logloss | RandomForest | 1.017x | [-0.369, 0.402] | 0.934 | TRUE |
| pooled_classification | test_logloss | ReLU-LBBNN | 1.075x | [-0.312, 0.458] | 0.711 | TRUE |
| pooled_classification | ece_10bin | FBMS-BGNLM | 0.921x | [-0.570, 0.405] | 0.741 | TRUE |
| pooled_classification | ece_10bin | SR-PySR | 2.102x | [0.254, 1.231] | 0.003 | TRUE |
| pooled_classification | ece_10bin | SR-Operon | 1.060x | [-0.421, 0.539] | 0.811 | TRUE |
| pooled_classification | ece_10bin | MARS | 1.204x | [-0.306, 0.677] | 0.460 | TRUE |
| pooled_classification | ece_10bin | GAM | 0.959x | [-0.526, 0.443] | 0.865 | TRUE |
| pooled_classification | ece_10bin | Lasso | 1.144x | [-0.347, 0.616] | 0.585 | TRUE |
| pooled_classification | ece_10bin | RandomForest | 1.083x | [-0.401, 0.561] | 0.745 | TRUE |
| pooled_classification | ece_10bin | ReLU-LBBNN | 1.094x | [-0.392, 0.571] | 0.714 | TRUE |
| pooled_classification | test_brier | FBMS-BGNLM | 0.878x | [-0.366, 0.107] | 0.282 | TRUE |
| pooled_classification | test_brier | SR-PySR | 1.669x | [0.276, 0.749] | <0.001 | TRUE |
| pooled_classification | test_brier | SR-Operon | 1.086x | [-0.154, 0.319] | 0.493 | TRUE |
| pooled_classification | test_brier | MARS | 1.151x | [-0.096, 0.377] | 0.245 | TRUE |
| pooled_classification | test_brier | GAM | 0.926x | [-0.313, 0.160] | 0.526 | TRUE |
| pooled_classification | test_brier | Lasso | 0.948x | [-0.290, 0.183] | 0.658 | TRUE |
| pooled_classification | test_brier | RandomForest | 0.974x | [-0.262, 0.210] | 0.828 | TRUE |
| pooled_classification | test_brier | ReLU-LBBNN | 1.085x | [-0.155, 0.318] | 0.499 | TRUE |
| pooled_classification | active_terms | FBMS-BGNLM | 2.069x | [0.378, 1.077] | <0.001 | TRUE |
| pooled_classification | active_terms | SR-PySR | 0.440x | [-1.258, -0.385] | <0.001 | TRUE |
| pooled_classification | active_terms | SR-Operon | 1.042x | [-0.334, 0.416] | 0.830 | TRUE |
| pooled_classification | active_terms | MARS | 11.389x | [2.106, 2.759] | <0.001 | TRUE |
| pooled_classification | active_terms | GAM | 5.096x | [1.295, 1.961] | <0.001 | TRUE |
| pooled_classification | active_terms | Lasso | 2.829x | [0.697, 1.383] | <0.001 | TRUE |
| pooled_classification | active_vars | FBMS-BGNLM | 1.553x | [0.111, 0.770] | 0.009 | TRUE |
| pooled_classification | active_vars | SR-PySR | 0.498x | [-1.082, -0.312] | <0.001 | TRUE |
| pooled_classification | active_vars | SR-Operon | 0.979x | [-0.367, 0.323] | 0.902 | TRUE |
| pooled_classification | active_vars | MARS | 2.954x | [0.769, 1.397] | <0.001 | TRUE |
| pooled_classification | active_vars | GAM | 2.310x | [0.518, 1.157] | <0.001 | TRUE |
| pooled_classification | active_vars | Lasso | 2.186x | [0.459, 1.105] | <0.001 | TRUE |
| pooled_classification | active_vars | RandomForest | 3.017x | [0.789, 1.420] | <0.001 | TRUE |
| pooled_classification | active_vars | ReLU-LBBNN | 1.508x | [0.082, 0.740] | 0.014 | TRUE |
| pooled_all8 | active_terms | FBMS-BGNLM | 1.616x | [0.175, 0.785] | 0.002 | TRUE |
| pooled_all8 | active_terms | SR-PySR | 0.381x | [-1.310, -0.618] | <0.001 | TRUE |
| pooled_all8 | active_terms | SR-Operon | 0.743x | [-0.618, 0.023] | 0.069 | TRUE |
| pooled_all8 | active_terms | MARS | 6.321x | [1.550, 2.138] | <0.001 | TRUE |
| pooled_all8 | active_terms | GAM | 4.455x | [1.198, 1.790] | <0.001 | TRUE |
| pooled_all8 | active_terms | Lasso | 1.723x | [0.240, 0.848] | <0.001 | TRUE |
| pooled_all8 | active_vars | FBMS-BGNLM | 1.160x | [-0.127, 0.424] | 0.291 | TRUE |
| pooled_all8 | active_vars | SR-PySR | 0.479x | [-1.034, -0.436] | <0.001 | TRUE |
| pooled_all8 | active_vars | SR-Operon | 0.729x | [-0.601, -0.030] | 0.030 | TRUE |
| pooled_all8 | active_vars | MARS | 1.681x | [0.249, 0.790] | <0.001 | TRUE |
| pooled_all8 | active_vars | GAM | 1.614x | [0.208, 0.749] | <0.001 | TRUE |
| pooled_all8 | active_vars | Lasso | 1.387x | [0.054, 0.600] | 0.019 | TRUE |
| pooled_all8 | active_vars | RandomForest | 1.746x | [0.287, 0.827] | <0.001 | TRUE |
| pooled_all8 | active_vars | ReLU-LBBNN | 1.208x | [-0.086, 0.464] | 0.178 | TRUE |

## 6. Representative Symbolic-LBBNN Fold-1 Formulas

- **Abalone:** `-2.284 + 2.429 * Weight_W * Weight_S^(-3/4) * Weight_Sh^(1/5) + 0.176 * 1.716 * sin(-1.333 * Height + 3/2 * Weight_S + pi/3 * Weight_V - 1.195 * Weight_Sh) - 0.166 * Sex_I - 0.359 * Weight_W`
- **Concrete:** `-0.96 + 0.311 * cement^(1/3) * fly_ash^(5/6) * fine_agg^(2/5) * age^(2/3) - 0.107 * cement^(1/3) * superplast^(-1/6) * age^-1 + 0.64 * cement^0.117 * slag^0.93 * superplast^0.127 * fine_agg^(1/6) * age^(2/5) + 0.746 * cement - 0.212 * water - 0.153 * superplast`
- **Airfoil:** `3.713 - 0.084 * freq_hz^(-4/3) * angle_deg^(-1/2) * chord_m^(-1/2) - 3.973 * freq_hz^(1/3) * angle_deg^0.072 * chord_m^(1/6) * vel_ms^-0.046 * displacement_m^0.136 - 0.091 * (-1.301 * angle_deg + 0.525 * chord_m + 1.167 * displacement_m)^2`
- **Energy (Heating):** `1.231 - 2.664 * wall_area^0.086 * glaz_area^-0.052 + 0.119 * surf_area^(-2/5) * wall_area^(3/4) * height^(11/5) * glaz_area^(1/6) - 0.938 * (-1.616 * sin(1.725 * wall_area - 2.419 * roof_area - 0.608 * height - 1.667) - 1.256 * sin(-0.98 * rel_compact + 1.743 * wall_area - pi/2 * roof_area) - 1.238 * height) + 0.087 * glaz_area`
- **Breast Cancer:** `6.183 - 0.515 * worst texture^(5/6) * worst area^(9/4) * worst smoothness^(4/3)`
- **Raisin:** `5.39 - 3.148 * MajorAxisLength`
- **Gallstone:** `1.858 + 2.228 * Intracellular Water (ICW) - 2.425 * Bone Mass (BM) - 1.555 * CRP_ZERO + 3.715 * CRP_LARGE + 1.627 * VitD_deficient + 1.68 * VitD_low`
- **Pima Diabetes:** `-4.191 - 0.776 * age^(-1/2) + 0.24 * (-0.745 * plas)^2 + 0.555 * mass`
