# Stage II-b Modular Posterior Backend Benchmark & GLMM Decision Report

- Total paired evaluations: 2000 rows (400 per backend)
- Convergence checks: all 9 joint GLMMs and 26 per-task GLMMs satisfied `convergence == 0` and `pdHess == TRUE`.

## Per-Benchmark Descriptive Summary

### kepler
- fullcov_vi      | conv=1.000 | PI95=0.947 (abs_err=0.0135, w=0.0195) | NLL=-3.8766 | MeanCI95=0.917 | BetaCI95=0.899 | fit=2.995s
- meanfield_vi    | conv=1.000 | PI95=0.948 (abs_err=0.0129, w=0.0195) | NLL=-3.8766 | MeanCI95=0.907 | BetaCI95=0.889 | fit=2.983s
- full_laplace    | conv=1.000 | PI95=0.947 (abs_err=0.0134, w=0.0195) | NLL=-3.8766 | MeanCI95=0.910 | BetaCI95=0.889 | fit=0.025s
- mnf             | conv=1.000 | PI95=0.948 (abs_err=0.0127, w=0.0195) | NLL=-3.8766 | MeanCI95=0.909 | BetaCI95=0.889 | fit=3.425s
- readout_laplace | conv=1.000 | PI95=0.948 (abs_err=0.0133, w=0.0196) | NLL=-3.8766 | MeanCI95=0.895 | BetaCI95=0.879 | fit=0.100s

### kepler_real
- fullcov_vi      | conv=1.000 | PI95=0.972 (abs_err=0.0221, w=0.0649) | NLL=-2.4383 | MeanCI95=NA | BetaCI95=NA | fit=3.853s
- meanfield_vi    | conv=1.000 | PI95=0.972 (abs_err=0.0221, w=0.0650) | NLL=-2.4395 | MeanCI95=NA | BetaCI95=NA | fit=3.814s
- full_laplace    | conv=1.000 | PI95=0.972 (abs_err=0.0230, w=0.0653) | NLL=-2.4710 | MeanCI95=NA | BetaCI95=NA | fit=0.032s
- mnf             | conv=1.000 | PI95=0.972 (abs_err=0.0223, w=0.0649) | NLL=-2.4431 | MeanCI95=NA | BetaCI95=NA | fit=5.920s
- readout_laplace | conv=1.000 | PI95=0.972 (abs_err=0.0222, w=0.0650) | NLL=-2.5068 | MeanCI95=NA | BetaCI95=NA | fit=0.094s

### friedman_3layer
- fullcov_vi      | conv=1.000 | PI95=0.946 (abs_err=0.0119, w=4.0065) | NLL=1.4517 | MeanCI95=0.834 | BetaCI95=0.898 | fit=4.269s
- meanfield_vi    | conv=1.000 | PI95=0.946 (abs_err=0.0118, w=4.0157) | NLL=1.4517 | MeanCI95=0.838 | BetaCI95=0.578 | fit=4.404s
- full_laplace    | conv=1.000 | PI95=0.968 (abs_err=0.0273, w=39.2619) | NLL=2.3413 | MeanCI95=0.794 | BetaCI95=0.898 | fit=0.041s
- mnf             | conv=1.000 | PI95=0.947 (abs_err=0.0112, w=4.0118) | NLL=1.4517 | MeanCI95=0.835 | BetaCI95=0.891 | fit=6.277s
- readout_laplace | conv=1.000 | PI95=0.946 (abs_err=0.0111, w=4.0022) | NLL=1.4519 | MeanCI95=0.763 | BetaCI95=0.922 | fit=0.109s

### sindy_3d
- fullcov_vi      | conv=1.000 | PI95=0.948 (abs_err=0.0068, w=0.1962) | NLL=-1.5736 | MeanCI95=0.952 | BetaCI95=0.966 | fit=4.152s
- meanfield_vi    | conv=1.000 | PI95=0.948 (abs_err=0.0067, w=0.1966) | NLL=-1.5736 | MeanCI95=0.946 | BetaCI95=0.966 | fit=4.120s
- full_laplace    | conv=1.000 | PI95=0.968 (abs_err=0.0184, w=1696.0045) | NLL=1.3832 | MeanCI95=0.916 | BetaCI95=0.968 | fit=0.046s
- mnf             | conv=1.000 | PI95=0.948 (abs_err=0.0066, w=0.1963) | NLL=-1.5736 | MeanCI95=0.948 | BetaCI95=0.958 | fit=6.372s
- readout_laplace | conv=1.000 | PI95=0.949 (abs_err=0.0068, w=0.1964) | NLL=-1.5736 | MeanCI95=0.914 | BetaCI95=0.968 | fit=0.117s

## Joint Cross-Benchmark GLMM Contrasts (Ref = fullcov_vi)

### delta_test_nll (Gaussian (identity), n=2000)
- fullcov_vi      | est=-0.0000 [-0.5324, +0.5324] | exp/or=-0.0000 | z=-0.00 | p=1
- meanfield_vi    | est=-0.0003 [-0.7508, +0.7503] | exp/or=-0.0003 | z=-0.00 | p=0.9994
- full_laplace    | est=+0.9534 [+0.2029, +1.7040] | exp/or=0.9534 | z=2.49 | p=0.01278
- mnf             | est=-0.0012 [-0.7518, +0.7494] | exp/or=-0.0012 | z=-0.00 | p=0.9975
- readout_laplace | est=-0.0171 [-0.7676, +0.7335] | exp/or=-0.0171 | z=-0.04 | p=0.9644

### test_nll (Gaussian (identity), n=2000)
- fullcov_vi      | est=-1.6091 [-3.6592, +0.4410] | exp/or=-1.6091 | z=-1.54 | p=0.124
- meanfield_vi    | est=-0.0003 [-0.7425, +0.7419] | exp/or=-0.0003 | z=-0.00 | p=0.9994
- full_laplace    | est=+0.9534 [+0.2082, +1.6986] | exp/or=0.9534 | z=2.51 | p=0.01215
- mnf             | est=-0.0012 [-0.7434, +0.7410] | exp/or=-0.0012 | z=-0.00 | p=0.9974
- readout_laplace | est=-0.0171 [-0.7596, +0.7254] | exp/or=-0.0171 | z=-0.05 | p=0.964

### ci95_mean_cov (Beta (logit), n=1500)
- fullcov_vi      | est=+2.7202 [+1.8760, +3.5644] | exp/or=15.1831 | z=6.32 | p=2.692e-10
- meanfield_vi    | est=+0.3786 [+0.1343, +0.6230] | exp/or=1.4603 | z=3.04 | p=0.002392
- full_laplace    | est=-0.3389 [-0.6243, -0.0535] | exp/or=0.7125 | z=-2.33 | p=0.01993
- mnf             | est=+0.3894 [+0.1432, +0.6356] | exp/or=1.4761 | z=3.10 | p=0.001936
- readout_laplace | est=-0.3795 [-0.6352, -0.1238] | exp/or=0.6842 | z=-2.91 | p=0.003621

### friedman_exact_ci95_mean_cov (Beta (logit), n=315)
- fullcov_vi      | est=+3.2163 [+2.8117, +3.6209] | exp/or=24.9364 | z=15.58 | p=9.822e-55
- meanfield_vi    | est=-0.2551 [-0.4927, -0.0175] | exp/or=0.7749 | z=-2.10 | p=0.03538
- full_laplace    | est=-1.9058 [-2.3627, -1.4489] | exp/or=0.1487 | z=-8.18 | p=2.941e-16
- mnf             | est=-0.1583 [-0.4157, +0.0990] | exp/or=0.8536 | z=-1.21 | p=0.2278
- readout_laplace | est=-0.8574 [-1.1370, -0.5779] | exp/or=0.4242 | z=-6.01 | p=1.841e-09

### pi95_cov (Beta (logit), n=2000)
- fullcov_vi      | est=+3.1113 [+2.6442, +3.5785] | exp/or=22.4510 | z=13.05 | p=5.995e-39
- meanfield_vi    | est=+0.0007 [-0.5950, +0.5965] | exp/or=1.0007 | z=0.00 | p=0.998
- full_laplace    | est=+0.5119 [-0.0904, +1.1143] | exp/or=1.6685 | z=1.67 | p=0.09576
- mnf             | est=+0.0095 [-0.5862, +0.6053] | exp/or=1.0096 | z=0.03 | p=0.975
- readout_laplace | est=+0.0084 [-0.5873, +0.6042] | exp/or=1.0085 | z=0.03 | p=0.9778

### pi95_abs_err (Gamma (log), n=2000)
- fullcov_vi      | est=-4.5330 [-4.9281, -4.1378] | exp/or=0.0107 | z=-22.48 | p=5.859e-112
- meanfield_vi    | est=-0.0313 [-0.3645, +0.3019] | exp/or=0.9692 | z=-0.18 | p=0.854
- full_laplace    | est=+0.5537 [+0.2195, +0.8879] | exp/or=1.7396 | z=3.25 | p=0.001166
- mnf             | est=-0.0466 [-0.3798, +0.2867] | exp/or=0.9545 | z=-0.27 | p=0.7843
- readout_laplace | est=-0.0409 [-0.3740, +0.2923] | exp/or=0.9600 | z=-0.24 | p=0.81

### pi95_width (Gamma (log), n=2000)
- fullcov_vi      | est=-1.7308 [-4.4033, +0.9417] | exp/or=0.1771 | z=-1.27 | p=0.2043
- meanfield_vi    | est=+0.0013 [-2.2914, +2.2941] | exp/or=1.0013 | z=0.00 | p=0.9991
- full_laplace    | est=+2.8386 [+0.5436, +5.1335] | exp/or=17.0913 | z=2.42 | p=0.01534
- mnf             | est=+0.0006 [-2.2922, +2.2933] | exp/or=1.0006 | z=0.00 | p=0.9996
- readout_laplace | est=+0.0008 [-2.2919, +2.2936] | exp/or=1.0008 | z=0.00 | p=0.9994

### beta_ci95_cov (Beta (logit), n=1310)
- fullcov_vi      | est=+1.9615 [+1.5734, +2.3495] | exp/or=7.1099 | z=9.91 | p=3.873e-23
- meanfield_vi    | est=-0.4821 [-0.9751, +0.0110] | exp/or=0.6175 | z=-1.92 | p=0.05532
- full_laplace    | est=-0.0106 [-0.5002, +0.4790] | exp/or=0.9895 | z=-0.04 | p=0.9662
- mnf             | est=-0.0431 [-0.5328, +0.4466] | exp/or=0.9578 | z=-0.17 | p=0.8631
- readout_laplace | est=+0.0125 [-0.4772, +0.5022] | exp/or=1.0126 | z=0.05 | p=0.9602

### post_fit_sec (Gamma (log), n=2000)
- fullcov_vi      | est=+1.3304 [+1.1488, +1.5119] | exp/or=3.7824 | z=14.36 | p=8.812e-47
- meanfield_vi    | est=+0.0023 [-0.1333, +0.1378] | exp/or=1.0023 | z=0.03 | p=0.974
- full_laplace    | est=-4.6830 [-4.8185, -4.5475] | exp/or=0.0093 | z=-67.72 | p=0
- mnf             | est=+0.3440 [+0.2085, +0.4795] | exp/or=1.4106 | z=4.98 | p=6.522e-07
- readout_laplace | est=-3.5912 [-3.7267, -3.4556] | exp/or=0.0276 | z=-51.93 | p=0

