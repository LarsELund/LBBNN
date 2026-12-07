# Full-Covariance Cholesky Weight-Only VI Post-Training (10-Seed Matched Trial)

- **Total paired seeds evaluated:** 40 (4 benchmarks x 10 seeds, all `nested_ok == TRUE`)
- **Prior parity:** Exact same $\sigma_w = 5.0$ and Jeffreys $p(\sigma_{\epsilon,r}^2) \propto 1/\sigma_{\epsilon,r}^2$ as Phase I & Phase II
- **VI budget:** 400 Adam steps, 32 antithetic MC draws, 2,000 posterior predictive evaluation draws

## Side-by-Side UQ Comparison (Last-Layer Student-t vs. Full-Covariance VI)

| Benchmark | $k_{\text{free}}$ | Method | PI95 Cov | PI95 Width | Test NLL | Epistemic Mean CI95 Cov | Beta CI95 Cov | $\hat{\sigma}$ | Test RMSE | VI Sec (Fit / Total) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kepler | 1.0 | Last-Layer Student-t | 0.947 | 0.0199 | -3.8644 | 0.900 | 0.900 | 0.0050 | 0.0051 | --- |
| kepler | 1.0 | Full-Cov Cholesky VI | 0.946 | 0.0198 | -3.8643 | 0.900 | 0.900 | 0.0051 | 0.0051 | 5.08s / 5.57s |
| sindy_3d | 13.3 | Last-Layer Student-t | 0.950 | 0.1978 | -1.5698 | 0.940 | 0.980 | 0.0502 | 0.0503 | --- |
| sindy_3d | 13.3 | Full-Cov Cholesky VI | 0.949 | 0.1975 | -1.5697 | 0.968 | 0.980 | 0.0503 | 0.0503 | 7.09s / 8.15s |
| kepler_real | 4.0 | Last-Layer Student-t | 0.971 | 0.0674 | -2.6262 | --- | --- | 0.0171 | 0.0164 | --- |
| kepler_real | 4.0 | Full-Cov Cholesky VI | 0.971 | 0.0673 | -2.6284 | --- | --- | 0.0172 | 0.0164 | 7.22s / 7.84s |
| friedman_3layer | 6.7 | Last-Layer Student-t | 0.952 | 4.2441 | 1.4897 | 0.700 | 1.000 | 1.0763 | 1.0831 | --- |
| friedman_3layer | 6.7 | Full-Cov Cholesky VI | 0.952 | 4.2530 | 1.4898 | 0.806 | 1.000 | 1.0809 | 1.0831 | 7.36s / 8.16s |

## Decision Gate Summary
- **(a) Friedman epistemic mean CI95 coverage:** 0.806 (Last-Layer baseline 0.700) -> **BELOW TARGET**
- **(b) Nominal ~95% PI coverage & equal/better Test NLL across all 4 tasks:** min VI PI95=0.946, max=0.971 -> **PASS**
- **(c) Overhead < 5s per seed:** max mean total VI time = 8.16s (fit = 7.36s) -> **EXCEEDS 5s**
- **Overall Gate Verdict:** **PARTIAL / REVIEW NEEDED**
