# algo_tabpfn — TabPFN Regressor on Whoop Daily Scores

Dataset: `/home/user/git/whoop/algorithms/algo_xgb/dataset.csv`  
Validation: Leave-One-Out CV  
Total elapsed: 1849.0s

## Results (LOO-CV)

| Target | N | MAE | RMSE | R² | Train s | Predict s |
|---|---|---|---|---|---|---|
| recovery_score | 59 | 11.455 | 16.351 | 0.335 | 54.9 | 475.3 |
| sleep_score | 59 | 8.485 | 14.435 | -0.299 | 58.9 | 549.4 |
| day_strain | 63 | 3.327 | 4.318 | -0.035 | 67.1 | 641.3 |

## Comparison vs other algorithms (MAE)

| Algo | recovery_score | sleep_score | day_strain |
|---|---|---|---|
| algo4_calibrated | 2.76 | 1.99 | — |
| PySR | 6.20 | 3.33 | 1.04 |
| EBM | 13.95 | 9.39 | 3.53 |
| **algo_tabpfn** | **11.45** | **8.48** | **3.33** |
