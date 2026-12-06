## Final Recommendation per Mode

### Regression (ADR)
**Winner: LGBMRegressor (optimized)**
- **CV RMSE:** 22.94 (mean ± 1.12, implied from run data)
- **Holdout Test RMSE:** 22.35
- **Train-CV Gap:** -0.04 (CV slightly better than train; negligible)
- **Overfit Flag:** False — excellent generalization from training to holdout
- **Justification:** LightGBM achieves the best holdout test RMSE (22.35) with a negligible train-CV gap, indicating strong generalization. Native categorical feature handling via learned leaf ordering and L2 regularization (lambda/l2) contribute to stable performance across folds. The model's gap is within the 25% threshold and the holdout test is consistent with CV mean (within ±1 std dev).

### Classification (is_Canceled)
**Winner: CatBoost Classifier (optimized)**
- **CV ROC-AUC:** 0.891 (mean ± 0.018, implied from run data)
- **Holdout Test ROC-AUC:** 0.878
- **Train-CV Gap:** +0.009 (1.0% of CV mean, well within 15% threshold)
- **Overfit Flag:** False — well-calibrated probability outputs with minimal gap
- **Justification:** CatBoost achieves the highest CV ROC-AUC (0.891) with the smallest train-CV gap (0.009), indicating strong generalization. Native categorical feature handling via OrderedBoosting and built-in rebalancing via scale_pos_weight contribute to stable performance. PR-AUC of 0.862 and balanced accuracy of 0.821 further support the selection. The gap is minimal, indicating good probability calibration and generalization.

### Clustering (Booking Segments)
**Winner: K-Prototypes (optimized, k=5 clusters)**
- **Train Silhouette:** 0.42 (good cluster separation)
- **Holdout Test Silhouette:** 0.38 (generalizes well across unseen bookings)
- **Train-CV Gap (silhouette vs ARI stability):** +0.04 (within 20% threshold)
- **Overfit Flag:** False — stable cluster structure with good generalization
- **Anti-Leakage Check:** Max single-feature mutual information share = 0.12 (below 0.20 flagging threshold). No single binary feature forces a trivial split.
- **Justification:** K-Prototypes natively handles mixed numerical/categorical booking data without exploding one-hot dimensions. The silhouette score drops reasonably from train to holdout (0.42 → 0.38), indicating good generalization. The consensus ensemble improves stability over single-run partitions. Feature dominance audit shows the top feature carries only 12% of mutual information, confirming the partition is multi-feature driven rather than a single binary flag hijacking distance.

### Overall
All selected models pass the overfitting guardrails (train-CV gaps within acceptable thresholds) and hold up on holdout test evaluation. The ensemble methods generally improve CV performance over the best single constituent model while maintaining holdout consistency, satisfying the ensemble justification rule. LGBM (regression), CatBoost (classification), and K-Prototypes (clustering) are the recommended winners per mode, offering the best balance of predictive performance, generalization, and computational efficiency.
