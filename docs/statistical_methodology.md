# Statistical Methodology & Monitoring Limitations

ModelWatch prioritizes statistical discipline over noisy, indiscriminate p-value alerting.

## 1. Feature Drift Selection Matrix

| Feature Type | Primary Effect Size | Hypothesis Test | Additional Distance | Safeguards |
| --- | --- | --- | --- | --- |
| **Numerical** | PSI (quantile bins from baseline, ε = 1e-6 smoothing) | Two-sample Kolmogorov–Smirnov (`scipy.stats.ks_2samp`) | Jensen–Shannon (base-2) & std-normalized Wasserstein | Minimum sample gate (`min_sample_size`, default 30) |
| **Categorical** | PSI (baseline levels + `<UNKNOWN>` bucket) | Chi-square contingency (`scipy.stats.chi2_contingency`) | Jensen–Shannon (base-2) | Chi-square runs **only** if ≥80% of expected cells ≥ 5 and min expected cell ≥ 1 |

## 2. Multiple Testing & Practical vs. Statistical Significance
- Monitoring 10–50 features simultaneously inflates false-positive rates under unadjusted α = 0.05. ModelWatch applies **Benjamini–Hochberg FDR** adjustment (`fdr_bh`, configurable to `bonferroni` or `none`) across all tested features in an evaluation run.
- **Large-sample trap prevention:** On thousands of samples, a trivially small mean shift can produce `p < 1e-6`. ModelWatch requires **practical effect size** (`PSI >= psi_warning_threshold`, `JS >= js_warning_threshold`, or normalized Wasserstein `>= 0.25`) before elevating status to `warning` or `critical`. Statistically significant shifts with negligible effect size are transparently documented and kept `healthy`.

## 3. Prediction Drift vs. Performance Degradation
- **Prediction drift** measures changes in output frequencies, continuous output distributions, or confidence scores. It cannot prove accuracy has declined (for instance, a real surge in high-risk traffic will legitimately increase positive predictions while accuracy remains high).
- **Performance monitoring** requires matched ground-truth outcomes. When labeled samples fall below the minimum threshold, ModelWatch reports performance as **`unavailable`** along with exact ground-truth coverage — it never fabricates accuracy or substitutes model confidence for accuracy.
- Binomial accuracy reports **95% Wilson score confidence intervals**; regression MAE reports standard-error 95% confidence intervals.

## 4. Explainability Limitations
- When a scikit-learn artifact is attached, ModelWatch runs genuine `shap.TreeExplainer` / `LinearExplainer` and aggregates transformed one-hot columns back to raw features.
- SHAP values reflect **observational model attribution**, NOT causal effect, and can divide credit across correlated proxy features.
- For prediction-only models without an uploaded artifact, ModelWatch provides transparent statistical associations (Spearman `|r|`, correlation ratio, and baseline z-scores) rather than fabricated SHAP charts.

## 5. Responsible Retraining Recommendations
- Recommendations are deterministic and evidence-linked.
- ModelWatch prioritizes **data pipeline / schema fixes** and **ground-truth collection** before suggesting retraining, and never recommends retraining from a single isolated drift test.
