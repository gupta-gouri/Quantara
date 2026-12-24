# Hybrid Volatility Modelling: GARCH-SVR

## 1. Research Objective

The objective of this experiment is to investigate whether combining an econometric volatility model with a machine-learning model can improve next-session volatility forecasting for the NIFTY 50 index.

The experiment combines:

- **Student-t GARCH(1,1):** Captures conditional heteroskedasticity, volatility clustering and persistence.
- **Support Vector Regression (SVR):** Captures nonlinear relationships between engineered market features and next-session realized variance.

The hybrid model uses a weighted combination of calibrated GARCH and SVR forecasts.

The central research question is:

> Does combining econometric and machine-learning approaches improve next-session volatility forecasting compared with using either model independently?

---

## 2. Dataset and Target Variable

The experiment uses historical daily NIFTY 50 OHLCV data from January 2015 to December 2026.

The processed dataset contains 2,940 observations.

### 2.1 Target Variable

The Garman-Klass estimator is used to approximate daily variance from OHLC prices:

\[
GK_t =
\frac{1}{2}\left(\ln\frac{H_t}{L_t}\right)^2
-
(2\ln 2-1)\left(\ln\frac{C_t}{O_t}\right)^2
\]

The prediction target is the next trading session's Garman-Klass variance:

\[
Target_t = GK_{t+1}
\]

This makes the task a one-step-ahead volatility forecasting problem.

### 2.2 Input Features

Nine features are used:

1. Log return
2. Return lag 1
3. Return lag 5
4. Rolling mean over 5 sessions
5. Rolling standard deviation over 5 sessions
6. Rolling standard deviation over 20 sessions
7. Garman-Klass variance
8. Parkinson variance
9. Rogers-Satchell variance

The feature matrix contains nine predictors.

---

## 3. Chronological Data Splitting

The dataset is divided chronologically to prevent future information from entering model training.

| Dataset | Observations | Predictor date range |
|---|---:|---|
| Training | 2,043 | 2015-02-02 to 2023-05-23 |
| Validation | 438 | 2023-05-24 to 2025-02-27 |
| Test | 438 | 2025-02-28 to 2026-12-10 |

The corresponding target dates extend through 2026-12-11.

For the final SVR model, training and validation observations are combined, giving 2,481 observations.

The final GARCH model uses 2,500 available return observations through 2025-02-27.

---

## 4. Individual Model Configurations

### 4.1 Student-t GARCH(1,1)

A constant-mean GARCH(1,1) model with a standardized Student-t error distribution is fitted.

The model is specified as:

\[
r_t = \mu + \epsilon_t
\]

\[
\epsilon_t = \sigma_t z_t
\]

\[
\sigma_t^2 =
\omega +
\alpha\epsilon_{t-1}^2 +
\beta\sigma_{t-1}^2
\]

The estimated training parameters are:

| Parameter | Estimate |
|---|---:|
| Mean (\(\mu\)) | 0.0822 |
| Omega (\(\omega\)) | 0.0244 |
| Alpha (1) | 0.0797 |
| Beta (1) | 0.8943 |
| Degrees of freedom (\(\nu\)) | 6.9413 |

The volatility persistence is:

\[
\alpha+\beta=0.9740
\]

This indicates highly persistent conditional volatility.

Returns are multiplied by 100 before GARCH estimation for numerical stability. Forecast variances are subsequently converted back to decimal variance units by dividing by 10,000.

### 4.2 Support Vector Regression

An RBF-kernel SVR is used to model nonlinear relationships between engineered features and next-session Garman-Klass variance.

The configuration is:

| Hyperparameter | Value |
|---|---|
| Kernel | RBF |
| C | 0.1 |
| Epsilon | 0.05 |
| Gamma | scale |

StandardScaler is fitted using training data only during validation. For final testing, the model and scalers are refitted using combined training and validation data.

Negative variance predictions are clipped to a small positive floor of \(10^{-12}\) before evaluation.

---

## 5. GARCH Calibration

GARCH forecasts close-to-close conditional return variance, whereas the target variable is next-session Garman-Klass variance.

Since these represent different variance measures, their scales may differ.

A calibration factor is estimated using validation observations:

\[
k =
\frac{\operatorname{Mean}(GK_{\text{validation}})}
{\operatorname{Mean}(GARCH_{\text{validation}})}
\]

The estimated calibration factor is:

\[
\boxed{k=0.609716}
\]

Calibrated GARCH forecasts are obtained using:

\[
\hat{GK}_{GARCH,t+1}
=
k \times \hat{\sigma}_{t+1}^{2}
\]

The calibration factor is frozen before test evaluation and is not estimated using test observations.

---

## 6. Hybrid Model Architecture

The hybrid model combines calibrated GARCH and SVR predictions through weighted averaging.

\[
\hat{y}_{Hybrid} =
w\hat{y}_{GARCH}
+
(1-w)\hat{y}_{SVR}
\]

The GARCH weight is selected through a validation-based grid search, minimizing QLIKE.

The tested GARCH weights range from 0 to 1 in increments of 0.01.

### 6.1 Optimal Validation Weights

The best tested configuration is:

| Component | Weight |
|---|---:|
| Calibrated GARCH | 0.83 |
| SVR | 0.17 |

The selected hybrid configuration is therefore:

\[
\boxed{
\hat{y}_{Hybrid}
=
0.83\hat{y}_{GARCH}
+
0.17\hat{y}_{SVR}
}
\]

Validation QLIKE:

\[
-9.170477
\]

The weights and calibration factor are frozen before final test evaluation.

---

## 7. Evaluation Metrics

Three metrics are used to assess forecasting performance.

### 7.1 Mean Squared Error (MSE)

\[
MSE =
\frac{1}{n}
\sum_{t=1}^{n}
(y_t-\hat{y}_t)^2
\]

MSE penalizes large forecasting errors more heavily.

### 7.2 Mean Absolute Error (MAE)

\[
MAE =
\frac{1}{n}
\sum_{t=1}^{n}
|y_t-\hat{y}_t|
\]

MAE measures the average absolute forecasting error.

### 7.3 Quasi-Likelihood Loss (QLIKE)

\[
QLIKE =
\frac{1}{n}
\sum_{t=1}^{n}
\left[
\ln(\hat{y}_t)+
\frac{y_t}{\hat{y}_t}
\right]
\]

QLIKE is used to evaluate variance forecasts. Lower values indicate better performance when comparing models against the same target.

QLIKE values can be negative when the predicted variances are smaller than one.

---

## 8. Final Test Results

The final models are evaluated on 438 untouched test observations.

| Model | MSE | MAE | QLIKE |
|---|---:|---:|---:|
| Calibrated GARCH | 1.274199e-09 | 0.000025 | -9.248169 |
| SVR | **1.030178e-09** | **0.000021** | **-9.270083** |
| Hybrid GARCH-SVR | 1.189050e-09 | 0.000024 | -9.255822 |

### 8.1 Results Interpretation

SVR achieves the lowest MSE, MAE and QLIKE on the test dataset.

The hybrid model improves upon standalone GARCH across all three metrics but does not outperform SVR.

The hybrid's test MSE is approximately 15.6% higher than SVR's, while its MAE is approximately 14.3% higher.

Although the hybrid improves upon GARCH, the SVR model demonstrates the strongest observed overall forecasting performance.

---

## 9. Statistical Significance Testing

Pairwise forecasting loss comparisons are conducted using HAC-robust tests of the mean daily QLIKE loss differential.

The tests use Newey-West HAC standard errors with five lags.

Holm correction is applied to account for the three pairwise comparisons.

### 9.1 Diebold-Mariano-Style Test Results

| Comparison | Mean Loss Difference | DM Statistic | P-value | Holm Adjusted P-value |
|---|---:|---:|---:|---:|
| GARCH vs SVR | 0.021915 | 1.889777 | 0.058788 | 0.117576 |
| GARCH vs Hybrid | 0.007654 | 4.959476 | 7.068351e-07 | 0.000002 |
| SVR vs Hybrid | -0.014261 | -1.400086 | 0.161488 | 0.161488 |

A positive mean loss difference indicates that the second model has lower average QLIKE loss.

### 9.2 Interpretation

- **GARCH vs SVR:** SVR has lower observed QLIKE, but the difference is not statistically significant after Holm correction.
- **GARCH vs Hybrid:** Hybrid has significantly lower QLIKE than GARCH.
- **SVR vs Hybrid:** SVR has lower observed QLIKE, but the difference is not statistically significant.

The results indicate that the hybrid model significantly improves upon GARCH, but its difference from SVR is not statistically established.

The implemented test uses HAC-robust inference on the mean loss differential. It does not include the Harvey-Leybourne-Newbold small-sample correction.

---

## 10. Volatility Regime Analysis

The test observations are divided into low, medium and high volatility regimes using the one-third and two-thirds quantiles of actual test-period Garman-Klass variance.

This analysis is retrospective and is used to examine model behaviour under different realized volatility conditions.

### 10.1 Regime-wise Results

| Regime | Model | MSE | MAE | QLIKE |
|---|---|---:|---:|---:|
| Low | GARCH | 8.365028e-10 | 0.000024 | -9.969557 |
| Low | SVR | **3.857923e-10** | **0.000017** | **-10.076645** |
| Low | Hybrid | 7.364885e-10 | 0.000023 | -9.986144 |
| Medium | GARCH | 7.689206e-10 | 0.000017 | -9.412762 |
| Medium | SVR | **2.684095e-10** | **0.000011** | **-9.462519** |
| Medium | Hybrid | 6.515674e-10 | 0.000016 | -9.422543 |
| High | GARCH | 2.217174e-09 | 0.000034 | **-8.362187** |
| High | SVR | 2.436332e-09 | 0.000035 | -8.271086 |
| High | Hybrid | **2.179095e-09** | 0.000034 | -8.358780 |

### 10.2 Observations

**Low-volatility regime:**

SVR performs best across all three metrics.

**Medium-volatility regime:**

SVR again achieves the lowest MSE, MAE and QLIKE.

**High-volatility regime:**

The hybrid achieves the lowest MSE, while GARCH achieves the lowest QLIKE. GARCH and hybrid have approximately equal MAE at the displayed precision.

These findings suggest that the relative performance of the models varies across realized volatility conditions.

However, the regime labels depend on actual future variance and cannot be directly used as real-time regime indicators.

---

## 11. Forecast Error Analysis

Forecast error is defined as:

\[
e_t = y_t-\hat{y}_t
\]

Positive errors represent underestimation, while negative errors represent overestimation.

### 11.1 Error Summary

| Statistic | GARCH | SVR | Hybrid |
|---|---:|---:|---:|
| Mean Error | -0.000008 | 4.576056e-07 | -0.000007 |
| Standard Deviation | 0.000035 | 0.000032 | 0.000034 |
| Minimum | -0.000136 | -0.000074 | -0.000125 |
| Maximum | 0.000136 | 0.000190 | 0.000135 |

SVR has a mean error close to zero and the lowest error standard deviation.

GARCH and hybrid show negative mean errors, indicating average overestimation.

The absolute forecast error versus actual volatility plot shows that errors generally increase with realized variance.

All three models struggle to capture the largest individual volatility spikes.

---

## 12. Key Research Findings

The experiment produces the following findings:

1. The calibrated GARCH-SVR hybrid improves upon standalone GARCH in terms of MSE, MAE and QLIKE on the test dataset.
2. SVR achieves the best observed overall test performance across all three evaluation metrics.
3. The hybrid model achieves the lowest MSE in the high-volatility regime.
4. GARCH achieves the lowest QLIKE in the high-volatility regime.
5. SVR performs best across all three metrics in low- and medium-volatility regimes.
6. HAC-robust statistical testing with Holm correction establishes a significant QLIKE improvement of the hybrid over GARCH.
7. The observed QLIKE advantage of SVR over the hybrid is not statistically significant.
8. All three models exhibit larger forecasting errors during elevated realized volatility conditions.

---

## 13. Limitations

1. **Variance proxy mismatch:** GARCH estimates close-to-close conditional return variance, whereas the prediction target is Garman-Klass OHLC variance. Calibration addresses average scale differences but does not eliminate differences between the underlying variance measures.

2. **Static hybrid weights:** The hybrid uses a fixed 83:17 weighting scheme. Its performance may vary across market conditions.

3. **Calibration stability:** The calibration factor is estimated on validation data and assumed to remain applicable to the test period.

4. **Extreme volatility prediction:** All models struggle to capture sudden and extreme realized volatility spikes.

5. **Retrospective regime classification:** Volatility regimes are defined using actual test-period variance and therefore cannot be directly used for real-time model selection.

6. **Statistical test limitations:** The HAC-robust loss differential tests use asymptotic inference and do not incorporate the HLN small-sample correction.

7. **Market specificity:** The experiment focuses on NIFTY 50. The findings may not generalize to other indices, asset classes or markets.

---

## 14. Future Improvements

Potential directions for further research include:

- Developing adaptive or regime-dependent hybrid weights.
- Investigating nonlinear stacking and meta-learning approaches.
- Exploring volatility regime prediction using information available at forecast time.
- Evaluating additional OHLC-based variance estimators.
- Investigating asymmetric volatility models and alternative heavy-tailed distributions.
- Testing rolling and expanding-window recalibration.
- Evaluating robustness across different market indices and test periods.
- Incorporating uncertainty intervals and probabilistic forecast evaluation.

---

## 15. Final Conclusion

The experiment investigated whether combining econometric and machine-learning approaches could improve next-session NIFTY 50 volatility forecasting.

The Student-t GARCH(1,1) model captured persistent conditional volatility, while RBF-SVR provided nonlinear forecasting capability using engineered market features.

A validation-optimized hybrid with 83% calibrated GARCH and 17% SVR improved upon standalone GARCH on the final test set. However, SVR achieved the lowest observed MSE, MAE and QLIKE.

Statistical testing confirmed that the hybrid significantly improved upon GARCH under QLIKE, while the observed difference between SVR and the hybrid was not statistically significant.

The regime-wise analysis further indicated that model performance varies with realized volatility conditions. SVR performed particularly well during low- and medium-volatility periods, whereas GARCH and the hybrid were more competitive during high-volatility conditions.

Overall, the experiment demonstrates that combining econometric and machine-learning models can provide improvements over an econometric baseline, but hybridization does not guarantee better forecasting performance than the strongest individual model.

For this experiment, **SVR remains the best-performing standalone forecasting model**, while the GARCH-SVR hybrid provides a useful alternative for further investigation.
