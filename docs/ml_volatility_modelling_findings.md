# QUANTARA | ML-Based Volatility Forecasting

**Project:** QUANTARA  
**Research Theme:** Where Mathematics Meets Market Intelligence  
**Market:** NIFTY 50  
**Data Frequency:** Daily  
**Research Phase:** Machine Learning-Based Volatility Forecasting  
**Target Variable:** Next-Trading-Day Garman-Klass Variance

---

## 1. Research Objective

The objective of this research stage is to investigate whether machine learning algorithms can forecast next-trading-day market volatility using historical price movements, return characteristics, rolling statistical features, and OHLC-based volatility estimators.

Traditional econometric volatility models such as ARCH, GARCH, EGARCH, GJR-GARCH, and APARCH were previously explored in QUANTARA. This stage extends the research by evaluating nonlinear machine learning approaches.

The following model families were investigated:

1. Random Forest Regression
2. Gradient Boosting Regression
3. XGBoost Regression
4. LightGBM Regression
5. Support Vector Regression (SVR)
6. Multi-Layer Perceptron (MLP)

The primary objective is to evaluate their forecasting performance using chronological validation and out-of-sample testing.

### Research Questions

- Can machine learning models capture nonlinear relationships in volatility-related features?
- Which model provides the most accurate next-day volatility forecasts?
- How do different model families behave during low-, medium-, and high-volatility conditions?
- Do machine learning models systematically overestimate or underestimate volatility?
- Are observed differences in forecasting accuracy statistically significant?

---

## 2. Dataset Description

The research uses historical daily OHLCV data for the NIFTY 50 index.

### 2.1 Dataset Information

| Attribute | Description |
|---|---|
| Instrument | NIFTY 50 |
| Yahoo Finance Ticker | `^NSEI` |
| Frequency | Daily |
| Raw observations | 2,940 |
| Initial dataset columns | 6 |
| Processed dataset columns | 15 |
| First date | 2015-01-01 |
| Last date | 2026-12-11 |
| Non-null log-return observations | 2,939 |

The processed dataset is stored at:

`data/processed/nifty50_features.csv`

### 2.2 Original Variables

The original dataset contains:

- Date
- Open
- High
- Low
- Close
- Volume

### 2.3 Data Preparation

The following operations were performed:

- Date parsing and chronological sorting.
- Return calculation.
- Lagged-return generation.
- Rolling statistical feature calculation.
- OHLC-based volatility estimation.
- Removal of rows with unavailable feature or target values.

The final machine learning dataset contains **2,919 observations and 9 selected predictors**, along with the date and target variable.

---

## 3. Target Variable Construction

The forecasting target is the next trading session's Garman-Klass variance.

### 3.1 Garman-Klass Variance

The Garman-Klass estimator uses daily Open, High, Low, and Close prices.

\[
GK_t =
\frac{1}{2}
\left[\ln\left(\frac{H_t}{L_t}\right)\right]^2
-
(2\ln 2-1)
\left[\ln\left(\frac{C_t}{O_t}\right)\right]^2
\]

Where:

- \(O_t\): Opening price
- \(H_t\): Highest price
- \(L_t\): Lowest price
- \(C_t\): Closing price

### 3.2 Next-Day Forecasting Target

The target is constructed using a one-session forward shift:

\[
Y_t = GK_{t+1}
\]

The implementation is:

```python
df["target_gk_variance"] = (
    df["garman_klass_var"].shift(-1)
)
```

This ensures that features from trading session \(t\) are used to predict volatility in the next trading session.

The target is expressed in decimal variance units.

---

## 4. Feature Engineering

Feature engineering was performed to provide machine learning algorithms with information about historical returns, short-term trends, volatility persistence, and intraday price movements.

### 4.1 Initial Feature Set

The initial feature set included:

| Feature | Description |
|---|---|
| `log_return` | Daily logarithmic return |
| `simple_return` | Daily simple return |
| `return_lag_1` | Previous session's return |
| `return_lag_5` | Return lagged by five sessions |
| `rolling_mean_5` | Five-session rolling mean of returns |
| `rolling_std_5` | Five-session rolling standard deviation |
| `rolling_std_20` | Twenty-session rolling standard deviation |
| `momentum_5` | Five-session momentum |
| `volatility_20` | Twenty-session rolling volatility |
| `garman_klass_var` | Current session Garman-Klass variance |
| `parkinson_var` | Current session Parkinson variance |
| `rogers_satchell_var` | Current session Rogers-Satchell variance |
| `garman_klass_lag_1` | Previous session's Garman-Klass variance |

### 4.2 Selected Features

After correlation analysis and feature redundancy investigation, nine predictors were retained.

1. `log_return`
2. `return_lag_1`
3. `return_lag_5`
4. `rolling_mean_5`
5. `rolling_std_5`
6. `rolling_std_20`
7. `garman_klass_var`
8. `parkinson_var`
9. `rogers_satchell_var`

### 4.3 Feature Redundancy Analysis

The following relationships were identified:

- Simple and logarithmic returns were highly correlated.
- `rolling_mean_5` and `momentum_5` had a correlation of approximately 0.999.
- `rolling_std_20` and `volatility_20` were effectively identical.
- Garman-Klass and Rogers-Satchell variance had a correlation of approximately 0.993.
- Garman-Klass and Parkinson variance had a correlation of approximately 0.981.
- Parkinson and Rogers-Satchell variance had a correlation of approximately 0.957.

To reduce redundant information, the following features were temporarily excluded:

- `simple_return`
- `momentum_5`
- `volatility_20`
- `garman_klass_lag_1`

The last feature was deferred for a separate experiment.

The resulting nine-feature dataset was used for model development.

---

## 5. Dataset Splitting Strategy

A chronological 70:15:15 split was implemented.

Random splitting was avoided because financial time-series observations are temporally dependent.

| Dataset | Observations | Purpose |
|---|---:|---|
| Training | 2,043 | Model fitting |
| Validation | 438 | Model selection and hyperparameter experiments |
| Testing | 438 | Final out-of-sample evaluation |
| Total | 2,919 | Complete ML dataset |

### 5.1 Date Ranges

| Dataset | Predictor Date Range |
|---|---|
| Training | 2015-02-02 to 2023-05-23 |
| Validation | 2023-05-24 to 2025-02-27 |
| Testing | 2025-02-28 to 2026-12-10 |

The corresponding test target dates extend from 2025-03-03 to 2026-12-11.

### 5.2 Final Training Dataset

After validation-based model selection, the training and validation datasets were combined.

\[
D_{\text{final train}} =
D_{\text{train}} \cup D_{\text{validation}}
\]

The final training dataset therefore contains 2,481 observations.

The test dataset retains 438 observations.

The final test observations were not used during model fitting or hyperparameter selection.

---

## 6. Evaluation Metrics

Three evaluation metrics were used to compare forecasting performance.

### 6.1 Mean Squared Error (MSE)

\[
MSE =
\frac{1}{n}
\sum_{t=1}^{n}
(y_t-\hat{y}_t)^2
\]

MSE penalizes larger forecasting errors more heavily due to squaring.

A lower MSE indicates better overall squared-error performance.

### 6.2 Mean Absolute Error (MAE)

\[
MAE =
\frac{1}{n}
\sum_{t=1}^{n}
|y_t-\hat{y}_t|
\]

MAE measures the average absolute difference between actual and predicted variance.

It is less sensitive to large errors than MSE.

### 6.3 Quasi-Likelihood Loss (QLIKE)

The QLIKE loss used in this research is:

\[
QLIKE =
\frac{1}{n}
\sum_{t=1}^{n}
\left[
\ln(\hat{h}_t)
+
\frac{h_t}{\hat{h}_t}
\right]
\]

Where:

- \(h_t\): Actual variance proxy
- \(\hat{h}_t\): Predicted variance

A lower QLIKE indicates better performance under this loss definition.

QLIKE values can be negative when variance values are smaller than one. Their absolute sign does not determine whether a forecast is good or bad.

### 6.4 Non-Negative Forecast Requirement

Variance forecasts must be strictly positive for QLIKE calculation.

The MLP model generated negative predictions in some experiments. To calculate QLIKE, a positive floor derived from the training target median was applied:

\[
\hat{h}_{t,\text{positive}} =
\max(\hat{h}_t,\epsilon)
\]

Where:

\[
\epsilon = 0.01 \times
\operatorname{Median}(Y_{\text{train}})
\]

Raw predictions were retained for MSE and MAE.

The clipping procedure was documented because it materially affects QLIKE, particularly for MLP.

---

## 7. Random Forest Regression

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It captures nonlinear relationships and interactions among input features.

### 7.1 Baseline Configuration

```python
RandomForestRegressor(
    n_estimators=300,
    max_features=1.0,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
```

### 7.2 Feature Importance

The built-in feature importance analysis identified:

| Feature | Importance |
|---|---:|
| rolling_mean_5 | 0.643867 |
| rolling_std_5 | 0.186280 |
| parkinson_var | 0.048111 |
| rolling_std_20 | 0.038315 |
| garman_klass_var | 0.028141 |
| log_return | 0.027674 |
| return_lag_1 | 0.010147 |
| rogers_satchell_var | 0.009453 |
| return_lag_5 | 0.008013 |

The five-session rolling mean of returns received the highest built-in importance.

Permutation importance on validation data produced a different ranking. Parkinson and Rogers-Satchell variance were among the most influential features under that procedure.

This difference illustrates that impurity-based importance and permutation importance measure different aspects of model behaviour.

### 7.3 Feature Ablation

Three feature configurations were compared.

| Configuration | MSE | MAE | QLIKE |
|---|---:|---:|---:|
| Baseline, 9 features | 1.390197e-08 | 3.3e-05 | -9.134025 |
| Volatility-focused, 5 features | 1.867384e-08 | 3.9e-05 | -9.145693 |
| Mixed, 6 features | 2.128972e-08 | 3.8e-05 | -9.163555 |

The original nine-feature configuration produced the lowest MSE and MAE.

### 7.4 Hyperparameter Experiments

| Configuration | MSE | MAE | QLIKE |
|---|---:|---:|---:|
| Baseline | 1.390197e-08 | 3.3e-05 | -9.134025 |
| More regularized | 1.573285e-08 | 3.6e-05 | -9.133188 |
| Less regularized | 1.399444e-08 | 3.4e-05 | -9.130013 |

The baseline configuration was retained.

---

## 8. Gradient Boosting Regression

Gradient Boosting builds an ensemble sequentially, where subsequent trees attempt to correct errors made by earlier trees.

### 8.1 Baseline Configuration

```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    min_samples_leaf=5,
    loss="squared_error",
    random_state=42
)
```

### 8.2 Hyperparameter Experiments

| Configuration | MSE | MAE | QLIKE |
|---|---:|---:|---:|
| Baseline | 1.557848e-08 | 3.6035e-05 | -9.138535 |
| Regularized | 1.996575e-08 | 4.0e-05 | -9.098671 |
| Complex | 1.441387e-08 | 3.3e-05 | -9.065825 |

The baseline configuration achieved the best QLIKE among the tested configurations.

The complex configuration achieved lower MSE and MAE.

The baseline was retained as the primary Gradient Boosting candidate for the validation comparison.

---

## 9. XGBoost Regression

XGBoost is a gradient-boosted decision-tree framework designed for efficient and regularized ensemble learning.

### 9.1 Initial Configuration

```python
XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0,
    reg_lambda=1,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)
```

The initial configuration produced only ten unique predictions on validation data.

### 9.2 Target Scaling Experiment

The target was multiplied by one million during training and predictions were converted back to the original variance units.

This increased prediction diversity.

However, scaling did not produce a leading model across all evaluation metrics.

### 9.3 Hyperparameter Experiments

| Configuration | MSE | MAE | QLIKE |
|---|---:|---:|---:|
| Scaled baseline | 2.163954e-08 | 3.8270e-05 | -9.135447 |
| Regularized | 2.106460e-08 | 3.9e-05 | -9.137437 |
| Complex | 1.529655e-08 | 3.5e-05 | -9.129423 |

The complex configuration achieved the best MSE and MAE among the tested XGBoost configurations.

The regularized configuration achieved the best QLIKE.

---

## 10. LightGBM Regression

LightGBM is a gradient-boosting framework that uses histogram-based tree learning.

### 10.1 Baseline Configuration

```python
LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    num_leaves=7,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)
```

### 10.2 Experiments

Four configurations were investigated:

1. Baseline
2. Regularized
3. Flexible
4. Moderate

The regularized model produced a constant prediction because the fitted booster contained only one leaf.

The flexible configuration produced negative predictions, requiring positive-floor handling for QLIKE.

### 10.3 Best Tested Configuration

The moderate configuration used:

```python
LGBMRegressor(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    num_leaves=7,
    min_child_samples=15,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0,
    reg_lambda=2,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)
```

Validation performance:

| Metric | Result |
|---|---:|
| MSE | 1.862300e-08 |
| MAE | 3.777042e-05 |
| QLIKE | -9.140262 |
| Negative predictions | 0 |

This was the best QLIKE result among the tested LightGBM configurations, but its MSE and MAE were weaker than the leading models.

---

## 11. Support Vector Regression (SVR)

Support Vector Regression was evaluated using an RBF kernel to capture nonlinear relationships.

### 11.1 Feature Scaling

StandardScaler was fitted exclusively on training features and then applied to validation data.

### 11.2 Target Scaling

The target was standardized because its numerical magnitude was very small.

The predictions were inverse-transformed into the original variance units before evaluation.

### 11.3 Initial Experiment

The initial SVR configuration used:

```python
SVR(
    kernel="rbf",
    C=1,
    epsilon=0.1,
    gamma="scale"
)
```

Without target scaling, the model produced nearly constant predictions because the epsilon parameter was large relative to the target's scale.

### 11.4 Hyperparameter Tuning

The following values were investigated:

**C values:**

- 0.1
- 1
- 10
- 100

**Epsilon values:**

- 0.01
- 0.05
- 0.10

The selected configuration was:

```python
SVR(
    kernel="rbf",
    C=0.1,
    epsilon=0.05,
    gamma="scale"
)
```

### 11.5 Validation Performance

| Metric | Result |
|---|---:|
| MSE | 1.405541e-08 |
| MAE | 2.995240e-05 |
| QLIKE | -9.143921 |
| Negative predictions | 0 |

SVR achieved the best validation MAE and QLIKE among the six primary model candidates.

---

## 12. Multi-Layer Perceptron (MLP)

MLP is a feedforward neural network capable of learning nonlinear mappings between input features and the forecasting target.

### 12.1 Baseline Architecture

```python
MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=500,
    batch_size=32,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
```

Feature and target scaling were performed using StandardScaler.

### 12.2 Baseline Results

| Metric | Result |
|---|---:|
| MSE | 1.392091e-08 |
| MAE | 3.125808e-05 |
| QLIKE | -8.639113 |
| Negative predictions | 3 |

### 12.3 Regularized Architecture

```python
MLPRegressor(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.01,
    max_iter=500,
    batch_size=32,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
```

Results:

| Metric | Result |
|---|---:|
| MSE | 1.509018e-08 |
| MAE | 4.191995e-05 |
| QLIKE | -6.779221 |
| Negative predictions | 6 |

The regularized architecture performed worse than the baseline.

### 12.4 Wider Architecture

```python
MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=500,
    batch_size=32,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
```

Results:

| Metric | Result |
|---|---:|
| MSE | 1.515630e-08 |
| MAE | 3.922406e-05 |
| QLIKE | 13.058735 |
| Negative predictions | 123 |

The wider architecture generated a large number of negative predictions.

### 12.5 MLP Selection

The baseline architecture was retained as the representative MLP candidate because it performed better than the other tested configurations.

However, its negative predictions indicate that the unconstrained regression output is not fully suitable for variance forecasting.

A positive-output architecture or transformed-target approach should be investigated in future experiments.

**Methodological limitation:** `early_stopping=True` uses an internal random validation subset of the training data. This is not strictly chronological and should be revisited in future time-series experiments.

---

## 13. Validation Performance Comparison

The best tested configuration from each model family was compared using the same 438 validation observations.

| Model | MSE | MAE | QLIKE | Negative Predictions |
|---|---:|---:|---:|---:|
| Random Forest | 1.390197e-08 | 0.000033 | -9.134025 | 0 |
| MLP | 1.392091e-08 | 0.000031 | -8.639113 | 3 |
| SVR | 1.405541e-08 | 0.000030 | -9.143921 | 0 |
| XGBoost | 1.529655e-08 | 0.000035 | -9.129423 | 0 |
| Gradient Boosting | 1.557848e-08 | 0.000036 | -9.138535 | 0 |
| LightGBM | 1.862300e-08 | 0.000038 | -9.140262 | 0 |

### Validation Findings

- Random Forest achieved the lowest MSE.
- SVR achieved the lowest MAE and QLIKE.
- MLP had a competitive MSE but produced negative forecasts.
- XGBoost and Gradient Boosting showed moderate performance.
- LightGBM had the highest MSE and MAE among the six primary candidates.

Random Forest, SVR, and MLP were selected for final out-of-sample evaluation.

---

## 14. Final Out-of-Sample Evaluation

After validation-based selection, the training and validation datasets were combined.

The final training dataset contained 2,481 observations.

The test dataset contained 438 observations.

The three selected models were retrained using the combined training data.

### 14.1 Final Model Configurations

| Model | Selected configuration |
|---|---|
| Random Forest | 300 trees, max_features=1.0, min_samples_leaf=5 |
| SVR | RBF kernel, C=0.1, epsilon=0.05, gamma=scale |
| MLP | Hidden layers (64, 32), ReLU, Adam |

### 14.2 Final Test Results

| Model | MSE | MAE | QLIKE | Negative Predictions |
|---|---:|---:|---:|---:|
| Random Forest | 1.692539e-09 | 0.000026 | -9.247839 | 0 |
| **SVR** | **1.030178e-09** | **0.000021** | **-9.270083** | **0** |
| MLP | 2.046782e-09 | 0.000029 | -0.180390 | 44 |

### 14.3 Test Performance Interpretation

SVR achieved the lowest MSE, MAE, and QLIKE among the three selected candidates.

Compared with Random Forest:

- MSE was approximately 39.1% lower.
- MAE was approximately 19.2% lower.
- QLIKE was also lower.

The validation leaderboard had placed Random Forest marginally ahead of SVR in MSE. However, SVR performed better on the untouched test period.

This demonstrates why a separate chronological test set is necessary.

MLP performed worse on the test set and generated 44 negative forecasts.

Its QLIKE result was strongly affected by the positive-floor adjustment.

---

## 15. Forecast Visualization and Extreme Events

Actual and predicted Garman-Klass variance values were plotted across the final test period.

The visualization showed differences in model response:

- Random Forest generated more variable predictions and occasional large forecast spikes.
- SVR generated smoother predictions with a narrower forecast range.
- MLP showed irregular fluctuations and negative predictions.

All three models struggled to reproduce some sharp changes in realized variance.

The results suggest that the models capture aspects of ordinary volatility behaviour more successfully than abrupt extreme movements.

### 15.1 Extreme-Event Behaviour

The validation period's five largest realized variance observations were examined separately.

The Random Forest model achieved the lowest average absolute error across these five observations.

However, all three models substantially underestimated the largest event.

This analysis is descriptive and should not be interpreted as a separate unbiased test of extreme-event forecasting.

---

## 16. Volatility-Regime Analysis

To investigate model performance under different volatility conditions, the final test observations were divided into three regimes using quantiles of the actual next-session Garman-Klass variance.

The thresholds were:

- Low: at or below the 33rd percentile.
- Medium: above the 33rd and at or below the 67th percentile.
- High: above the 67th percentile.

### 16.1 Number of Observations

| Regime | Observations |
|---|---:|
| Low | 145 |
| Medium | 148 |
| High | 145 |
| Total | 438 |

### 16.2 Regime-wise MSE

| Regime | Random Forest | SVR | MLP |
|---|---:|---:|---:|
| Low | 7.454074e-10 | **3.877224e-10** | 4.208920e-10 |
| Medium | 6.406496e-10 | **2.664915e-10** | 7.241429e-10 |
| High | 3.713324e-09 | **2.452121e-09** | 5.022675e-09 |

SVR achieved the lowest MSE in all three realized volatility regimes.

### 16.3 Regime-wise MAE

| Regime | Random Forest | SVR | MLP |
|---|---:|---:|---:|
| Low | 0.000022 | 0.000017 | **0.000016** |
| Medium | 0.000018 | **0.000011** | 0.000019 |
| High | 0.000037 | **0.000035** | 0.000052 |

MLP achieved the lowest MAE in the low-volatility regime.

SVR achieved the lowest MAE in medium- and high-volatility regimes.

### 16.4 Regime-wise Findings

- SVR maintained the lowest MSE across all three regimes.
- MLP performed competitively in the low-volatility regime under MAE.
- SVR performed particularly well in the medium-volatility regime.
- All three models experienced higher errors in the high-volatility regime.

These regimes were defined retrospectively using realized test targets. They are useful for diagnostic analysis but cannot be treated as a real-time regime classification system.

---

## 17. Forecast Bias Analysis

Forecast bias was calculated as:

\[
Bias =
\frac{1}{n}
\sum_{t=1}^{n}
(y_t-\hat{y}_t)
\]

Relative bias was calculated as:

\[
Relative\ Bias =
\frac{Bias}{Mean(Actual)}
\times 100
\]

Positive bias indicates underestimation, while negative bias indicates overestimation.

### 17.1 Relative Bias Across Regimes

| Regime | Random Forest | SVR | MLP |
|---|---:|---:|---:|
| Low | -197.79% | -152.37% | -59.13% |
| Medium | -54.25% | -27.49% | +0.79% |
| High | +12.16% | +33.50% | +30.43% |

### 17.2 Interpretation

All three models overestimated average variance in the low-volatility regime.

In the medium-volatility regime, MLP had almost zero average bias, while Random Forest and SVR continued to overestimate.

In the high-volatility regime, all three models underestimated average variance.

Random Forest had the smallest relative bias in the high-volatility regime.

This pattern is consistent with forecasts being pulled toward typical variance levels.

However, lower average bias does not necessarily imply lower MSE or MAE.

SVR continued to achieve the lowest MSE across all three regimes despite its relatively high underestimation in the high-volatility regime.

---

## 18. Statistical Comparison Using the Diebold-Mariano Test

The Diebold-Mariano test was used to investigate whether differences in predictive accuracy between the selected models were statistically significant.

The test compared paired QLIKE loss observations.

### 18.1 Test Configuration

- Forecast horizon: One trading session.
- Loss function: QLIKE.
- HAC variance estimator: Newey-West.
- Primary HAC lag choice: 5.
- Small-sample correction: Harvey-Leybourne-Newbold.
- Significance level: 5%.
- Two-sided hypothesis tests.

The hypotheses were:

\[
H_0: E[d_t]=0
\]

\[
H_1: E[d_t]\neq 0
\]

Where \(d_t\) represents the difference between the two models' forecast losses.

### 18.2 Pairwise DM Results

| Model A | Model B | Mean Loss Difference | DM Statistic | P-value |
|---|---|---:|---:|---:|
| Random Forest | SVR | 0.022244 | 2.338044 | 0.019835 |
| Random Forest | MLP | -9.067449 | -5.019967 | 7.538314e-07 |
| SVR | MLP | -9.089693 | -5.033154 | 7.064146e-07 |

The positive mean loss difference for Random Forest versus SVR indicates that Random Forest had higher average QLIKE loss.

The result supports better QLIKE performance by SVR.

### 18.3 Holm Multiple-Comparison Correction

The Holm procedure was applied to control the family-wise error rate across the three pairwise comparisons.

All three comparisons remained significant at the 5% level.

| Comparison | Holm-adjusted p-value | Significant |
|---|---:|---|
| Random Forest vs SVR | 0.019835 | Yes |
| Random Forest vs MLP | Approximately 0.000002 | Yes |
| SVR vs MLP | Approximately 0.000002 | Yes |

The MLP comparisons must be interpreted cautiously because its negative forecasts were replaced with a positive floor before QLIKE calculation.

### 18.4 HAC Lag Sensitivity Analysis

To investigate sensitivity to the HAC lag specification, the Random Forest versus SVR comparison was repeated.

| HAC Lags | DM Statistic | P-value | Significant |
|---:|---:|---:|---|
| 0 | 2.502948 | 0.012680 | Yes |
| 5 | 2.338044 | 0.019835 | Yes |
| 10 | 2.221651 | 0.026818 | Yes |

The result remained statistically significant for all three tested HAC lag choices.

This provides evidence that the Random Forest versus SVR result is not dependent on the particular choice of five HAC lags.

---

## 19. Final Model Selection

Based on the experimental results, SVR is selected as the leading machine learning volatility forecasting model in the current QUANTARA experiment.

### Reasons for Selection

1. Lowest test MSE among the selected models.
2. Lowest test MAE.
3. Lowest test QLIKE.
4. No negative test predictions.
5. Lowest MSE across low-, medium-, and high-volatility regimes.
6. Statistically significantly lower QLIKE loss than Random Forest under the primary DM test.
7. The Random Forest versus SVR result remained significant across the tested HAC lag specifications.

### Secondary Candidate

Random Forest remains a competitive alternative.

It produced valid non-negative forecasts and demonstrated relatively low bias in the high-volatility regime.

### MLP

The baseline MLP was retained for comparative research but was not selected as the leading model.

Its unconstrained output produced negative variance forecasts, which required post-processing for QLIKE evaluation.

A positive-output neural architecture should be explored in future research.

---

## 20. Limitations and Future Research

The following limitations were identified.

### 20.1 Extreme Volatility Forecasting

All three selected models struggled to reproduce sudden extreme volatility movements.

Future work could investigate:

- Tail-sensitive loss functions.
- Quantile regression.
- Regime-aware forecasting.
- Hybrid econometric and machine learning architectures.

### 20.2 Non-Negative Forecast Constraints

The MLP generated negative variance predictions.

Future experiments should investigate positive-output transformations or architectures that guarantee non-negative outputs.

### 20.3 Temporal Validation

The MLP's internal early-stopping procedure used a random validation subset.

A strictly chronological internal validation strategy should be investigated.

### 20.4 Single Test Period

The final evaluation used one chronological test period.

Further research should use rolling-origin or walk-forward evaluation across multiple test windows to investigate stability over time.

### 20.5 OHLC Variance Proxy

Garman-Klass variance is an estimator of daily variance, not directly observed true volatility.

The forecasting results are therefore conditional on the selected variance proxy.

Other estimators, including Parkinson, Rogers-Satchell, and Yang-Zhang, may be investigated as alternative targets.

### 20.6 Model Calibration

The regime-wise bias analysis identified systematic overestimation in low-volatility conditions and underestimation in high-volatility conditions.

Further research could investigate calibration methods that improve forecast levels without compromising predictive accuracy.

### 20.7 Statistical Testing

The DM test results involving MLP are affected by positive-floor adjustment of negative forecasts.

Further statistical comparisons should use models with valid positive variance outputs and consistent forecast construction.

---

## 21. Research Summary

The ML-based volatility forecasting stage evaluated six machine learning model families using daily NIFTY 50 market data.

A chronological validation and testing strategy was employed to preserve temporal ordering and reduce information leakage.

Among the selected final candidates, SVR achieved the strongest overall out-of-sample performance, with the lowest MSE, MAE, and QLIKE on the final test period.

Regime-wise analysis showed that SVR achieved the lowest MSE in low-, medium-, and high-volatility conditions. However, all models exhibited greater forecasting errors in the high-volatility regime.

The Diebold-Mariano test indicated a statistically significant QLIKE performance difference between SVR and Random Forest, and this result remained significant under the tested HAC lag specifications.

The findings support SVR as the leading machine learning candidate within the current experimental setup. Further work is required to investigate extreme-event forecasting, model calibration, positive-output neural architectures, and stability across multiple chronological test periods.

---

**Research Stage Status:** ML-Based Volatility Forecasting Completed

**Current Leading ML Model:** Support Vector Regression (SVR)

**Target:** Next-Trading-Day Garman-Klass Variance

**Final Test Observations:** 438

**Project:** QUANTARA | Where Mathematics Meets Market Intelligence