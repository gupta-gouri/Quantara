# QUANTARA

## Quantitative Volatility Modelling & Forecasting Engine

**Tagline:** Where Mathematics Meets Market Intelligence.

> **Documentation note:** This document consolidates the project details
> and experimental results currently available. It distinguishes
> recorded findings from items that still need confirmation. It does not
> claim that the entire leakage audit was completed.

## 1. Project Overview

QUANTARA is a quantitative research and predictive-modelling project
focused on modelling and forecasting volatility in the Indian equity
market, using the NIFTY 50 index as its primary market series.

The project studies the statistical properties of market returns,
evaluates econometric volatility models, explores machine-learning
approaches, and develops a hybrid GARCH--SVR forecasting model.

The central objective of the documented hybrid experiment is to forecast
next-session variance, represented by the next trading session's
Garman--Klass (GK) variance estimator.

### Objectives

-   Collect and prepare historical NIFTY 50 market data.
-   Examine return behaviour, volatility clustering, and distributional
    properties.
-   Test returns for stationarity and serial dependence.
-   Identify conditional heteroskedasticity and fit volatility models.
-   Compare econometric and machine-learning forecasting approaches.
-   Develop and evaluate a hybrid GARCH--SVR model.
-   Assess forecasts using MSE, MAE, and QLIKE.
-   Preserve a chronological train-validation-test design.

### Scope

The documented experiments use daily NIFTY 50 OHLCV data. QUANTARA is a
research and modelling engine, not a trading execution system. The
current results do not establish profitability or investment
performance.

## 2. Dataset

  Field                                    Description
  ---------------------------------------- --------------------------------------
  Instrument                               NIFTY 50 index
  Yahoo Finance ticker                     `^NSEI`
  Start date requested                     2015-01-01
  Frequency                                Daily
  Fields                                   Date, Open, High, Low, Close, Volume
  Raw observations                         2,940
  Valid log-return observations reported   2,939

The recorded dataset begins on 2015-01-02. The latest data used in the
hybrid experiment ends on 2026-12-11.

### Data preparation and quality

The workflow includes date parsing, numerical type conversion,
chronological ordering, and derivation of return and volatility
features.

An earlier data-quality review recorded 228 zero-volume observations.
For an index series, these should be interpreted in the context of the
source's index-data conventions rather than automatically treated as
missing or erroneous.

For full reproducibility, retain the exact data-download timestamp,
data-vendor response, package versions, and any duplicate or missing-row
handling alongside the final release.

## 3. Exploratory Data Analysis

The exploratory analysis examined:

-   Daily returns and their distribution.
-   Rolling volatility.
-   Volatility clustering.
-   Correlation between market variables and engineered features.
-   Monthly return behaviour.
-   Zero-volume observations and their distribution over time.

The analysis indicated changing volatility over time and periods in
which large return movements cluster together. This motivated
conditional-volatility modelling.

### Log returns

For closing price (P_t), the continuously compounded return is:

\[ r_t =
`\ln`{=tex}`\left`{=tex}(`\frac{P_t}{P_{t-1}}`{=tex}`\right`{=tex}) \]

Returns, rather than raw index levels, are used for stationarity and
volatility diagnostics.

## 4. Time-Series Diagnostics

The following results were recorded in the research workflow.

### 4.1 Augmented Dickey--Fuller test

The ADF test has a unit-root null hypothesis.

  ----------------------------------------------------------------------------
  Series        ADF statistic         p-value    Observations Recorded
                                                              interpretation
  ----------- --------------- --------------- --------------- ----------------
  Closing           0.0009568        0.958611           2,939 Fail to reject
  prices                                                      unit-root null

  Log returns      -14.918157      1.4248e-27           2,927 Reject unit-root
                                                              null
  ----------------------------------------------------------------------------

The closing-price series showed no evidence of stationarity under this
test, while the log-return series provided strong evidence against the
unit-root null.

### 4.2 KPSS test

The KPSS test uses stationarity as its null hypothesis.

  ----------------------------------------------------------------------------
  Series       KPSS statistic         p-value            Lags Recorded
                                                              interpretation
  ----------- --------------- --------------- --------------- ----------------
  Closing            8.872142            0.01              31 Reject
  prices                                                      stationarity
                                                              null

  Log returns       0.0482217             0.1              12 Fail to reject
                                                              stationarity
                                                              null
  ----------------------------------------------------------------------------

The KPSS results are consistent with non-stationary price levels and
stationary log returns.

### 4.3 ARCH-LM test

The ARCH-LM test was applied to identify conditional heteroskedasticity.

  Statistic              Value
  -------------- -------------
  LM statistic        749.2373
  LM p-value       1.6749e-154
  F statistic         100.2987
  F p-value        5.1230e-179

The very small p-values provide strong evidence of ARCH effects,
supporting the use of conditional-volatility models.

### 4.4 Ljung--Box diagnostics

Ljung--Box tests were performed on log returns and squared log returns
at lags 5, 10, and 20. The recorded tests showed significant serial
dependence, particularly in squared returns. This is consistent with
volatility clustering.

Exact lag-by-lag statistics are not reproduced because the complete
numerical output is not available in the consolidated project record.

## 5. Econometric Volatility Modelling

The project explored several conditional-volatility model families.

### 5.1 ARCH

ARCH models represent conditional variance as a function of past squared
innovations. ARCH(1) and ARCH(5) were among the tested specifications.

### 5.2 GARCH

A GARCH model includes lagged conditional variance as well as lagged
squared innovations. The general GARCH(1,1) variance equation is:

\[ `\sigma`{=tex}\_t\^2 = `\omega `{=tex}+
`\alpha`{=tex}*1`\epsilon`{=tex}*{t-1}\^2 +
`\beta`{=tex}*1`\sigma`{=tex}*{t-1}\^2 \]

Here, (`\omega`{=tex}) is the variance intercept, (`\alpha`{=tex}\_1)
captures the response to recent shocks, and (`\beta`{=tex}\_1) captures
volatility persistence.

### 5.3 Alternative specifications

The broader model exploration included:

-   GJR-GARCH
-   EGARCH
-   APARCH
-   AR-APARCH
-   Student-t and skewed Student-t innovation distributions

The earlier standalone model exploration identified an AR(1)-APARCH
specification with skewed Student-t innovations as a strong candidate by
AIC.

A recorded APARCH variant had AIC 7300.17, and AR-APARCH variants had
AIC values around 7287.92 and 7289.92. These belong to the earlier
standalone model experiment and are not the final hybrid test metrics.

Residual diagnostics included Ljung--Box tests on standardized residuals
and squared standardized residuals, ARCH-LM tests, and Jarque--Bera
checks.

## 6. Hybrid GARCH--SVR Forecasting Experiment

### 6.1 Forecasting target

The hybrid experiment forecasts next-session Garman--Klass variance.

The Garman--Klass estimator is calculated from current-session OHLC
values:

\[ GK_t =
`\frac{1}{2}`{=tex}`\left[\ln\left(\frac{H_t}{L_t}\right)\right]`{=tex}\^2 -
(2`\ln 2`{=tex} - 1)
`\left[\ln\left(\frac{C_t}{O_t}\right)\right]`{=tex}\^2 \]

The next-session target is:

\[ y_t = GK\_{t+1} \]

In the implementation, current-session GK variance is shifted by one row
to create the next-session target. The target date is the next available
trading date, not necessarily the next calendar date.

**Forecast timing assumption:** OHLC-derived features for session (t)
are available after that session closes. The forecast made using those
features is for the next trading session.

### 6.2 Feature set

The hybrid model uses nine predictors:

1.  `log_return`
2.  `return_lag_1`
3.  `return_lag_5`
4.  `rolling_mean_5`
5.  `rolling_std_5`
6.  `rolling_std_20`
7.  `garman_klass_var`
8.  `parkinson_var`
9.  `rogers_satchell_var`

The rolling statistics use trailing windows, not centered windows. The
rolling mean and standard deviation over five observations and standard
deviation over twenty observations use complete windows.

Lag features are constructed using shifts of one and five observations.

### 6.3 Additional OHLC estimators

The Parkinson variance estimator is:

\[ P_t = `\frac{\left[\ln(H_t/L_t)\right]^2}{4\ln 2}`{=tex} \]

The Rogers--Satchell estimator is:

\[ RS_t = `\ln`{=tex}(H_t/O_t)`\ln`{=tex}(H_t/C_t) +
`\ln`{=tex}(L_t/O_t)`\ln`{=tex}(L_t/C_t) \]

These estimators, like Garman--Klass, use the current session's OHLC
data.

### 6.4 Chronological data split

The hybrid dataset contains 2,919 observations after feature and target
preparation.

  Split           Rows Predictor-date range
  ------------ ------- --------------------------
  Training       2,043 2015-02-02 to 2023-05-23
  Validation       438 2023-05-24 to 2025-02-27
  Test             438 2025-02-28 to 2026-12-10

The corresponding test target dates run from 2025-03-03 to 2026-12-11.

The final SVR is fitted on the combined training and validation data,
comprising 2,481 rows. The test set remains separate for final
evaluation.

The final GARCH fit uses 2,500 return observations and has a training
cutoff of 2025-02-27.

## 7. SVR Model

### 7.1 Configuration

The Support Vector Regression model uses an RBF kernel.

  Parameter   Value
  ----------- ---------
  Kernel      RBF
  C           0.1
  Epsilon     0.05
  Gamma       `scale`

### 7.2 Scaling procedure

For validation:

-   `X_scaler` is fitted on `X_train`.
-   `X_val` is transformed using the training-fitted scaler.
-   `y_scaler` is fitted on `y_train`.
-   The SVR is fitted using scaled training predictors and target.
-   Predictions are inverse-transformed to the original target scale.

For final test prediction:

-   Training and validation data are combined.
-   Final feature and target scalers are fitted on the combined
    training-validation data.
-   `X_test` is transformed using the final feature scaler.
-   The final SVR is fitted on the combined training-validation data.
-   Test predictions are inverse-transformed.

The prediction floor used in the code is (10\^{-12}), ensuring strictly
positive predicted variance values.

## 8. GARCH Component of the Hybrid Model

### 8.1 Configuration

The hybrid experiment uses a constant-mean GARCH(1,1) model with
Student-t innovations.

  Setting                       Value
  ----------------------------- -------------
  Mean                          Constant
  Volatility                    GARCH
  p                             1
  q                             1
  Innovation distribution       Student's t
  Final training cutoff         2025-02-27
  Final training observations   2,500

The fitted final parameters are held fixed when producing test-period
forecasts.

### 8.2 One-step-ahead forecasts

The fixed-parameter GARCH model produces one-step-ahead forecasts over
the test predictor dates. The forecast index was checked against the
predictor-date index.

  Check                  Result
  ---------------------- ------------
  First predictor date   2025-02-28
  Last predictor date    2026-12-10
  Expected forecasts     438
  Actual forecasts       438
  Index alignment        Passed

The forecast variance is converted from percentage-squared units to
decimal variance by dividing by 10,000.

The model parameters remain fixed over the test period, while one-step
forecasts can incorporate newly observed returns as each session becomes
available. This is an expanding-information forecasting setup, assuming
forecasts are generated after the predictor session closes.

## 9. GARCH Calibration

The raw GARCH forecast is calibrated to the scale of the GK variance
target using validation data.

The calibration factor is:

\[ c = `\frac{\operatorname{mean}(y_{\mathrm{val}})}`{=tex}
{`\operatorname{mean}`{=tex}(`\hat{y}`{=tex}\_{GARCH,`\mathrm{val}`{=tex}})}
\]

The recorded calibration factor is:

\[ c = 0.6097162304693606 \]

The calibrated GARCH forecast is:

\[ `\hat{y}`{=tex}*{GARCH,`\mathrm{calibrated}`{=tex}} = c
`\cdot `{=tex}`\hat{y}`{=tex}*{GARCH} \]

The factor is estimated using validation actuals and raw validation
GARCH forecasts, then frozen for test prediction.

This is mean-matching calibration. It adjusts average forecast
magnitude; it does not guarantee that every individual forecast
improves.

## 10. Hybrid Weight Optimization

The hybrid forecast is a weighted combination of calibrated GARCH and
SVR predictions:

\[ `\hat{y}`{=tex}*{hybrid} =
w_G`\hat{y}`{=tex}*{GARCH,`\mathrm{calibrated}`{=tex}} +
w_S`\hat{y}`{=tex}\_{SVR} \]

with:

\[ w_G + w_S = 1 \]

A grid search evaluates GARCH weights from 0.00 to 1.00 in increments of
0.01. The SVR weight is the complement of the GARCH weight.

Each candidate is evaluated using validation QLIKE. The minimum-QLIKE
combination is selected.

### Selected weights

  Component            Selected weight
  ------------------ -----------------
  Calibrated GARCH                0.83
  SVR                             0.17
  Total                           1.00

The selected weights are frozen before final test evaluation. The
selected value is the best point on the tested 0.01 grid, not
necessarily the continuous mathematical optimum.

## 11. Evaluation Metrics

The hybrid experiment compares models using Mean Squared Error, Mean
Absolute Error, and QLIKE.

### 11.1 Mean Squared Error

\[ MSE =
`\frac{1}{n}`{=tex}`\sum`{=tex}\_{t=1}\^{n}(y_t-`\hat{y}`{=tex}\_t)\^2
\]

MSE penalizes larger forecast errors more heavily because errors are
squared.

### 11.2 Mean Absolute Error

\[ MAE =
`\frac{1}{n}`{=tex}`\sum`{=tex}\_{t=1}\^{n}\|y_t-`\hat{y}`{=tex}\_t\| \]

MAE measures average absolute forecast error in the target's units.

### 11.3 QLIKE

For positive actual variance (y_t) and positive forecast variance
(`\hat{y}`{=tex}\_t), the QLIKE form used for variance forecast
evaluation is:

\[ QLIKE_t = `\ln`{=tex}(`\hat{y}`{=tex}\_t) +
`\frac{y_t}{\hat{y}_t}`{=tex} \]

The reported aggregate is the mean across observations. Lower values
indicate better performance under this loss definition. Retain the
project's exact metric implementation as the authoritative definition
when reproducing results.

## 12. Final Test Results

The final test set contains 438 observations.

  Model                          MSE        MAE       QLIKE
  ------------------- -------------- ---------- -----------
  Calibrated GARCH      1.274199e-09   0.000025   -9.248169
  SVR                   1.030178e-09   0.000021   -9.270083
  Hybrid GARCH--SVR     1.189050e-09   0.000024   -9.255822

### Interpretation

-   SVR achieved the lowest observed MSE, MAE, and QLIKE on the test
    set.
-   The hybrid model improved on calibrated GARCH across all three
    reported metrics.
-   The hybrid model did not outperform SVR on the reported point
    estimates.
-   The results do not support claiming that the hybrid model is the
    best-performing model overall.

The hybrid approach combines an econometric volatility model with a
nonlinear machine-learning model, but the combination did not produce
the lowest test loss in this experiment.

## 13. Statistical Comparison of QLIKE Losses

Pairwise Diebold--Mariano comparisons were conducted using HAC variance
estimation with `maxlags=5`. Holm correction was applied to account for
multiple comparisons.

  -------------------------------------------------------------------------
  Comparison        Mean loss   DM statistic    Raw p-value   Holm-adjusted
                   difference                                       p-value
  ------------ -------------- -------------- -------------- ---------------
  GARCH vs SVR      +0.021915       1.889777     0.05878775        0.117576

  GARCH vs          +0.007654       4.959476   7.068351e-07        0.000002
  Hybrid                                                    

  SVR vs            -0.014261      -1.400086      0.1614877        0.161488
  Hybrid                                                    
  -------------------------------------------------------------------------

The sign convention for the reported mean loss difference should be
retained from the original comparison code when reproducing the test.

### Interpretation

-   The GARCH versus SVR difference is not statistically significant
    after Holm correction.
-   The GARCH versus Hybrid difference is statistically significant
    after Holm correction, with the hybrid showing lower QLIKE loss.
-   The SVR versus Hybrid difference is not statistically significant
    after Holm correction.

Although SVR has the lowest observed QLIKE point estimate, the available
pairwise test does not establish a statistically significant difference
between SVR and the hybrid model.

## 14. Error and Regime Analysis

The recorded error analysis found that all three approaches underpredict
some large volatility spikes.

This is an important limitation because extreme volatility periods can
be especially difficult to forecast. Average loss metrics alone may not
fully describe performance during such regimes.

Retain error-over-time plots, high-volatility-period analysis, and
residual diagnostics alongside aggregate metrics.

Underprediction of volatility spikes should not be described as proof
that the models fail in every high-volatility regime. It is an observed
limitation in the analysed test period.

## 15. Findings

1.  NIFTY 50 price levels and log returns exhibit different stationarity
    properties.
2.  The return series exhibits strong evidence of ARCH effects.
3.  Volatility clustering motivates conditional-volatility modelling.
4.  Multiple GARCH-family specifications were explored, including
    asymmetric models.
5.  The hybrid experiment forecasts next-session Garman--Klass variance.
6.  The hybrid configuration uses a constant-mean Student-t GARCH(1,1)
    model and RBF SVR.
7.  GARCH calibration and hybrid weights were selected using validation
    data.
8.  SVR recorded the best test point estimates across MSE, MAE, and
    QLIKE.
9.  The hybrid model improved over calibrated GARCH.
10. The hybrid versus SVR QLIKE difference was not statistically
    significant after Holm correction.
11. Large volatility spikes remain challenging for all three evaluated
    models.

## 16. Limitations

-   The documented hybrid experiment uses one index series, NIFTY 50.
-   Results are based on daily observations and do not establish
    intraday forecasting performance.
-   The hybrid weight search is a discrete grid with increments of 0.01.
-   Mean-matching calibration aligns average forecast scale but does not
    optimize all forecast errors.
-   Large volatility spikes were underpredicted by the evaluated models.
-   The hybrid did not achieve the lowest test loss among the three
    candidates.
-   Statistical conclusions are based on the analysed test interval and
    chosen loss-differential procedure.
-   The full final prediction-generation cell was not inspected during
    the recorded audit. The audit therefore remains partial, even though
    the individual checks performed on feature timing, scaling, training
    boundaries, GARCH indexing, calibration, and validation weight
    selection passed.
-   Exact package versions, random seeds where relevant, data snapshot
    details, and complete diagnostic outputs should be captured to
    support independent reproduction.

## 17. Reproducibility and Project Structure

A suggested project structure is:

``` text
QUANTARA/
│
├── data/
│   ├── raw/
│   │   └── nifty50_raw.csv
│   └── processed/
│       └── hybrid_test_predictions.csv
│
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── volatility_forecasting.ipynb
│   ├── advanced_volatility_models.ipynb
│   ├── ml_volatility_modeling.ipynb
│   └── hybrid_volatility_modeling.ipynb
│
├── docs/
│   └── quantara_documentation.md
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── visualization/
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── requirements.txt
└── README.md
```

This is a recommended organization, not a claim that every listed
directory or module already exists.

### Recorded prediction output

The hybrid test predictions were saved to:

`data/processed/hybrid_test_predictions.csv`

The recorded columns are:

-   `target_date`
-   `predictor_date`
-   `actual_gk_variance`
-   `garch_prediction`
-   `svr_prediction`
-   `hybrid_prediction`
-   `garch_error`
-   `svr_error`
-   `hybrid_error`

The recorded output-integrity checks found no missing values, positive
finite actual and predicted variances, and correctly calculated errors.

### Reproduction checklist

Before publishing or handing off the project, capture:

-   Python and library versions.
-   Exact raw-data snapshot and download date.
-   Full preprocessing and split code.
-   Model fitting parameters and fitted coefficients.
-   Scaler fitting boundaries.
-   Calibration factor and selected hybrid weights.
-   Metric implementation, including QLIKE convention.
-   Statistical test implementation and sign convention.
-   Saved prediction file and its date alignment.
-   All plots and diagnostic outputs referenced in the report.

## 18. Conclusion

QUANTARA provides a research workflow for analysing and forecasting
NIFTY 50 volatility using econometric and machine-learning methods.

The project combines time-series diagnostics, GARCH-family modelling,
SVR, validation-based calibration, and validation-based hybrid weight
selection. In the final recorded hybrid experiment, SVR achieved the
lowest test MSE, MAE, and QLIKE point estimates. The hybrid model
improved upon calibrated GARCH, while its QLIKE difference from SVR was
not statistically significant after Holm correction.

The findings highlight both the value and limitations of combining
econometric and machine-learning approaches. Forecasting extreme
volatility remains challenging, and the hybrid model should not be
presented as superior to SVR based on the current results.

## 19. Project Metadata

  -----------------------------------------------------------------------
  Item                                Value
  ----------------------------------- -----------------------------------
  Project                             QUANTARA

  Tagline                             Where Mathematics Meets Market
                                      Intelligence

  Domain                              Quantitative finance, time-series
                                      analysis, volatility forecasting

  Primary instrument                  NIFTY 50 (`^NSEI`)

  Core tools recorded                 Python, Pandas, NumPy,
                                      scikit-learn, Statsmodels, ARCH

  ML model in hybrid experiment       Support Vector Regression

  Econometric model in hybrid         Constant-mean Student-t GARCH(1,1)
  experiment                          

  Hybrid approach                     Validation-calibrated weighted
                                      GARCH--SVR

  Forecast target                     Next-session Garman--Klass variance

  Evaluation                          MSE, MAE, QLIKE, Diebold--Mariano
                                      comparisons with HAC and Holm
                                      correction
  -----------------------------------------------------------------------
