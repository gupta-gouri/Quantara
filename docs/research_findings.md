
# QUANTARA
## Research Log 001: Exploratory Data Analysis

**Research Area:** Quantitative Finance and Time-Series Analysis  
**Instrument:** NIFTY 50  
**Dataset:** Daily OHLCV  
**Observations:** 2,940  
**Period:** January 2015 – December 2026

---

## 1. Research Objective

To investigate the statistical properties of NIFTY 50 historical market data and identify patterns relevant to future volatility forecasting and market regime detection.

## 2. Dataset Quality

- Total observations: 2,940
- Unique dates: 2,940
- Duplicate dates: 0
- Invalid dates: 0
- Invalid OHLC records: 0
- Zero-volume records: 28

Zero-volume observations will be investigated before using volume as a predictive feature.

## 3. Return Statistics

| Metric | Value |
|---|---:|
| Mean | 0.000384 |
| Median | 0.000552 |
| Variance | 0.000105 |
| Standard deviation | 0.010241 |
| Skewness | -1.271325 |
| Excess kurtosis | 19.380267 |

## 4. Statistical Observations

### 4.1 Negative Skewness

The negative skewness indicates asymmetry towards the negative tail of the return distribution.

### 4.2 Excess Kurtosis

The high positive excess kurtosis suggests heavy-tailed behavior relative to a normal distribution.

### 4.3 Volatility Persistence

The autocorrelation of absolute and squared returns will be investigated to understand volatility clustering.

### 4.4 Extreme Observations

Large market movements were observed during certain turbulent periods, particularly March 2020.

These observations will be retained unless a data-quality issue is identified.

## 5. Research Implications

1. Investigate conditional heteroskedasticity.
2. Evaluate GARCH-family models.
3. Compare Gaussian and alternative error distributions.
4. Investigate market regime-dependent volatility.
5. Establish statistical forecasting baselines.

## 6. Next Research Stage

Feature Engineering and Statistical Diagnostics.

Planned investigations:

- Lagged returns
- Rolling statistics
- Momentum indicators
- Stationarity testing
- Autocorrelation analysis
- ARCH effect testing

---

### GARCH(1,1) with Student's t-distribution

The GARCH(1,1) model was re-estimated using a
standardized Student's t-distribution to account
for the heavy-tailed characteristics observed in
NIFTY 50 daily returns.

The estimated degrees of freedom parameter (nu)
was 6.7578, indicating substantial tail heaviness
relative to the Normal distribution.

The estimated volatility parameters were:
- Omega: 0.0266
- Alpha: 0.0825
- Beta: 0.8865

The sum of alpha and beta is approximately
0.9690, indicating highly persistent volatility.

The Student's t-model achieved a log likelihood
of -3695.64, AIC of 7401.28 and BIC of 7431.21.

Compared with the Normal GARCH(1,1) model, the
Student's t-model achieved a higher log likelihood
and lower AIC and BIC.

This indicates that the Student's t-distribution
provides a better in-sample representation of the
heavy-tailed return innovations.

The standard Student's t-distribution is symmetric,
so the negative skewness observed during EDA
remains an aspect requiring further investigation.


### Residual Diagnostics: Student's t-GARCH(1,1)

The fitted Student's t-GARCH(1,1) model was
evaluated using Ljung-Box tests on standardized
and squared standardized residuals, along with
the ARCH-LM test.

The Ljung-Box test on standardized residuals
produced p-values of 0.1571 and 0.3804 at
lags 10 and 20, respectively.

The Ljung-Box test on squared standardized
residuals produced p-values of 0.1474 and
0.4380 at lags 10 and 20, respectively.

The ARCH-LM test produced an LM statistic of
15.3295 and a p-value of 0.1205.

All p-values exceed the 5% significance level.
Therefore, the null hypotheses of no significant
serial correlation and no remaining ARCH effects
cannot be rejected at the selected test orders.

These results suggest that the Student's t-GARCH
(1,1) model adequately captures the major
conditional variance dynamics and linear
dependence patterns in the return series.