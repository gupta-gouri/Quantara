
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