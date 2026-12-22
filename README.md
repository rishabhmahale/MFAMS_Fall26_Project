# Derivatives, Sensitivities, and Market Relationships


## Introduction and data

Microsoft’s monthly returns moved about 1.25% for each 1% move in the S&P 500, but, as we will found out, the market explains only a third of their variation. This project follows the Capital Asset Pricing Model (CAPM) application and its connection to linear regression, with data from Frees, *Regression Modeling with Actuarial and Financial Applications*, Section 2.7.

We will explore the following questions in our project:

1. How sensitive is a stock’s return to the market’s return?
2. How reliable is that estimate?
3. How does the sensitivity change for a financial derivative, here a call option on the stock?
4. Can a derivative reshape that sensitivity, so a holding reacts more to rising markets than to falling ones?

## Background: derivatives and their sensitivities

A financial derivative is a contract whose value depends on an underlying asset, here a share of stock. For ease in this project, we will assume no dividends. A **call option** is the right (but not obligation) to buy the share at a set strike price by a set date. A **put option** gives the right (but no obligation) to sell it. If the stock price goes higher/lower, we benefit if longing a call/put option (respectively). Otherwise, we just lose our premium at time 0.

The Black–Scholes formula values a European call on a stock that pays no dividends:

```math
C = S\,N(d_1) - K e^{-rT} N(d_2),\quad d_1=\frac{\ln(S/K)+(r+\sigma^2/2)T}{\sigma\sqrt{T}},\quad d_2=d_1-\sigma\sqrt{T}
```

Here S is the stock price, K the strike, r the risk-free rate, σ the volatility, T the time to expiry in years and N the standard normal distribution function.

The following Option Greeks are helpful to know:

| Sensitivity | What it measures | Link to regression |
| --- | --- | --- |
| Beta | Stock return per unit of market return | The slope β₁ |
| Delta | Option value change per $1 change in stock price | Drives the option-on-stock slope |
| Gamma | Change in delta per $1 change in stock price | Explains curvature around the fitted line |
| Elasticity | Option return per unit of stock return | Comparable to a slope of line on returns |

## Data and sources

The data are monthly observations from January 2000 to March 2010, which gives 123 prices and 122 returns for each series. They are obtained from the npm package of [vega-datasets](https://github.com/vega/vega-datasets), version 2.8.0.

| File | Series used | Contents |
| --- | --- | --- |
| stocks.csv | MSFT, IBM, AAPL, AMZN | Monthly stock prices |
| sp500.csv | S&P 500 | Monthly index values |

Monthly return is computed as (this month’s price − last month’s price) / last month’s price, and it's summary statistics per stock/index are shown in the table below:

| Stock/Index | Mean | Median | Std. dev. | Minimum | Maximum |
| --- | --- | --- | --- | --- | --- |
| MSFT | 0.0022 | 0.0044 | 0.0993 | −0.3436 | 0.4074 |
| IBM | 0.0053 | 0.0072 | 0.0853 | −0.2264 | 0.3537 |
| AAPL | 0.0294 | 0.0537 | 0.1461 | −0.5773 | 0.4530 |
| AMZN | 0.0201 | 0.0150 | 0.1716 | −0.4113 | 0.6218 |
| S&P 500 | −0.0006 | 0.0070 | 0.0462 | −0.1694 | 0.0967 |

Every stock was more volatile than the index (as one would typically expect; as the Standard and Poor's 500 is a conglomerate of shares in various stocks). In particular, Microsoft’s standard deviation was more than twice the market’s.

<img width="1600" height="640" alt="3d93871e-a575-4d8d-a7e4-d3ae86710f50" src="https://github.com/user-attachments/assets/4ce5d303-9a75-4f11-8427-a3192a64fa41" />

*Figure: MSFT and S&P 500 price indexes (left) and QQ plot of MSFT regression residuals (right). The bend away from the line in the tails shows non-normality. Source: vega-datasets 2.8.0; author’s calculations.*

## Method: the market model

The market model is a basic linear regression of the security return r on the market return rₘ:

```math
r_i = \beta_0 + \beta_1 r_{m,i} + \varepsilon_i
```

The slope β₁ is the stock’s sensitivity to the market: the change in **expected** stock return per unit change in market return. A slope above 1 is called aggressive and a slope below 1 defensive. It is estimated by least squares, which chooses the line with the smallest sum of squared deviations. The model assumes independent errors with mean zero and constant variance. In addition, normal errors are also assumed for the t-tests and intervals.

## Regression results and sensitivities

The fitted line for Microsoft is **MSFT = 0.0029 + 1.247 × S&P500**, and the slope is clearly different from zero (though the p-value rigorously confirms this).

| Statistic | Value |
| --- | --- |
| Slope b₁ (standard error) | 1.247 (0.160) |
| t-ratio for β₁ = 0 | 7.80 (p < 0.001) |
| 95% confidence interval for β₁ | 0.930 to 1.563 |
| Correlation r | 0.580 |
| R² | 33.6% |
| Residual standard deviation s | 0.0812 |

**Is Microsoft aggressive?** The estimate exceeds 1, however the t-ratio for β₁ = 1 is (1.247 − 1) / 0.160 = 1.54. That is below the critical value of about 1.98, so we cannot reject a slope of 1 at the 5% level. In fact, as can be seen in the 95% confidence intervals, there are plausible values for the slope below 1 (down to 0.93).

**Prediction.** If the market gains 5% in a month, the predicted MSFT return is 6.5%. The 95% prediction interval is wide, about −9.7% to 22.7%.

**Risk split.** The market component b₁²sₓ² is 0.0033 of MSFT’s total variance of 0.0099, or 34%. The remaining 66% is specific to the company and can be reduced by diversifying.

**Unusual points.** January 2001 is the largest outlier: MSFT rose 40.7% while the market rose 3.5%. April 2000 (MSFT −34.4%) is another. Removing January 2001 changes the slope from 1.247 to 1.197 and R² from 33.6% to 35.8%, so our conclusions hold even without considering this potential outlier.

**Comparison across stocks.**

| Stock | Slope | 95% interval | R² |
| --- | --- | --- | --- |
| Amazon | 1.87 | 1.29 to 2.45 | 25.2% |
| Apple | 1.70 | 1.21 to 2.18 | 28.7% |
| Microsoft | 1.25 | 0.93 to 1.56 | 33.6% |
| IBM | 1.22 | 0.97 to 1.47 | 43.8% |

Notice that Amazon and Apple have intervals entirely above 1, so both were aggressive over this period. In addition, the largest portion of a stock the market was able to explain was IBM at 43.8% of the variability in the returns.

## Limitations of the model

The fitted line is a useful summary, but the residuals are not normal (one of the major assumptions of basic linear regression). The problem is in the far tails: 4 of 122 standardized residuals exceed 3 in absolute value, against about 0.3 expected under normality.

- **Independence:** the correlation between consecutive residuals is −0.19, a mild negative pattern that is potentially of significance.
- **High leverage:** 3 months have more than three times the average leverage. The largest is October 2008, when the index fell 16.9%. These can drastically affect the slopes and corresponding s and R^2 values.
- **Effect on inference:** the slope is very far from zero, but exact p-values and prediction limits should be read as approximate.

## Has the sensitivity stayed the same?

All four slopes were lower in the second half of the sample, so a single beta hides change over time.

| Stock | Slope 2000–2004 (std. error) | Slope 2005–2010 (std. error) | R², first / second |
| --- | --- | --- | --- |
| MSFT | 1.53 (0.28) | 0.96 (0.16) | 35% / 37% |
| IBM | 1.64 (0.20) | 0.80 (0.14) | 55% / 35% |
| AAPL | 1.84 (0.42) | 1.55 (0.27) | 26% / 36% |
| AMZN | 2.49 (0.46) | 1.24 (0.36) | 34% / 16% |

The first period has 59 monthly returns and the second 63. The market’s volatility was similar in both (0.047 and 0.046), while each stock’s volatility fell.

## Derivative example: a call option

A call option magnifies the stock’s sensitivity to the market by more than seven times. NOTE: This example is a **simulation**: option values come from the Black–Scholes formula, not from traded prices.

Each month, a new three-month call is assumed with stock price and s<img width="1600" height="672" alt="646db70c-847e-4bcc-a4f2-50bbcd1e8ed9" src="https://github.com/user-attachments/assets/7824a10e-1f47-4bc2-a335-600053f1ee49" />
trike of $100, a 3% risk-free rate and volatility of 34.4% (MSFT’s annualized figure). It is revalued one month later using that month’s actual MSFT return.

At the start the option is worth $7.21. Its delta (the change in option value for a $1 change in the stock price) is 0.552, and its gamma (the change in delta for a $1 change in the stock price) is 0.023. The percentage sensitivity, or elasticity, is delta × stock price / option value = 7.65.

| Option return regressed on | Slope (standard error) | R² |
| --- | --- | --- |
| MSFT return | 7.86 (0.27) | 87.5% |
| S&P 500 return | 9.24 (1.42) | 26.2% |

The regression slope on MSFT (7.86) is close to the Black–Scholes elasticity (7.65). The fit is not perfect because option value is curved in the stock price (gamma) and loses value as time passes.

The sensitivities combine approximately by multiplication: option-to-market ≈ option-to-stock × stock-to-market = 7.65 × 1.247 = 9.54. This is close to the estimated 9.24.

<img width="1600" height="672" alt="646db70c-847e-4bcc-a4f2-50bbcd1e8ed9" src="https://github.com/user-attachments/assets/bb26c965-136f-4e69-b688-3d3939fa89f8" />

*Figure: fitted market model (left) and simulated option returns (right). The option points curve away from the straight line, which is the effect of gamma.*

## How the strike price changes sensitivity

The higher the strike, the cheaper the call and the larger its percentage sensitivity. All three cases start with a $100 stock and a three-month call.

| Strike | Call value | Delta | Gamma | Elasticity |
| --- | --- | --- | --- | --- |
| $90 | $13.17 | 0.771 | 0.018 | 5.86 |
| $100 | $7.21 | 0.552 | 0.023 | 7.65 |
| $110 | $3.49 | 0.336 | 0.021 | 9.62 |

Delta falls as the strike rises, because each dollar of stock movement matters less to the option’s dollar value. Elasticity rises because the option costs much less.

![Profit at expiry for stock, call, and stock plus put](payoffs.png)

*Figure: profit at expiry with a $100 purchase price and strike. The put sets a floor on losses, and the call risks only its $7.21 cost. Interest on the premiums is ignored.*

## Reshaping sensitivity with a protective put

Buying a put alongside the stock cut the worst simulated month from −34.4% to −6.5%, and left less sensitivity to falling markets than to rising ones. A put is the right to sell at a set price. Here each month starts with one share plus a three-month put struck at $100, costing $6.46, on the same Black–Scholes assumptions as the call.

The regression on the S&P 500 is run separately for the 70 months when the market rose and the 52 when it did not.

| Holding | Slope, up months | Slope, down months | R², up / down | Worst month |
| --- | --- | --- | --- | --- |
| Stock only | 1.38 | 0.87 | 15% / 14% | −34.4% |
| Call option | 12.84 | 5.13 | 12% / 15% | −99.9% |
| Stock + put | 0.87 | 0.35 | 12% / 15% | −6.5% |

For the stock plus put, the up-market slope is about 2.5 times the down-market slope. The protection has a price: the average monthly return was 0.14%, against 0.22% for the stock alone, and upside sensitivity also fell.

The evidence on the slopes is suggestive rather than conclusive. The gap of 0.52 has a t-ratio of 1.73, short of the 1.98 needed at the 5% level. The limit on losses follows from the design of the put and holds only under the simulated prices.

## Conclusions and limitations

| Question | Answer |
| --- | --- |
| How sensitive is the stock? | MSFT’s slope on the S&P 500 is 1.25 |
| How reliable is that? | 95% interval 0.93 to 1.56; it was lower after 2004 |
| How does a call change it? | Slope on the market rises to 9.24 |
| Can a derivative reshape it? | With a put, 0.87 up and 0.35 down, though the gap is not significant |

The market is a significant but partial driver of stock returns, and a derivative on a stock carries an amplified version of that exposure. Keep these limits in mind:

- The data end in 2010 and include two major downturns, so current sensitivities may differ.
- The original price provider and dividend treatment are not documented. Returns are not measured in excess of the risk-free rate.
- The S&P 500 series here is the standard index; Frees uses the equally weighted version.
- Monthly returns have heavy tails, so the t-tests and prediction interval are approximate.
- The option results assume constant volatility and no dividends.

## References

- Frees, E. W. *Regression Modeling with Actuarial and Financial Applications*, Chapter 2, Basic Linear Regression.
- Vega. [vega-datasets](https://github.com/vega/vega-datasets), version 2.8.0, files stocks.csv and sp500.csv, data for January 2000 to March 2010. Accessed December 21, 2026.
- Vega. [vega-datasets data package documentation](https://vega.github.io/vega-datasets/datapackage.html). Accessed December 21, 2026.
