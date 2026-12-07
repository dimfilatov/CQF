# Module 6: Interest Rate and Credit Derivatives

This folder contains examples of short-rate/bond-option Monte Carlo pricing,
HJM forward-rate modelling calibrated via PCA, and CDS credit-spread/hazard-rate
bootstrapping.

## Python module overview

| Module | Summary |
| --- | --- |
| `bond_option_pricing.py` | Monte-Carlo pricing of a zero-coupon bond under a short-rate model, and of a European call option on a bond using the forward-bond measure. |
| `credit.py` | CDS pricing and hazard-rate calibration: converts CDS spreads to hazard rates (flat or bootstrapped piecewise-constant), and prices the default/premium legs both numerically and in closed form. |
| `rates.py` | HJM (Heath-Jarrow-Morton) forward-rate model calibrated via Principal Component Analysis (PCA) on historical forward-rate curves, under the Musiela parametrisation, with Monte-Carlo simulation and plotting utilities. |

## `credit.py`: CDS hazard-rate bootstrap

`CDS.piecewise_constant_hazard_rate` bootstraps a piecewise-constant hazard
rate curve from a market CDS term structure (`tenors` / `cds_spread`),
matching each tenor's par spread in turn while keeping previously
bootstrapped segments fixed.

For each tenor $T_i$, the bootstrapped hazard rate $h_i$ (constant over the
segment $(T_{i-1}, T_i]$, with $T_0 = 0$) is the root of the par CDS spread
equation:

$$
s_i \sum_{j=1}^{i} S(T_{j-1})\, e^{-rT_{j-1}} \cdot \frac{1 - e^{-(r+h_j)(T_j - T_{j-1})}}{r + h_j}
\;=\;
\mathrm{LGD} \sum_{j=1}^{i} S(T_{j-1})\, e^{-rT_{j-1}} \cdot h_j \cdot \frac{1 - e^{-(r+h_j)(T_j - T_{j-1})}}{r + h_j}
$$

where:

- $s_i$ is the market CDS spread at tenor $T_i$,
- $r$ is the flat interest rate and $\mathrm{LGD}$ is the loss given default,
- $S(T_{j-1}) = \exp\left(-\sum_{k<j} h_k (T_k - T_{k-1})\right)$ is the survival probability to the start of segment $j$,
- the left-hand side is the (risky) annuity leg and the right-hand side is the protection leg,
- $h_1, \dots, h_{i-1}$ are already known from previous bootstrap steps; only $h_i$ is unknown at step $i$.

`CDS.plot_hazard_rate_curve` plots the resulting curve as a step function,
since each $h_i$ is constant over its segment.

## Data

- `data/rates.csv`: historical forward-rate curves $F(t,T)$ used by
  `rates.py`. The first column is the day index (business days); the header
  row (other than the first column) gives the tenors $\tau$ (in years); each
  cell is $F(t,T)$ in percent.

## Requirements

- Python 3.x
- `numpy`, `pandas`, `scipy` (and `matplotlib` for the plotting utilities in
  `rates.py` and `credit.py`)
