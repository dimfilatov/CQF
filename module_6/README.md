# Module 6: Interest Rate and Credit Derivatives

This folder contains examples of short-rate/bond-option Monte Carlo pricing,
HJM forward-rate modelling calibrated via PCA, and CDS credit-spread/hazard-rate
bootstrapping.

## Python module overview

| Module | Summary |
| --- | --- |
| `bond_option_pricing.py` | Monte-Carlo pricing of a zero-coupon bond under a short-rate model, and of a European call option on a bond using the forward-bond measure. |
| `credit.py` | CDS pricing and hazard-rate calibration: converts CDS spreads to hazard rates (flat or bootstrapped piecewise-constant), prices the default/premium legs both numerically and in closed form, and derives an implied fair spread/hazard rate for a CDS index from its constituents' spreads. |
| `merton.py` | Merton structural credit model: prices equity/debt as options on the firm value and derives the risk-neutral default probability, hazard rate, recovery rate and (triangular-approximation) credit-spread term structure. |
| `rates.py` | HJM (Heath-Jarrow-Morton) forward-rate model calibrated via Principal Component Analysis (PCA) on historical forward-rate curves, under the Musiela parametrisation, with Monte-Carlo simulation and plotting utilities. |

## `bond_option_pricing.py`: short-rate and forward-bond Monte Carlo

`BondOptionPricer.simulate_short_rate_paths` / `price_bond` simulate the
short rate $r$ under a general one-factor diffusion and price a zero-coupon
bond $B(0,T)$ by Monte Carlo (Euler-Maruyama on $r$, trapezoidal rule on the
accumulated integral):

$$
r_j(t_i) = r_j(t_{i-1}) + \big(\mu(t_{i-1}, r_j(t_{i-1})) - \sigma(t_{i-1}, r_j(t_{i-1}))\,\theta(t_{i-1})\big)\,\Delta t_i
+ \sigma(t_{i-1}, r_j(t_{i-1}))\, Z_{j,i} \sqrt{\Delta t_i}
$$

$$
\mathrm{Int}_{j,i} = \mathrm{Int}_{j,i-1} + \tfrac{1}{2}\big(r_j(t_i) + r_j(t_{i-1})\big)\,\Delta t_i,
\qquad
B(0,T) \approx \frac{1}{N}\sum_{j=1}^{N} e^{-\mathrm{Int}_{j,M}}
$$

where:

- $\mu(t,r)$ and $\sigma(t,r)$ are the drift and volatility of the short rate
  under the real/model measure,
- $\theta(t)$ is the simulation-measure drift adjustment (distinct from the
  Hull-White calibration function of the same name, $\theta_{HW}(t)$, which
  would instead appear inside $\mu(t,r) = \theta_{HW}(t) - ar$ to fit the
  initial curve — the example `main()` uses a simple Vasicek-style constant
  long-run mean instead),
- $Z_{j,i} \sim N(0,1)$ i.i.d. across paths $j$ and steps $i$.

`BondOptionPricer.price_call_on_bond` prices a European call, struck at $K$,
on a bond maturing at $V$, with option maturity $U<V$, by simulating the
forward bond price $F(t,U,V) = B(t,V)/B(t,U)$ directly under the
$U$-forward measure (driftless, log-normal with volatility
$\sigma_{U,V}(0,U)$) rather than the short rate:

$$
F_j = F(0,U,V)\, \exp\!\left(-\sigma_{U,V}(0,U)\, W_j - \tfrac{1}{2}\sigma_{U,V}(0,U)^2\right), \qquad
C \approx \frac{B(0,U)}{N} \sum_{j=1}^{N} (F_j - K)^+
$$

with $W_j \sim N(0,1)$ i.i.d. `plot_short_rate_paths` displays a handful of
simulated $r_j(t)$ paths for visual inspection.

## `rates.py`: HJM/PCA forward-rate model

`Rates` loads historical forward curves $F(t,T)$ from `./data/rates.csv` and
calibrates a 3-factor Musiela-parametrised HJM model, then simulates it and
derives discount/yield curves. Workflow and formulas, by method:

1. **`load_data`** reads $F(t,T)$ (stored as a percentage) into a
   `(n_days, n_tenors)` array of curves, with tenors $\tau = T-t$ as columns.
2. **`compute_dr`** computes the daily changes $dr_t = F(t+1,\cdot) - F(t,\cdot)$.
3. **`compute_covariance_matrix`** builds the annualised covariance matrix
   $\Sigma = \mathrm{Cov}(dr_t)/\Delta t$.
4. **`compute_eigen`** / **`select_top_eigen`** eigen-decomposes $\Sigma$ and
   keeps the 3 largest eigenvalue/eigenvector pairs (level, slope,
   curvature), fixing each eigenvector's sign so it is predominantly
   positive.
5. **`compute_principal_components`** builds the (unfitted) volatility
   functions as
   $$\mathrm{vol}_i(\tau) = \mathrm{eigenvector}_i(\tau)\sqrt{\mathrm{eigenvalue}_i}.$$
6. **`fit_pc1` / `fit_pc2` / `fit_pc3` / `fit_volatility_functions`** smooth
   the raw PCs into continuous functions of $\tau$: PC1 (level) as a flat
   function equal to its cross-tenor median, PC2 (slope) and PC3 (curvature)
   as least-squares cubic polynomials $a_0+a_1\tau+a_2\tau^2+a_3\tau^3$, each
   with an $R^2$ goodness-of-fit.
7. **`_hjm_drift`** computes the no-arbitrage (time-homogeneous) HJM drift
   under the Musiela parametrisation,
   $$m(\tau) = \sum_i \mathrm{vol}_i(\tau) \int_0^\tau \mathrm{vol}_i(s)\,ds,$$
   with the integral evaluated by the composite trapezoidal rule.
8. **`simulate`** advances the forward curve forward in time via the
   discretised Musiela SDE
   $$
   f(t+\Delta t,\tau) = f(t,\tau) + m(\tau)\,\Delta t + \sum_i \mathrm{vol}_i(\tau)\,\phi_i\sqrt{\Delta t} + \frac{\partial f}{\partial \tau}(t,\tau)\,\Delta t,
   $$
   with $\phi_i \sim N(0,1)$ i.i.d. per factor/step/path and
   $\partial f/\partial\tau$ a finite-difference derivative along the tenor
   axis (`np.gradient`).
9. **`zcb`** recovers zero-coupon bond prices from a forward curve via the
   no-arbitrage recursion
   $$Z(0,T_i) = Z(0,T_{i-1})\, e^{-f(T_{i-1},T_i)(T_i-T_{i-1})}, \qquad Z(0,0)=1;$$
   **`compute_yield`** then derives the continuously-compounded yield curve
   $y(0,T) = -\ln Z(0,T)/T$; **`forward_zcb`** computes the single-bucket
   forward discount factors $Z(0;T_{i-1},T_i) = e^{-f(T_{i-1},T_i)(T_i-T_{i-1})}$
   and **`verify_forward_zcb`** checks the consistency
   $Z(0,T_{i-1})\,Z(0;T_{i-1},T_i) = Z(0,T_i)$.
10. **`interpolate_yield` / `interpolate_forward`** interpolate the yield
    (piecewise-linear) and the forward rate consistent with it
    ($f(t,\tau) = y(t,\tau) + \tau\, \partial y/\partial\tau$ on each linear
    segment) at an arbitrary maturity.
11. **`plot_forward_curves`** (and related plotting helpers) display forward
    curves, PCs, and simulated paths.

## `merton.py`: Merton structural credit model

`MertonModel` treats a firm's equity as a European call option on its asset
value $V$, struck at the face value of debt $D$ maturing at $T$ (Merton,
1974), and derives the implied default probability, hazard rate, recovery
rate and credit spread:

$$
d_1(T,V,D) = \frac{\ln(V/D) + \left(r + \tfrac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}},
\qquad
d_2(T,V,D) = d_1(T,V,D) - \sigma\sqrt{T}
$$

$$
E = V\,N(d_1) - D\,e^{-rT}N(d_2), \qquad
B = V\,N(-d_1) + D\,e^{-rT}N(d_2)
$$

where $E$ is the (Black-Scholes) equity value, $B$ is the risky debt value,
$r$ is the risk-free rate and $\sigma$ is the asset volatility.

- **`default_probability`** is the risk-neutral probability that assets
  fall short of debt at maturity, $\mathrm{PD} = N(-d_2)$.
- **`hazard_rate`** converts this to a flat (constant) hazard rate implied
  over horizon $T$: $h = -\ln(1-\mathrm{PD})/T$.
- **`recovery_rate`** gives the implied recovery on default,
  $$
  \mathrm{RR} = \frac{V}{D}\,e^{rT}\,\frac{N(-d_1)}{N(-d_2)}.
  $$
- **`credit_spread(method="triangular")`** applies the flat-curve
  "triangular" approximation $s \approx h\,(1-\mathrm{RR})$ (i.e.
  $\mathrm{LGD} = 1-\mathrm{RR}$), the same approximation used in
  `credit.py`'s `credit_spread_from_hr`.
- **`credit_spread_curve`** evaluates `credit_spread` across a grid of
  tenors (re-solving $d_1,d_2$ and hence $\mathrm{PD}$, $h$, $\mathrm{RR}$ at
  each $T$) to trace out an implied credit-spread term structure, and
  **`plot_credit_spread_curve`** plots it.

The module's `__main__` example also sweeps the firm value $V$ at fixed $T$
to plot how equity and debt values trade off as $V$ ranges from near-default
to comfortably solvent.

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

### Other `CDS` methods

- **`credit_spread_from_hr`** / **`bootstrap_hazard_rate_from_cds_spread(method="triangular")`**
  implement the flat-curve "triangular" approximation
  $s \approx h \cdot \mathrm{LGD}$ (equivalently $h = s/\mathrm{LGD}$), valid
  for a single, constant hazard rate.
- **`sp` / `pd` / `df`** build, on the fine `extended_tenors` grid (step
  `dt = 0.01`): the survival-probability curve
  $S(t) = e^{-h t}$ (flat $h$) or
  $S(t) = \exp\!\left(-\int_0^t h(u)\,du\right)$ (piecewise-constant $h$,
  with each $h_i$ integrated over its own segment); the per-step default
  probabilities $\mathrm{pd}_k = S(t_k) - S(t_{k+1})$; and the discount
  factors $\mathrm{df}(t) = e^{-rt}$.
- **`numerical_default_leg` / `numerical_annuity`** evaluate the default
  (protection) and premium (annuity) legs by direct summation on the fine
  grid, $\mathrm{LGD}\sum_k \mathrm{pd}_k\, \mathrm{df}(t_{k+1})$ and
  $\Delta t\sum_k S(t_{k+1})\,\mathrm{df}(t_{k+1})$ respectively, as a
  numerical check against the closed forms below.
- **`theoretical_default_leg` / `theoretical_annuity`** give the equivalent
  legs in closed form, segment by segment, reusing the same
  $S(T_{j-1})e^{-rT_{j-1}}$ and $(1-e^{-(r+h_j)\Delta T_j})/(r+h_j)$ building
  blocks as the bootstrap: for a single flat hazard rate,
  $$
  \text{default leg} = \frac{h}{r+h}\,\mathrm{LGD}\left(1-e^{-(r+h)T}\right), \qquad
  \text{annuity} = \frac{1-e^{-(r+h)T}}{r+h}.
  $$
- **`theoretical_spread`** returns the par spread
  $s = \text{default leg} / \text{annuity}$ implied by a given hazard-rate
  curve, the inverse of the bootstrap.
- **`hr_from_pd`** converts a cumulative default probability to a flat
  hazard rate via $h = -\ln(1-\mathrm{pd})/T$.

### CDS index: implied fair spread

A CDS index (e.g. CDX/iTraxx) references a basket of $n$ single-name CDS
(here $n=125$) and trades on a single index spread, even though its
constituents have different individual spreads. `CDS.implied_cds_index_spread`
solves for the flat index spread/hazard rate whose premium leg (on the
index's own annuity) reproduces the basket's true weighted premium leg at
par, i.e. it is **not** simply the average of constituent spreads:

1. The true index premium leg is the sum, across constituents, of each
   name's own annuity valued at its own spread:
   $$
   \mathrm{PL} = \sum_{k=1}^{n} s_k \cdot \mathrm{Annuity}(h_k)
   $$
   where each constituent's flat hazard rate $h_k$ is bootstrapped from its
   spread $s_k$ via the triangular approximation ($h_k = s_k/\mathrm{LGD}$),
   and $\mathrm{Annuity}(h_k)$ is `theoretical_annuity()` evaluated at that
   $h_k$ (single-tenor case).
2. Starting from $s_{\text{idx}} = \bar{s}$ (the mean constituent spread),
   the method iterates
   $$
   \mathrm{PL}_{\text{idx}} = s_{\text{idx}} \cdot \mathrm{Annuity}(h_{\text{idx}}) \cdot n,
   \qquad
   s_{\text{idx}} \leftarrow s_{\text{idx}} \cdot \frac{\mathrm{PL}}{\mathrm{PL}_{\text{idx}}},
   \qquad h_{\text{idx}} = s_{\text{idx}}/\mathrm{LGD}
   $$
   until the ratio $\mathrm{PL}/\mathrm{PL}_{\text{idx}}$ is within `eps` of
   1, returning the implied fair index spread $s_{\text{idx}}$ and its
   implied hazard rate $h_{\text{idx}}$.

## Data

- `data/rates.csv`: historical forward-rate curves $F(t,T)$ used by
  `rates.py`. The first column is the day index (business days); the header
  row (other than the first column) gives the tenors $\tau$ (in years); each
  cell is $F(t,T)$ in percent.
- `data/spreads.csv`: constituent CDS spreads (in percent) for the CDS
  index example in `credit.py`, one row per name.

## Requirements

- Python 3.x
- `numpy`, `pandas`, `scipy` (and `matplotlib` for the plotting utilities in
  `rates.py` and `credit.py`)
