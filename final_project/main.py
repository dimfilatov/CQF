from data_engineering import DataEngineering
import copy
import pandas as pd
import numpy as np
from model_configuration import ModelConfiguration
from zcb import ZCBCurve
from pipeline import price_basket, simulate_hazard_rate_paths, simulate_mtm_paths
from utils import plot_default_probability_comparison, plot_hazard_rate_curves, plot_survival_curves, plot_lines, plot_fair_basket_spreads, plot_mtm_curve, plot_hazard_rate_paths, plot_mtm_paths, plot_epe_profiles
from cva import CVA


config_path = "config.cfg"
zcb_path = "data/zcb.csv"
credit_path = "data/spread.csv"
config = ModelConfiguration(config_path)
config.load_params()
zcb = pd.read_csv(zcb_path)
credit = pd.read_csv(credit_path)
zcb_m = zcb.columns.astype(int).tolist()
zcb = zcb.iloc[0].astype(float).tolist()
credit_m = credit.columns[1:].astype(int).tolist()
cds_tenors = np.arange(config.maturity+config.arrears, step=config.arrears)
num_names = len(config.names)

#####################################
# Part 1
#####################################

#####
# Q1
#####

# Discount curve, shared by every scenario (recovery/credit/correlation
# shifts don't affect it).
zcb_curve = ZCBCurve(zcb_m, zcb)
zcb_linear = zcb_curve.df_log_linear(cds_tenors)

########
# Q2-Q3
########

data_engineering= DataEngineering(
    start_date=config.start_date,
    end_date=config.end_date,
    close_price=config.close_price,
    volume=config.volume,
    window=config.window,
)

# Step 1: Return Data
for symbol in config.names:
    data_engineering.load_data(symbol)
    returns = data_engineering.create_returns(symbol)

data_engineering.data_summary()
# data_engineering.plot_histograms_in_grid(returns)

# Step 2: Historical pseudo-samples, U = F_hat(R), per name
# The preferred version is a kernel-smoothed empirical CDF

u_hist = data_engineering.u_hist(returns)

# step 3: Correlation matrix
# The linear correlation is a required input to both, Gaussian and t copulae

# Either Pearson (linear) or Spearman rank correlation. Additional correlation transformation for Spearman is applied as we need linear correlation for t copulae modelling.
# We compare Gaussian-pearson vs t-Spearman to isolate the effect of tail dependence (nu)

if config.copula == "gaussian":
    
    # Convert historical pseudo-samples to z-scores for linear correlation calculation
    z_hist = data_engineering.z_score(u_hist)
    corr = data_engineering.correlation_matrix(X=z_hist, method="pearson")

# spearman correlation for t copula or for gaussian copula when specified
if config.copula == "t":
    # For Spearman correlation, we need to use u_hist = F_hat(R) to calculate the rank correlation
    corr = data_engineering.correlation_matrix(X=u_hist, method="spearman")

# step 4: degrees of freedom nu (t copula only)
dof_grid = range(1, 26)
optimal_nu, t_copula_log_likelihoods = data_engineering.find_optimal_t_copula_dof(
    u_hist, dof_grid, corr
)
print(f"Optimal degrees of freedom (CML): {optimal_nu}")
# data_engineering.plot_t_copula_log_likelihood(t_copula_log_likelihoods, optimal_nu)

#####
# Q4: base-case bootstrap -> copula simulation -> basket pricing
#####
# `price_basket` runs the full pipeline (credit curve bootstrap, default
# correlation, copula simulation, basket CDS pricing) for one scenario.
# With no overrides this is the unstressed base case.
base = price_basket(
    config, credit, credit_m, zcb_linear, cds_tenors, num_names, corr, optimal_nu
)
# Saved per name for reuse in the Part 3 project extension: `hazard_rates`
# (Part 1's piecewise-constant bootstrap) supplies each name's starting
# ("today") hazard rate level, and `cum_hazard` supplies each name's
# long-run (time-averaged) mean hazard rate -- see
# `pipeline.long_term_hazard_rate` / `pipeline.simulate_hazard_rate_paths`.
# `survival_probabilities` also includes the counterparty (`config.cty`,
# e.g. "C"), bootstrapped alongside the basket reference names -- it is
# not used by the basket default simulation, only later by `cva.CVA` for
# the counterparty's own marginal PD/LGD.
hazard_rates = base["hazard_rates"]
survival_probabilities = base["survival_probabilities"]
default_probabilities = base["default_probabilities"]
cum_hazard = base["cum_hazard"]
default_freq = base["default_freq"]
u_sim = base["u_sim"]
cds = base["cds"]
fair_spread = base["fair_spread"]
mtm_curve = base["mtm_curve"]

# Plot hazard rate and survival curves for all names together
# plot_hazard_rate_curves(hazard_rates, cds_tenors)
# plot_survival_curves(survival_probabilities)

# Validation step
# Compare, per name, the bootstrapped (implied) cumulative default probability
# term structure against the Monte-Carlo-simulated default frequency term
# structure. Only meaningful for the basket reference names (`config.names`)
# -- `default_probabilities` also includes the counterparty (`config.cty`),
# which isn't simulated (`default_freq` only has basket-name entries, see
# `pipeline.simulate_defaults`), so it's excluded here.
basket_default_probabilities = {name: default_probabilities[name] for name in config.names}
plot_default_probability_comparison(basket_default_probabilities, default_freq, cds_tenors[1:])

for kth_to_def, spread in fair_spread.items():
    print(f"Fair basket spread for {kth_to_def}-th to default: {spread}")

# for (kth_to_def, t), mtm in mtm_curve.items():
#     print(f"MTM for {kth_to_def}-th to default at time {t}: {mtm}")

plot_mtm_curve(mtm_curve)


#####################################
# Part 2: Stress testing
#####################################
# Each scenario stresses exactly one risk factor at a time by passing a
# single non-zero override into `price_basket`; the pricing pipeline
# itself is defined once (in pipeline.py) and is never re-implemented or
# hand-edited per scenario. Add/remove entries here (or combine several
# overrides in one entry) to change what gets stress tested.
#
# Stress scenarios are priced at a higher simulation count than the Q4
# base case, since the correlation shift in particular moves the tail
# (higher-order default) spreads, which converge more slowly. "Base" is
# re-priced here at the same simulation count so every line in the
# comparison plot shares the same Monte Carlo noise level.
stress_config = copy.copy(config)
#stress_config.n_simulations = 500_000

stress_scenarios = {
    "Correlation stress": {"correlation_shift": config.correlation_shift},
    "Credit spread stress": {"credit_shift": config.credit_shift},
    "Recovery stress": {"recovery_shift": config.recovery_shift},
}

base_stress = price_basket(
    stress_config, credit, credit_m, zcb_linear, cds_tenors, num_names, corr, optimal_nu
)
scenario_fair_spreads = {"Base": base_stress["fair_spread"]}
for scenario_name, overrides in stress_scenarios.items():
    result = price_basket(
        stress_config, credit, credit_m, zcb_linear, cds_tenors, num_names, corr, optimal_nu, **overrides
    )
    scenario_fair_spreads[scenario_name] = result["fair_spread"]
    spreads_bps = {k: round(v * 10**4, 1) for k, v in result["fair_spread"].items()}
    print(f"[{scenario_name}] fair basket spreads (bps): {spreads_bps}")

plot_fair_basket_spreads(scenario_fair_spreads)


#####################################
# Part 3: Project extension -- stochastic hazard-rate paths & basket MtM
#####################################
# Part 1 priced the basket off a single, deterministic (bootstrap-implied)
# hazard rate curve per name. Here each name's hazard rate is instead
# simulated forward as a mean-reverting (Ornstein-Uhlenbeck) process,
#     d(lambda) = theta * (mu - lambda) dt + sigma dW,
# with mu = that name's Part 1 long-run (time-averaged) hazard rate, and
# theta (speed of mean reversion) / sigma (instantaneous volatility) shared
# across names (config.cfg, [hazard_rate_sim]). Every simulated hazard-rate
# path is turned into a cumulative hazard curve and fed back into the same
# copula-based default-time simulation and kth-to-default basket pricer as
# Part 1 -- holding the Part 1 base-case fair spread fixed as the
# contractual spread -- producing one simulated MtM "path" per scenario,
# per k-th-to-default order.
hazard_extension = simulate_hazard_rate_paths(config, cds_tenors, hazard_rates, cum_hazard)
long_term_mu = hazard_extension["mu"]
hazard_rate_paths = hazard_extension["hazard_paths"]
cum_hazard_paths = hazard_extension["cum_hazard_paths"]
mtm_paths = simulate_mtm_paths(
    config, config.recovery, zcb_linear, cds_tenors, num_names, corr, optimal_nu,
    cum_hazard_paths, fair_spread,
)

print("Long-term (time-averaged) hazard rate per name, used as mu:")
for name, mu_name in long_term_mu.items():
    print(f"  {name}: {mu_name * 10**4:.1f} bps")

plot_hazard_rate_paths(hazard_rate_paths, hazard_extension["t_grid"], mu=long_term_mu)
plot_mtm_paths(mtm_paths, cds_tenors)

#####################################
# Part 3 (cont.): CVA against the counterparty
#####################################
# The simulated MtM paths above are the trade's own exposure (driven by
# the basket reference names' default risk); the counterparty's default
# risk is a separate credit entity (config.cty, e.g. "C"), whose own
# bootstrapped survival probability (Part 1, `bootstrap_credit_curves`)
# supplies PD_cty for the CVA formula. The counterparty's recovery is
# assumed equal to the basket reference names' (config.recovery), since
# both were bootstrapped under the same recovery assumption in Part 1.
sp = survival_probabilities[config.cty]
cva = CVA(mtm_paths, config.recovery, zcb_linear, total_notional=num_names * config.notional)

cva_bps_by_kth_to_def = cva.cva_bps(sp)
for kth_to_def, value_bps in cva_bps_by_kth_to_def.items():
    print(f"CVA for {kth_to_def}-th to default (counterparty {config.cty}): {value_bps:.2f} bps")

epe_profiles = cva.epe_profiles()
plot_epe_profiles(epe_profiles, cds_tenors)



##############
# Appendix
##############

#####
# CDS repricing validation (per name)
#####
# As a sanity check on the bootstrap in Q1, reprice each name's CDS spreads
# from its bootstrapped survival probabilities -- using the same quarterly
# premium-accrual grid the bootstrap itself assumed -- and compare the
# repriced spread at each annual market tenor against the original quoted
# market spread: a correct bootstrap should reproduce them (near) exactly.

# `cds.fair_spread` only relies on `self.LGD` plus its own `p`/`zcb`/`t`
# arguments, so the base-case `cds` instance built by `price_basket` above
# (with the same recovery assumption) can be reused here directly.

fair_spreads = {
    ticker: cds.fair_spread(p, zcb_linear)
    for ticker, p in survival_probabilities.items()
}

# `fair_spreads[ticker]` holds one fair spread per quarterly arrear
# (cds_tenors[1:]); keep only the ones at the annual market tenors (every
# 4th quarter, i.e. 1y, 2y, ..., 5y) where we actually have quoted spreads.
annual_step = int(round(1 / config.arrears))
fair_spreads_annual = {
    ticker: s[annual_step - 1::annual_step] for ticker, s in fair_spreads.items()
}

market_spreads_df = credit.set_index("Ticker").drop(columns="0")
market_spreads_df.columns = market_spreads_df.columns.astype(int)

fair_spreads_df = pd.DataFrame(fair_spreads_annual, index=market_spreads_df.columns).T * 10**4
repricing_error_bps = (fair_spreads_df - market_spreads_df).abs()

print("Repriced CDS spreads (bps):")
print(fair_spreads_df)
print("Max repricing error (bps):", repricing_error_bps.values.max())

# Plot all names' repriced credit curves in one chart
plot_lines(fair_spreads_df.T, title="Repriced CDS Spreads by Name",
           xTitle="Tenor (years)", yTitle="Fair spread (bps)")

