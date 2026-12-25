from cds import CDS
from data_engineering import DataEngineering
import pandas as pd
import numpy as np
from simulation_engine import SimulationEngine
from model_configuration import ModelConfiguration
from zcb import ZCBCurve
from credit import CreditCurve
from utils import plot_default_probability_comparison, plot_hazard_rate_curves, plot_survival_curves, plot_lines, plot_fair_basket_spreads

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
num_names = credit.shape[0]

#####################################
# Part 1
#####################################

#####
# Q1   
#####

# Bootstrap hazard rates per name: one Curves instance per CDS spread row
zcb = ZCBCurve(zcb_m, zcb)
zcb_linear = zcb.df_log_linear(cds_tenors)
hazard_rates = {}
survival_probabilities = {}
default_probabilities = {}
cum_hazard = {}
for _, row in credit.iterrows():
    spreads = (row.drop("Ticker").astype(float) / 10**4).tolist()
    credit = CreditCurve(credit_m, config.recovery, spreads)
    p = credit.survival_probability(zcb_linear, cds_tenors)
    survival_probabilities[row["Ticker"]] = p
    hazard_rates[row["Ticker"]] = credit.hazard_rate(p, cds_tenors)
    default_probabilities[row["Ticker"]] = credit.default_probability(p)
    cum_hazard[row["Ticker"]] = credit.cumulative_hazard(p, cds_tenors)

# Plot hazard rate and survival curves for all names together
# plot_hazard_rate_curves(hazard_rates, cds_tenors)
# plot_survival_curves(survival_probabilities)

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
for symbol in config.yahoo_symbols:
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

# step 5: Simulated uniforms, then default times
chol = data_engineering.cholesky_decomposition(corr)

# simulate pseudo-random uniforms based on the specified copula with the same number of observations as the historical data (for comparison purposes)

if config.copula == "gaussian":
    sim_engine = SimulationEngine(
        n=config.n_simulations, #u_hist.shape[0],
        chol=chol,
        seed=config.random_state
    )
    u_sim = sim_engine.gaussian_copula_marginal_uniform_variates()
    # data_engineering.plot_bivariate_scatter_comparison(u_hist, u_sim, copula_label="Gaussian")

if config.copula == "t":
    sim_engine = SimulationEngine(
        n=config.n_simulations, #u_hist.shape[0],
        chol=chol,
        nu=optimal_nu,
        seed=config.random_state
    )
    u_sim = sim_engine.t_copula_marginal_uniform_variates()
    # data_engineering.plot_bivariate_scatter_comparison(u_hist, u_sim, copula_label="t")

#####
# Q4
#####
# Simulate time-to-default
ttd = {}
default = {}
default_freq = {}
for i, name in enumerate(config.yahoo_symbols):
    ttd[name] = sim_engine.simulate_ttd(
        marginal_uniform_variates=u_sim[:, i],
        cum_hazard=cum_hazard[name],
        tenors=cds_tenors[1:]
    )
    default[name] = sim_engine.default(ttd[name], cds_tenors[1:], t2d_floor=config.t2d_floor)
    default_freq[name] = sim_engine.default_frequency(default[name])

# Validation step
# Compare, per name, the bootstrapped (implied) cumulative default probability
# term structure against the Monte-Carlo-simulated default frequency term structure.
plot_default_probability_comparison(default_probabilities, default_freq, cds_tenors[1:])

cum_default = SimulationEngine.cumulative_default_count(default)
cds = CDS(
    recovery=config.recovery,
    zcb=zcb_linear[1:],
    cum_default=cum_default,
    num_names=num_names,
    arrears=config.arrears,
    notional=config.notional
    
)
fair_spread= {}
for kth_to_def in range(1, config.basket_size + 1):

    fair_spread[kth_to_def] = cds.fair_basket_spread(kth_to_def)
    print(f"Fair basket spread for {kth_to_def}-th to default: {fair_spread[kth_to_def]}")

plot_fair_basket_spreads(fair_spread)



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
# arguments, so the basket-pricing `cds` instance created in Q4 (built with
# the same recovery assumption) can be reused here directly.
fair_spreads = {
    ticker: cds.fair_spread(p, zcb_linear, cds_tenors)
    for ticker, p in survival_probabilities.items()
}

# `fair_spreads[ticker]` holds one fair spread per quarterly arrear
# (cds_tenors[1:]); keep only the ones at the annual market tenors (every
# 4th quarter, i.e. 1y, 2y, ..., 5y) where we actually have quoted spreads.
annual_step = int(round(1 / config.arrears))
fair_spreads_annual = {
    ticker: s[annual_step - 1::annual_step] for ticker, s in fair_spreads.items()
}

# Re-read the original market spreads: `credit` was reassigned inside the
# Q1 loop (it now holds the last bootstrapped CreditCurve, not the DataFrame).
market_spreads_df = pd.read_csv(credit_path).set_index("Ticker").drop(columns="0")
market_spreads_df.columns = market_spreads_df.columns.astype(int)

fair_spreads_df = pd.DataFrame(fair_spreads_annual, index=market_spreads_df.columns).T * 10**4
repricing_error_bps = (fair_spreads_df - market_spreads_df).abs()

print("Repriced CDS spreads (bps):")
print(fair_spreads_df)
print("Max repricing error (bps):", repricing_error_bps.values.max())

# Plot all names' repriced credit curves in one chart
plot_lines(fair_spreads_df.T, title="Repriced CDS Spreads by Name",
           xTitle="Tenor (years)", yTitle="Fair spread (bps)")

