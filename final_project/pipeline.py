"""Reusable credit-basket pricing pipeline.

Stress testing means re-bootstrapping the per-name credit curves,
re-simulating correlated default times, and re-pricing the basket CDS legs
under a perturbed recovery, credit spread, or default correlation
assumption. `price_basket` encapsulates that whole chain as a single call,
so every stress scenario -- one risk factor shifted at a time, or several
shifted together -- is just a different set of keyword overrides. The
pipeline logic itself is defined once here and never re-implemented or
hand-edited per scenario.
"""
import numpy as np
import pandas as pd

from cds import CDS
from credit import CreditCurve
from data_engineering import DataEngineering
from hazard_rate import HazardRate
from simulation_engine import SimulationEngine


def bootstrap_credit_curves(credit_df, credit_m, zcb_linear, cds_tenors, recovery, credit_shift=0.0):
    """Bootstrap per-name survival/hazard/default curves from market CDS
    spreads, under a given recovery assumption and an optional parallel
    (additive, decimal) shift applied to every name's spread curve.

    Args:
        credit_df (pd.DataFrame): market CDS spread quotes (bps), one row
            per name, with a "Ticker" column (as read from spread.csv). This
            bootstraps a curve for every row indiscriminately, so `credit_df`
            is expected to hold both the basket reference names (`config.names`)
            and the counterparty (`config.cty`) -- the latter's curve is not
            used by the basket default simulation (which only loops over
            `config.names`), but its survival probability is what `cva.CVA`
            needs for the counterparty's own marginal PD.
        credit_m (list): tenor grid (years) of the quoted spreads.
        zcb_linear (np.ndarray): discount factors aligned with `cds_tenors`.
        cds_tenors (np.ndarray): bootstrap grid (years), starting at 0.
        recovery (float): recovery rate assumption used for every name.
        credit_shift (float): additive shift (decimal, e.g. 0.01 for
            +100bps) applied to every name's spread curve before bootstrap.

    Returns:
        dict: "hazard_rates", "survival_probabilities",
            "default_probabilities", "cum_hazard" -- each name (including
            the counterparty) -> array.
    """
    hazard_rates = {}
    survival_probabilities = {}
    default_probabilities = {}
    cum_hazard = {}
    for _, row in credit_df.iterrows():
        spreads = (row.drop("Ticker").astype(float) / 10**4 + credit_shift).tolist()
        credit_curve = CreditCurve(credit_m, recovery, spreads)
        p = credit_curve.survival_probability(zcb_linear, cds_tenors)
        survival_probabilities[row["Ticker"]] = p
        hazard_rates[row["Ticker"]] = credit_curve.hazard_rate(p, cds_tenors)
        default_probabilities[row["Ticker"]] = credit_curve.default_probability(p)
        cum_hazard[row["Ticker"]] = credit_curve.cumulative_hazard(p, cds_tenors)

    return {
        "hazard_rates": hazard_rates,
        "survival_probabilities": survival_probabilities,
        "default_probabilities": default_probabilities,
        "cum_hazard": cum_hazard,
    }


def stress_correlation(corr, correlation_shift):
    """Apply an additive shift to a correlation matrix's off-diagonal
    entries, then repair it back onto the PSD correlation manifold.

    Args:
        corr (pd.DataFrame or np.ndarray): base (unstressed) correlation matrix.
        correlation_shift (float): additive shift applied to every
            off-diagonal entry (e.g. 0.2 to simulate crisis-level
            correlation breakdown); 0.0 returns `corr` unchanged.

    Returns:
        same type as `corr`: the stressed, PSD-repaired correlation matrix.
    """
    if correlation_shift == 0.0:
        return corr

    values = corr.values if isinstance(corr, pd.DataFrame) else np.asarray(corr)
    off_diagonal_mask = 1.0 - np.eye(len(values))
    shifted = np.clip(values + correlation_shift * off_diagonal_mask, -0.999, 0.999)
    np.fill_diagonal(shifted, 1.0)
    repaired = DataEngineering.nearest_correlation_matrix(shifted, eigenvalue_floor=1e-8)

    if isinstance(corr, pd.DataFrame):
        return pd.DataFrame(repaired, index=corr.index, columns=corr.columns)
    return repaired


def simulate_defaults(config, corr, optimal_nu, cum_hazard, cds_tenors):
    """Simulate correlated default times/indicators for every name under
    the given (possibly stressed) correlation matrix and copula.

    Args:
        config (ModelConfiguration): loaded model configuration (uses
            `n_simulations`, `random_state`, `copula`, `names`,
            `t2d_floor`).
        corr (pd.DataFrame or np.ndarray): default correlation matrix.
        optimal_nu (int): t-copula degrees of freedom (ignored unless
            `config.copula == "t"`).
        cum_hazard (dict): name -> cumulative hazard array aligned with
            `cds_tenors[1:]`.
        cds_tenors (np.ndarray): arrear grid (years), starting at 0.

    Returns:
        dict: "cum_default" (cumulative default count across names, shape
            n_simulations x len(cds_tenors[1:])), "default_freq" (per-name
            simulated default frequency per arrear), "u_sim" (simulated
            copula uniforms, shape n_simulations x num_names) and "chol"
            (Cholesky factor of the correlation matrix actually used) --
            the latter two are only needed for dependence-structure
            diagnostics (e.g. simulated-vs-historical scatter checks).
    """
    chol = DataEngineering.cholesky_decomposition(np.asarray(corr))
    sim_engine = SimulationEngine(
        n=config.n_simulations,
        chol=chol,
        seed=config.random_state,
        nu=optimal_nu if config.copula == "t" else None,
    )

    if config.copula == "gaussian":
        u_sim = sim_engine.gaussian_copula_marginal_uniform_variates()
    elif config.copula == "t":
        u_sim = sim_engine.t_copula_marginal_uniform_variates()
    else:
        raise ValueError(f"Unsupported copula: {config.copula}")

    default = {}
    default_freq = {}
    for i, name in enumerate(config.names):
        ttd = sim_engine.simulate_ttd(
            marginal_uniform_variates=u_sim[:, i],
            cum_hazard=cum_hazard[name],
            tenors=cds_tenors[1:],
        )
        default[name] = sim_engine.default(ttd, cds_tenors[1:], t2d_floor=config.t2d_floor)
        default_freq[name] = sim_engine.default_frequency(default[name])

    cum_default = SimulationEngine.cumulative_default_count(default)
    return {"cum_default": cum_default, "default_freq": default_freq, "u_sim": u_sim, "chol": chol}


def price_basket(
    config,
    credit_df,
    credit_m,
    zcb_linear,
    cds_tenors,
    num_names,
    corr,
    optimal_nu=None,
    recovery_shift=0.0,
    credit_shift=0.0,
    correlation_shift=0.0,
):
    """Run the full bootstrap -> copula-simulation -> basket-CDS-pricing
    pipeline for a single scenario.

    `recovery_shift`, `credit_shift`, and `correlation_shift` each default
    to 0.0 (base case). Passing a non-zero value for exactly one of them
    stresses that risk factor in isolation; passing several at once
    stresses them jointly. Either way the pipeline below is executed
    unchanged -- only its inputs differ per scenario.

    Args:
        config (ModelConfiguration): loaded model configuration.
        credit_df (pd.DataFrame): market CDS spread quotes (bps), one row
            per name (as read from spread.csv).
        credit_m (list): tenor grid (years) of the quoted spreads.
        zcb_linear (np.ndarray): discount factors aligned with `cds_tenors`.
        cds_tenors (np.ndarray): basket CDS arrear grid (years), from 0.
        num_names (int): number of names in the basket.
        corr (pd.DataFrame or np.ndarray): base (unstressed) default
            correlation matrix.
        optimal_nu (int): t-copula degrees of freedom (ignored for the
            Gaussian copula).
        recovery_shift (float): additive shift applied to `config.recovery`.
        credit_shift (float): additive (decimal) shift applied to every
            name's spread curve.
        correlation_shift (float): additive shift applied to the
            off-diagonal correlation entries.

    Returns:
        dict: "fair_spread" (kth_to_def -> fair basket spread), "cds" (the
            `CDS` instance used, reusable e.g. for per-name repricing
            validation), plus the bootstrap diagnostics
            ("hazard_rates", "survival_probabilities",
            "default_probabilities", "cum_hazard"), the simulation
            diagnostics ("default_freq", "u_sim", "chol" -- the latter two
            for dependence-structure checks), and "stressed_corr" (the
            correlation matrix actually used, after `correlation_shift`).
    """
    recovery = config.recovery + recovery_shift
    curves = bootstrap_credit_curves(credit_df, credit_m, zcb_linear, cds_tenors, recovery, credit_shift)
    stressed_corr = stress_correlation(corr, correlation_shift)
    simulation = simulate_defaults(
        config, stressed_corr, optimal_nu, curves["cum_hazard"], cds_tenors
    )

    cds = CDS(
        recovery=recovery,
        zcb=zcb_linear[1:],
        cum_default=simulation["cum_default"],
        num_names=num_names,
        arrears=config.arrears,
        notional=config.notional,
        cds_tenors=cds_tenors,
    )
    fair_spread = {k: cds.fair_basket_spread(k) for k in range(1, config.basket_size + 1)}
    mtm_curve = {(k, t): cds.mtm(fair_spread[k], k, t, True) for k in range(1, config.basket_size + 1) for t in cds_tenors[1:]}
    mtm_curve.update({(k, 0): cds.mtm(fair_spread[k], k, 0, True) for k in range(1, config.basket_size + 1)})
    
    return {
        "fair_spread": fair_spread,
        "cds": cds,
        "mtm_curve": mtm_curve,
        "default_freq": simulation["default_freq"],
        "u_sim": simulation["u_sim"],
        "chol": simulation["chol"],
        "stressed_corr": stressed_corr,
        **curves,
    }


def long_term_hazard_rate(cum_hazard, maturity):
    """Long-run (time-averaged) hazard rate per name, used as the
    mean-reversion level ('mu') of the Part 3 hazard-rate SDE.

    Since `cum_hazard[name]` is the cumulative hazard integral up to each
    tenor, `cum_hazard[name][-1] / maturity` is exactly the time-average of
    the piecewise-constant bootstrapped hazard rate over [0, maturity].

    Args:
        cum_hazard (dict): name -> cumulative hazard array aligned with
            `cds_tenors[1:]` (Part 1 bootstrap, see `bootstrap_credit_curves`).
        maturity (float): horizon (years) the cumulative hazard was built over.

    Returns:
        dict: name -> long-run mean hazard rate (float).
    """
    return {name: float(h[-1]) / maturity for name, h in cum_hazard.items()}


def _mtm_curve_from_cum_hazard(
    config, recovery, zcb_linear, cds_tenors, num_names, corr, optimal_nu, cum_hazard, fair_spread, protection_buyer=True
):
    """Simulate correlated default times from `cum_hazard` and mark a basket
    CDS with contractual spreads fixed at `fair_spread` to market, for every
    k-th-to-default order and every arrear in `cds_tenors`. Used by
    `simulate_hazard_rate_mtm_paths` to reprice the basket along each
    simulated hazard-rate path while holding the traded spread fixed.
    """
    simulation = simulate_defaults(config, corr, optimal_nu, cum_hazard, cds_tenors)
    cds = CDS(
        recovery=recovery,
        zcb=zcb_linear[1:],
        cum_default=simulation["cum_default"],
        num_names=num_names,
        arrears=config.arrears,
        notional=config.notional,
        cds_tenors=cds_tenors,
    )
    mtm_curve = {(k, t): cds.mtm(fair_spread[k], k, t, protection_buyer) for k in fair_spread for t in cds_tenors[1:]}
    mtm_curve.update({(k, 0): cds.mtm(fair_spread[k], k, 0, protection_buyer) for k in fair_spread})
    return mtm_curve


def simulate_hazard_rate_paths(config, cds_tenors, hazard_rates, cum_hazard):
    """Project extension: simulate each name's hazard rate forward as a
    mean-reverting process and derive its cumulative hazard along every
    simulated path.

    Each name's starting level (`lam_0`) is its own short-end bootstrapped
    hazard rate (`hazard_rates[name][0]`) and its mean-reversion level
    (`mu`) is its long-run time-averaged hazard rate (`long_term_hazard_rate`,
    from the Part 1 `cum_hazard`); `theta`/`sigma` are shared across names
    (config.cfg, [hazard_rate_sim]).

    Args:
        config (ModelConfiguration): loaded model configuration (uses
            `names`, `random_state`, `hazard_theta`, `hazard_sigma`,
            `hazard_dt`, `hazard_n_paths`).
        cds_tenors (np.ndarray): arrear grid (years), from 0; its last value
            is used as the hazard-rate simulation horizon.
        hazard_rates (dict): name -> bootstrapped piecewise-constant hazard
            rate array (Part 1), used for each name's starting level.
        cum_hazard (dict): name -> bootstrapped cumulative hazard array
            (Part 1), used to derive each name's long-run mean.

    Returns:
        dict: "mu" (name -> long-run mean hazard rate), "t_grid" (the
            hazard-rate SDE's own (finer, `hazard_dt`-spaced) simulation
            grid), "hazard_paths" (name -> array (n_paths, len(t_grid)) of
            simulated hazard-rate paths), "cum_hazard_paths" (name -> array
            (n_paths, len(cds_tenors[1:])) of cumulative hazard read off
            `t_grid` at each `cds_tenors` arrear via
            `HazardRate.cumulative_hazard`'s time mask).
    """
    maturity = float(cds_tenors[-1])
    dt = config.hazard_dt
    n_paths = config.hazard_n_paths
    mu = long_term_hazard_rate(cum_hazard, maturity)

    hazard_paths = {}
    cum_hazard_paths = {}
    t_grid = None
    for name in config.names:
        model = HazardRate(
            lam_0=hazard_rates[name][0],
            mu=mu[name],
            theta=config.hazard_theta,
            sigma=config.hazard_sigma,
            seed=config.random_state,
        )
        paths = model.simulate_hazard_rate(T=maturity, N=n_paths, dt=dt)
        hazard_paths[name] = paths
        if t_grid is None:
            t_grid = np.arange(paths.shape[1]) * dt
        # Read the cumulative hazard off the (finer, daily) simulation grid
        # at each CDS arrear tenor via HazardRate.cumulative_hazard's time mask.
        cum_hazard_paths[name] = np.column_stack(
            [model.cumulative_hazard(dt, paths, t)[:, int(round(t / dt))] for t in cds_tenors[1:]]
        )

    return {"mu": mu, "t_grid": t_grid, "hazard_paths": hazard_paths, "cum_hazard_paths": cum_hazard_paths}


def simulate_mtm_paths(
    config, recovery, zcb_linear, cds_tenors, num_names, corr, optimal_nu, cum_hazard_paths, fair_spread
):
    """Project extension: reprice the kth-to-default basket CDS (holding
    the Part 1 base-case `fair_spread` fixed) along every simulated
    hazard-rate path's cumulative hazard scenario (`cum_hazard_paths`,
    from `simulate_hazard_rate_paths`) -- turning the single, deterministic
    Part 1 MtM curve into a distribution of simulated MtM "paths" per
    k-th-to-default order, driven by hazard-rate uncertainty.

    Args:
        config (ModelConfiguration): loaded model configuration (uses
            `names`, `random_state`, `arrears`, `basket_size`,
            `hazard_n_paths`, plus whatever `simulate_defaults`/`CDS` need).
        recovery (float): recovery rate assumption (same one `fair_spread`
            was priced under, i.e. the Part 1 base case).
        zcb_linear (np.ndarray): discount factors aligned with `cds_tenors`.
        cds_tenors (np.ndarray): arrear grid (years), from 0.
        num_names (int): number of names in the basket.
        corr (pd.DataFrame or np.ndarray): default correlation matrix (Part
            1 base case).
        optimal_nu (int): t-copula degrees of freedom (ignored for the
            Gaussian copula).
        cum_hazard_paths (dict): name -> array (n_paths, len(cds_tenors[1:]))
            of simulated cumulative hazard paths (`simulate_hazard_rate_paths`).
        fair_spread (dict): kth_to_def -> fair basket spread (Part 1 base
            case), held fixed as the contractual spread being marked to
            market along every simulated path.

    Returns:
        dict: kth_to_def -> array (n_paths, len(cds_tenors)) of simulated
            MtM term structures, one row per simulated hazard-rate scenario.
    """
    n_paths = config.hazard_n_paths
    mtm_paths = {k: np.empty((n_paths, len(cds_tenors))) for k in fair_spread}
    for j in range(n_paths):
        cum_hazard_scenario = {name: cum_hazard_paths[name][j] for name in config.names}
        mtm_curve = _mtm_curve_from_cum_hazard(
            config, recovery, zcb_linear, cds_tenors, num_names, corr, optimal_nu, cum_hazard_scenario, fair_spread
        )
        for k in fair_spread:
            mtm_paths[k][j, 0] = mtm_curve[(k, 0)]
            for idx, t in enumerate(cds_tenors[1:], start=1):
                mtm_paths[k][j, idx] = mtm_curve[(k, t)]

    return mtm_paths
