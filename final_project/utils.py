# add a grid plot function to compare default frequencies against default probabilities across names
    # Plotly's default qualitative palette, for a similar look to plotly charts.
PALETTE = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
            "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
NEUTRAL_COLOR = "#2a3f5f"
import numpy as np

def plot_default_probability_comparison(default_probabilities, default_frequency, tenors, show=True):
    """Plot a grid of line charts, one per name, comparing the bootstrapped
    (implied) cumulative default probability term structure against the
    Monte-Carlo-simulated default frequency term structure, across arrears.

    Args:
        default_probabilities (dict): name -> array of cumulative implied
            default probabilities, including the leading t=0 value (0);
            only the entries aligned with `tenors` (i.e. `[1:]`) are plotted.
        default_frequency (dict): name -> array of simulated default
            frequencies per arrear (fraction of simulated paths that
            defaulted by each tenor in `tenors`).
        tenors (array-like): arrear boundaries (years) shared across names.
        show (bool): whether to call plt.show() after building the grid.

    Returns:
        matplotlib.figure.Figure: the figure containing the grid of subplots.
    """
    import matplotlib.pyplot as plt

    names = list(default_probabilities.keys())
    num_columns = min(3, len(names))
    num_rows = (len(names) + num_columns - 1) // num_columns
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(5 * num_columns, 4 * num_rows), squeeze=False)
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        implied = np.asarray(default_probabilities[name])[-len(tenors):] * 100
        simulated = np.asarray(default_frequency[name]) * 100
        ax.plot(tenors, implied, marker="o", markersize=4, linewidth=1.5,
                color=PALETTE[0], label="Implied (bootstrap)")
        ax.plot(tenors, simulated, marker="o", markersize=4, linewidth=1.5,
                color=PALETTE[1], label="Simulated (Monte Carlo)")
        ax.set_title(name, loc="left", fontsize=12, color=NEUTRAL_COLOR)
        ax.set_xlabel("Tenor (years)")
        ax.set_ylabel("Default probability (%)")
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", frameon=False)

    for j in range(len(names), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Implied vs Simulated Default Probability Term Structures by Name")
    plt.tight_layout()
    if show:
        plt.show()
        plt.close(fig)

    return fig

def plot_hazard_rate_curves(hazard_rates, t, ax=None, show=True):
        """Plot piecewise-constant hazard rate curves as step functions, one
        per name, all on the same axes.

        hazard_rates : mapping of name -> array aligned with self.tenors,
                        where hazard_rates[name][i] applies to the segment
                        between tenors[i-1] (or 0 for the first segment) and
                        tenors[i]. A plain array/list is also accepted for a
                        single, unlabeled curve.
        """
        import matplotlib.pyplot as plt

        if not isinstance(hazard_rates, dict):
            hazard_rates = {"Hazard rate": hazard_rates}

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        # self.tenors already starts at 0 (e.g. [0, 1, 2, ...]); each
        # hazard_rates[i] applies over (tenors[i], tenors[i+1]]. The
        # duplicated last value is only there to match step()'s x/y length
        # requirement and is never actually rendered.
        boundaries = t

        for i, (name, rates) in enumerate(hazard_rates.items()):
            step_values = np.append(rates, rates[-1]) * 100
            color = PALETTE[i % len(PALETTE)]
            ax.step(boundaries, step_values, where="post", marker="o", markersize=3,
                    label=name, color=color)

        ax.set_xlabel("Tenor (years)")
        ax.set_ylabel("Hazard rate (%)")
        ax.set_title("Piecewise-constant hazard rate curves", loc="left", fontsize=14,
                     color=NEUTRAL_COLOR)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(hazard_rates) > 1:
            ax.legend(loc="best", frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax

def plot_survival_curves(p, ax=None, show=True):
        """Plot survival probability curves, one per name, all on the same axes.

        survival_probabilities : mapping of name -> array aligned with
                                  self.tenors (including the t=0 value of 1.0).
                                  A plain array/list is also accepted for a
                                  single, unlabeled curve.
        """
        import matplotlib.pyplot as plt

        if not isinstance(p, dict):
            p = {"Survival probability": p}

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        # self.tenors already starts at 0, aligned with p (which includes
        # the t=0 survival probability of 1.0).
        boundaries = np.arange(len(next(iter(p.values()))))

        for i, (name, prob) in enumerate(p.items()):
            color = PALETTE[i % len(PALETTE)]
            ax.plot(boundaries, np.asarray(prob) * 100, marker="o", markersize=4,
                    linewidth=1.5, label=name, color=color)

        ax.set_xlabel("Tenor (years)")
        ax.set_ylabel("Survival probability (%)")
        ax.set_title("Survival probability curves", loc="left", fontsize=14,
                     color=NEUTRAL_COLOR)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(p) > 1:
            ax.legend(loc="best", frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax

def plot_fair_basket_spreads(fair_spread, ax=None, show=True):
        """Plot fair basket spreads (in bps) as a line chart against
        k-th-to-default order.

        fair_spread : mapping of kth_to_def (int) -> fair basket spread
                      (decimal, e.g. 0.0464 for 464 bps), as produced by
                      `CDS.fair_basket_spread`, for a single scenario; or a
                      mapping of scenario name -> that per-kth_to_def
                      mapping (e.g. "Base" vs. stressed scenarios), to
                      overlay several scenarios on the same axes.
        """
        import matplotlib.pyplot as plt

        is_multi_scenario = any(isinstance(v, dict) for v in fair_spread.values())
        scenarios = fair_spread if is_multi_scenario else {"Fair basket spread": fair_spread}

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        all_orders = set()
        for i, (scenario_name, spreads) in enumerate(scenarios.items()):
            orders = list(spreads.keys())
            all_orders.update(orders)
            spreads_bps = [spreads[k] * 10**4 for k in orders]
            ax.plot(orders, spreads_bps, marker="o", markersize=4, linewidth=1.5,
                    label=scenario_name, color=PALETTE[i % len(PALETTE)])

        ax.set_xlabel("k-th to default")
        ax.set_ylabel("Fair basket spread (bps)")
        ax.set_title("Fair Basket Spread by Default Order", loc="left", fontsize=14,
                     color=NEUTRAL_COLOR)
        ax.set_xticks(sorted(all_orders))
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if is_multi_scenario:
            ax.legend(loc="best", frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax

def plot_mtm_curve(mtm_curve, protection_buyer=True, ax=None, show=True):
        """Plot the mark-to-market profile (one line per k-th-to-default
        order) against time.

        mtm_curve : mapping of (kth_to_def, t) -> MtM, as produced by
                    `CDS.mtm` for every k-th-to-default order and every
                    arrear `t` (e.g. `base["mtm_curve"]` from `price_basket`).
        protection_buyer : only used for the y-axis label, to indicate
                    which side of the trade the plotted MtM is seen from.
        """
        import matplotlib.pyplot as plt

        orders = sorted({k for k, _ in mtm_curve})

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        for i, kth_to_def in enumerate(orders):
            points = sorted((t, mtm) for (k, t), mtm in mtm_curve.items() if k == kth_to_def)
            times = [t for t, _ in points]
            values = [mtm * 10**4 for _, mtm in points]
            ax.plot(times, values, marker="o", markersize=4, linewidth=1.5,
                    label=f"{kth_to_def}-th to default", color=PALETTE[i % len(PALETTE)])

        ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.8)
        ax.set_xlabel("Time (years)")
        side = "protection buyer" if protection_buyer else "protection seller"
        ax.set_ylabel(f"MtM, {side} (bps of notional)")
        ax.set_title("Mark-to-Market Profile by k-th to Default", loc="left", fontsize=14,
                     color=NEUTRAL_COLOR)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(orders) > 1:
            ax.legend(loc="best", frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax

def plot_epe_profiles(epe_profiles, cds_tenors, ax=None, show=True):
        """Plot the expected positive exposure (EPE) profile -- one line per
        k-th-to-default order -- against time.

        epe_profiles : mapping of kth_to_def -> array (len(cds_tenors),) of
                    expected positive exposure, as produced by
                    `cva.CVA.epe_profiles`.
        cds_tenors : arrear grid (years), from 0, shared across all profiles.
        """
        import matplotlib.pyplot as plt

        orders = sorted(epe_profiles.keys())

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        for i, kth_to_def in enumerate(orders):
            values = np.asarray(epe_profiles[kth_to_def]) * 10**4
            ax.plot(cds_tenors, values, marker="o", markersize=4, linewidth=1.5,
                    label=f"{kth_to_def}-th to default", color=PALETTE[i % len(PALETTE)])

        ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.8)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel("EPE (bps of notional)")
        ax.set_title("Expected Positive Exposure Profile by k-th to Default", loc="left", fontsize=14,
                     color=NEUTRAL_COLOR)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(orders) > 1:
            ax.legend(loc="best", frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax

def plot_hazard_rate_paths(hazard_paths, t_grid, mu=None, show=True):
    """Plot simulated mean-reverting hazard-rate paths (project extension),
    one subplot per name, each overlaying every simulated path.

    Args:
        hazard_paths (dict): name -> array (n_paths, len(t_grid)) of
            simulated hazard-rate paths, as produced by
            `pipeline.simulate_hazard_rate_mtm_paths`.
        t_grid (array-like): simulation time grid (years), shared across names.
        mu (dict): optional name -> long-run mean hazard rate, plotted as a
            dashed horizontal reference line per subplot.
        show (bool): whether to call plt.show() after building the grid.

    Returns:
        matplotlib.figure.Figure: the figure containing the grid of subplots.
    """
    import matplotlib.pyplot as plt

    names = list(hazard_paths.keys())
    num_columns = min(3, len(names))
    num_rows = (len(names) + num_columns - 1) // num_columns
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(5 * num_columns, 4 * num_rows), squeeze=False)
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        paths = np.asarray(hazard_paths[name]) * 100
        for path in paths:
            ax.plot(t_grid, path, color=PALETTE[i % len(PALETTE)], linewidth=0.7, alpha=0.3)
        if mu is not None:
            ax.axhline(mu[name] * 100, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.2,
                       label="Long-run mean (mu)")
            ax.legend(loc="best", frameon=False)
        ax.set_title(name, loc="left", fontsize=12, color=NEUTRAL_COLOR)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel("Hazard rate (%)")
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(names), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Simulated Mean-Reverting Hazard Rate Paths by Name")
    plt.tight_layout()
    if show:
        plt.show()
        plt.close(fig)

    return fig

def plot_mtm_paths(mtm_paths, cds_tenors, protection_buyer=True, show=True):
    """Plot simulated basket-CDS MtM paths (project extension), one subplot
    per k-th-to-default order, each overlaying every simulated hazard-rate
    scenario's MtM term structure.

    Args:
        mtm_paths (dict): kth_to_def -> array (n_paths, len(cds_tenors)) of
            simulated MtM paths, as produced by
            `pipeline.simulate_hazard_rate_mtm_paths`.
        cds_tenors (array-like): arrear grid (years), from 0, shared across
            all MtM paths.
        protection_buyer (bool): only used for the y-axis label, to indicate
            which side of the trade the plotted MtM is seen from.
        show (bool): whether to call plt.show() after building the grid.

    Returns:
        matplotlib.figure.Figure: the figure containing the grid of subplots.
    """
    import matplotlib.pyplot as plt

    orders = sorted(mtm_paths.keys())
    num_columns = min(3, len(orders))
    num_rows = (len(orders) + num_columns - 1) // num_columns
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(5 * num_columns, 4 * num_rows), squeeze=False)
    axes = axes.flatten()

    side = "protection buyer" if protection_buyer else "protection seller"
    for i, kth_to_def in enumerate(orders):
        ax = axes[i]
        paths = np.asarray(mtm_paths[kth_to_def]) * 10**4
        for path in paths:
            ax.plot(cds_tenors, path, color=PALETTE[i % len(PALETTE)], linewidth=0.7, alpha=0.3)
        ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.8)
        ax.set_title(f"{kth_to_def}-th to default", loc="left", fontsize=12, color=NEUTRAL_COLOR)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(f"MtM, {side} (bps of notional)")
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(orders), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Simulated MtM Paths by k-th to Default (Stochastic Hazard Rate)")
    plt.tight_layout()
    if show:
        plt.show()
        plt.close(fig)

    return fig

def plot_lines(df, title=None, xTitle=None, yTitle=None, secondary_y=None, secondary_y_title=None,
                ax=None, show=True):

        import matplotlib.pyplot as plt

        # Plotly's default qualitative palette, for a similar look to plotly charts.
        palette = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
                "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
        NEUTRAL_COLOR = "#2a3f5f"

        secondary_y_cols = [secondary_y] if isinstance(secondary_y, str) else (secondary_y or [])
        column_colors = {column: palette[i % len(palette)] for i, column in enumerate(df.columns)}
        primary_columns = [c for c in df.columns if c not in secondary_y_cols]

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 5))

        secondary_ax = ax.twinx() if secondary_y_cols else None

        lines = []
        for column in df.columns:
            is_secondary = column in secondary_y_cols
            target_ax = secondary_ax if is_secondary else ax
            line, = target_ax.plot(df.index, df[column], label=column, color=column_colors[column],
                                    marker="o", markersize=4, linewidth=1.5,
                                    linestyle="--" if is_secondary else "-")
            lines.append(line)

        # Only color-code an axis to a single line's color when it's the only
        # line on that axis; otherwise keep it neutral, since no one color applies.
        primary_color = column_colors[primary_columns[0]] if len(primary_columns) == 1 else NEUTRAL_COLOR
        secondary_color = (column_colors[secondary_y_cols[0]] if len(secondary_y_cols) == 1
                        else NEUTRAL_COLOR)

        ax.set_xlabel(xTitle)
        ax.set_ylabel(yTitle, color=primary_color)
        ax.tick_params(axis="y", colors=primary_color)
        ax.spines["left"].set_color(primary_color)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if secondary_ax:
            secondary_ax.set_ylabel(secondary_y_title, color=secondary_color)
            secondary_ax.tick_params(axis="y", colors=secondary_color)
            secondary_ax.spines["right"].set_color(secondary_color)
            secondary_ax.spines["top"].set_visible(False)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)

        if secondary_ax is not None:
            secondary_ax.set_ylabel(secondary_y_title, color=secondary_color)
            secondary_ax.tick_params(axis="y", colors=secondary_color)
            secondary_ax.spines["right"].set_color(secondary_color)
            secondary_ax.spines["top"].set_visible(False)
            secondary_ax.spines["left"].set_visible(False)
            secondary_ax.grid(False)

        ax.set_title(title, loc="left", fontsize=14, color=NEUTRAL_COLOR)
        ax.legend(lines, [line.get_label() for line in lines], loc="lower right",
                bbox_to_anchor=(1.0, 1.02), ncol=len(lines), frameon=False)

        if show:
            plt.tight_layout()
            plt.show()
            plt.close(ax.get_figure())

        return ax
