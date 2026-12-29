import numpy as np


class CVA:
    """Credit Valuation Adjustment for the simulated kth-to-default basket
    trade, against a single counterparty:

        CVA_k = LGD_cty * sum_t EE_k(t) * PD_cty(t_prev, t) * D(t)

    `EE_k(t)` is the trade's own simulated expected positive exposure --
    from `mtm_paths[k]` (Part 3's hazard-rate-path MtM simulation,
    `pipeline.simulate_mtm_paths`) -- while `PD_cty`/`LGD_cty` are the
    counterparty's own (deterministic, Part 1 bootstrap-implied) marginal
    default probability and loss-given-default. The counterparty is a
    distinct credit entity from the basket reference names, whose own
    default risk already drives the exposure simulation itself.
    """

    def __init__(self, mtm_paths, cty_recovery, discount_curve, total_notional=1.0):
        self.mtm_paths = mtm_paths
        self.lgd = 1 - cty_recovery
        self.discount_curve = discount_curve
        self.total_notional = total_notional

    def epe(self, kth_to_def):
        """Expected (simulated) positive exposure at every arrear, for one
        kth-to-default order.

        Args:
            kth_to_def (int): basket order whose simulated MtM paths
                (`mtm_paths[kth_to_def]`, shape (n_paths, len(cds_tenors)))
                to use.

        Returns:
            np.ndarray: expected positive exposure, shape (len(cds_tenors),).
        """
        positive_mtm = np.maximum(self.mtm_paths[kth_to_def], 0)
        return np.mean(positive_mtm, axis=0)

    def epe_profiles(self):
        """Expected positive exposure (EPE) profile for every k-th-to-default
        order, e.g. for plotting with `utils.plot_epe_profiles`.

        Returns:
            dict: kth_to_def -> array (len(cds_tenors),) of expected
                positive exposure at every arrear.
        """
        return {kth_to_def: self.epe(kth_to_def) for kth_to_def in self.mtm_paths}

    @staticmethod
    def marginal_pd(sp):
        """Counterparty marginal default probability per arrear,
        PD(t_{n-1}, t_n) = p(t_{n-1}) - p(t_n), from its own (decreasing)
        bootstrapped survival probability curve.
        """
        return -np.diff(sp)

    def cva(self, sp):
        """CVA per kth-to-default order, against the counterparty whose
        bootstrapped survival probability curve is `sp`
        (e.g. `survival_probabilities[config.cty]` from
        `pipeline.bootstrap_credit_curves`).

        Args:
            sp (array-like): counterparty survival
                probability, aligned with `cds_tenors` (length
                len(cds_tenors), starting at p(0) = 1.0).

        Returns:
            dict: kth_to_def -> CVA (float).
        """
        marginal_pd = self.marginal_pd(sp)
        discount_factors = self.discount_curve[1:]  # align with marginal_pd
        return {
            kth_to_def: float(np.sum(self.epe(kth_to_def)[1:] * marginal_pd * self.lgd * discount_factors))
            for kth_to_def in self.mtm_paths
        }

    def cva_bps(self, sp):
        """CVA per kth-to-default order (see `cva`), expressed in basis
        points of the basket's total notional (`self.total_notional`)
        rather than currency/notional-fraction units.

        Returns:
            dict: kth_to_def -> CVA (float, bps of total notional).
        """
        return {k: v / self.total_notional * 10**4 for k, v in self.cva(sp).items()}