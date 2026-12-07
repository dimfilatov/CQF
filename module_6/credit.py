import pandas
import numpy as np
from scipy.optimize import brentq

class CDS:
    dt = 0.01
    def __init__(self, r, lgd, tenors, h=None, cds_spread=None):
        self.r = r
        self.h = h
        self.cds_spread = cds_spread
        self.lgd = lgd
        self.tenors = tenors
        self.T = self.tenors[0] if len(self.tenors) == 1 else self.tenors[-1]
        # Include T itself in the grid (np.arange(0, T, dt) would exclude it),
        # so legs/annuities can be evaluated at the final tenor too.
        n_steps = int(round(self.T / self.dt))
        self.extended_tenors = np.linspace(0, self.T, n_steps + 1)

    def credit_spread_from_hr(self, h):
        return h * self.lgd

    def bootstrap_hazard_rate_from_cds_spread(self, method):
        if method == "triangular":
            return self.cds_spread / self.lgd
        elif method == "piecewise_constant":
            return self.piecewise_constant_hazard_rate()

    def piecewise_constant_hazard_rate(self):
        """Bootstrap a piecewise-constant hazard rate curve from the market
        CDS term structure (self.tenors / self.cds_spread), matching each
        tenor's par spread in turn while keeping previously bootstrapped
        segments fixed. Requires self.r (flat interest rate) to be set,
        i.e. this is intended to be called on a Pricer instance.

        For each tenor T_i, the bootstrapped hazard rate h_i (constant over
        the segment (T_{i-1}, T_i], with T_0 = 0) is the root of the par
        CDS spread equation:

            s_i * sum_{j=1}^{i} S(T_{j-1}) * e^{-r*T_{j-1}}
                        * (1 - e^{-(r+h_j)*(T_j-T_{j-1})}) / (r+h_j)
          =
            LGD * sum_{j=1}^{i} S(T_{j-1}) * e^{-r*T_{j-1}} * h_j
                        * (1 - e^{-(r+h_j)*(T_j-T_{j-1})}) / (r+h_j)

        where s_i is the market spread at T_i, r is the flat interest rate,
        LGD is the loss given default, and S(T_{j-1}) = exp(-sum_{k<j} h_k *
        (T_k - T_{k-1})) is the survival probability to the start of segment
        j. The left-hand side is the (risky) annuity leg; the right-hand
        side is the protection leg. h_1,...,h_{i-1} are already known from
        previous bootstrap steps (via `annuity`/`protection`/
        `discounted_survival` below), so only h_i is solved for at each
        step.
        """

        hazard_rates = np.zeros(len(self.tenors))
        prev_tenor = 0.0
        discounted_survival = 1.0  # S(T_{i-1}) * exp(-r * T_{i-1})
        annuity = 0.0
        protection = 0.0

        for i, tenor in enumerate(self.tenors):
            dt = tenor - prev_tenor
            spread = self.cds_spread[i]

            def objective(h, dt=dt, spread=spread, discounted_survival=discounted_survival,
                          annuity=annuity, protection=protection):
                k = self.r + h
                factor = (1 - np.exp(-k * dt)) / k
                segment_annuity = annuity + discounted_survival * factor
                segment_protection = protection + discounted_survival * h * factor
                return spread * segment_annuity - self.lgd * segment_protection

            h = brentq(objective, 1e-8, 10.0)

            k = self.r + h
            factor = (1 - np.exp(-k * dt)) / k
            annuity += discounted_survival * factor
            protection += discounted_survival * h * factor
            discounted_survival *= np.exp(-(self.r + h) * dt)

            hazard_rates[i] = h
            prev_tenor = tenor

        return hazard_rates

    def time_grid_for_tenor(self, tenor):
        return np.arange(0, tenor, 0.01)

    def sp(self):
        if self.h is not None:
            self.sp = np.exp(- self.h * self.extended_tenors)
        else:
            hr = self.bootstrap_hazard_rate_from_cds_spread(method="piecewise_constant")
            print("bootstrapped hazard rates:", hr)
            # Each hazard rate applies over its own segment; repeat it once per
            # grid step within that segment (length = len(extended_tenors) - 1).
            segment_lengths = np.diff(self.tenors, prepend=0.0)
            steps_per_segment = np.round(segment_lengths / self.dt).astype(int)
            self.hr = np.repeat(hr, steps_per_segment)
            # Survival is exp(-cumulative hazard), where the cumulative hazard
            # integrates each segment's own rate over its own time span, not
            # the current segment's rate over the whole elapsed time.
            cumulative_hazard = np.concatenate(([0.0], np.cumsum(self.hr * self.dt)))
            self.sp = np.exp(-cumulative_hazard)
    
    def pd(self):
        self.pd = self.sp[:-1] - self.sp[1:]
    
    def df(self):
        self.df = np.exp(-self.r * self.extended_tenors)

    def numerical_default_leg(self):
        if len(self.tenors) == 1:
            return self.lgd * np.sum(self.pd * self.df[1:])
        else:
            default_leg = {}
            for tenor in self.tenors:
                idx = int(round(tenor / self.dt))
                default_leg[tenor] = self.lgd * np.sum(self.pd[:idx] * self.df[1:idx + 1])
            return pandas.DataFrame(default_leg, index=[0])

    def theoretical_default_leg(self):
        if len(self.tenors) == 1:
            if self.cds_spread is not None:
                self.h = self.bootstrap_hazard_rate_from_cds_spread(method="triangular")

            return self.h/(self.r + self.h) * self.lgd * (1 - np.exp(-(self.r + self.h) * self.T))
        else:
            hazard_rates = self.bootstrap_hazard_rate_from_cds_spread(method="piecewise_constant")
            default_leg = {}
            prev_tenor = 0.0
            discounted_survival = 1.0  # S(T_{i-1}) * exp(-r * T_{i-1})
            protection = 0.0
            for tenor, h in zip(self.tenors, hazard_rates):
                dt = tenor - prev_tenor
                k = self.r + h
                factor = (1 - np.exp(-k * dt)) / k
                protection += discounted_survival * h * factor
                discounted_survival *= np.exp(-(self.r + h) * dt)
                default_leg[tenor] = self.lgd * protection
                prev_tenor = tenor
            return pandas.DataFrame(default_leg, index=[0])

    def numerical_annuity(self):
        if len(self.tenors) == 1:
            return np.sum(self.sp[1:] * self.df[1:]) * self.dt
        else:
            annuity = {}
            for tenor in self.tenors:
                idx = int(round(tenor / self.dt))
                annuity[tenor] = np.sum(self.sp[1:idx + 1] * self.df[1:idx + 1]) * self.dt
            return pandas.DataFrame(annuity, index=[0])

    def theoretical_annuity(self):
        if len(self.tenors) == 1:
            if self.cds_spread is not None:
                self.h = self.bootstrap_hazard_rate_from_cds_spread(method="triangular")
            return (1 - np.exp(-(self.r + self.h) * self.T)) / (self.r + self.h)
        else:
            hazard_rates = self.bootstrap_hazard_rate_from_cds_spread(method="piecewise_constant")
            annuity = {}
            prev_tenor = 0.0
            discounted_survival = 1.0  # S(T_{i-1}) * exp(-r * T_{i-1})
            cumulative_annuity = 0.0
            for tenor, h in zip(self.tenors, hazard_rates):
                dt = tenor - prev_tenor
                k = self.r + h
                factor = (1 - np.exp(-k * dt)) / k
                cumulative_annuity += discounted_survival * factor
                discounted_survival *= np.exp(-(self.r + h) * dt)
                annuity[tenor] = cumulative_annuity
                prev_tenor = tenor
            return pandas.DataFrame(annuity, index=[0])

    def theoretical_spread(self):
        default_leg = self.theoretical_default_leg()
        annuity = self.theoretical_annuity()
        if len(self.tenors) == 1:
            return default_leg / annuity
        return pandas.DataFrame({tenor: default_leg[tenor] / annuity[tenor] for tenor in self.tenors}, index=[0])

    def implied_cds_index_spread(self):
        premium_leg = sum(cds_pricer.theoretical_annuity() * self.cds_spread)
        self.cds_spread = self.cds_spread.mean()
        converged = False
        eps = 1e-2
        while not converged:
            implied_premium_leg = self.cds_spread * self.theoretical_annuity() * 125
            ratio = premium_leg / implied_premium_leg
            self.cds_spread = self.cds_spread * ratio
            converged = abs(ratio - 1) < eps
        self.implied_hr = self.cds_spread / self.lgd
        return self.cds_spread, self.implied_hr

    @staticmethod
    def hr_from_pd(pd, T):
        return -np.log(1 - pd) / T

    def plot_hazard_rate_curve(self, hazard_rates=None, ax=None, show=True):
        """Plot a piecewise-constant hazard rate curve as a step function.

        hazard_rates : array aligned with self.tenors, where hazard_rates[i]
                       applies to the segment between tenors[i-1] (or 0 for
                       the first segment) and tenors[i]. Defaults to
                       self.piecewise_constant_hazard_rate().
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        # Draw each hazard_rates[i] as a flat segment over (tenors[i-1], tenors[i]];
        # the duplicated last value is only there to match step()'s x/y length
        # requirement and is never actually rendered.
        boundaries = np.concatenate(([0.0], self.tenors))
        step_values = np.append(hazard_rates, hazard_rates[-1]) * 100

        ax.step(boundaries, step_values, where="post", marker="o", markersize=3)
        ax.set_xlabel("Tenor (years)")
        ax.set_ylabel("Hazard rate (%)")
        ax.set_title("Piecewise-constant hazard rate curve")

        if show:
            plt.tight_layout()
            plt.show()

        return ax


if __name__ == "__main__":

    # example when hazard rate is known and we want to compute the CDS legs and spread
    h = 0.05
    r = 0.1
    lgd = 0.6
    tenors = np.array([1])
    pd = 0.1
    cds_pricer = CDS(r=r, lgd=lgd, tenors=tenors, h=h)
    cds_pricer.sp()
    cds_pricer.pd()
    cds_pricer.df()
    print("numerical default leg:" , cds_pricer.numerical_default_leg())
    print("theoretical default leg:" , cds_pricer.theoretical_default_leg())
    print("numerical annuity:" , cds_pricer.numerical_annuity())
    print("theoretical annuity:" , cds_pricer.theoretical_annuity())
    print("theoretical spread:" , cds_pricer.theoretical_spread())

    # example when market CDS spreads are known and we want to infer the hazard rates, premium and default leg
    r = 0.03
    lgd = 0.6
    tenors = np.array([0.5, 1, 2, 3, 4, 5, 7, 10])
    cds_spread = np.array([3.20, 1.80, 1.25, 1.00, 0.85, 0.75, 0.65, 0.60]) / 100

    cds_pricer = CDS(r=r, lgd=lgd, tenors=tenors, cds_spread=cds_spread)
    cds_pricer.sp()
    cds_pricer.pd()
    cds_pricer.df()
    print("numerical default leg:" , cds_pricer.numerical_default_leg())
    print("theoretical default leg:" , cds_pricer.theoretical_default_leg())
    print("numerical annuity:" , cds_pricer.numerical_annuity())
    print("theoretical annuity:" , cds_pricer.theoretical_annuity())
    pwc_hr = cds_pricer.bootstrap_hazard_rate_from_cds_spread(method="piecewise_constant")
    
    print("Piecewise-constant hazard rates (%):", np.round(pwc_hr * 100, 3))
    cds_pricer.plot_hazard_rate_curve(pwc_hr)

    # CDS index
    r = 0.03
    tenors = np.array([5])
    lgd = 0.6
    cds_spreads = pandas.read_csv("data/spreads.csv")["spread"].values / 100
    cds_pricer = CDS(r=r, lgd=lgd, tenors=tenors, cds_spread=cds_spreads)
    print("theoretical default leg:" , sum(cds_pricer.theoretical_default_leg()))
    print("theoretical annuity:" , sum(cds_pricer.theoretical_annuity() * cds_spreads))

    implied_cds_index_spread, implied_hr = cds_pricer.implied_cds_index_spread()
    print("Implied CDS index spread:", implied_cds_index_spread)
    print("Implied hazard rate:", implied_hr)



