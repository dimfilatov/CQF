import numpy as np
import pandas
from credit import plot_lines

class Curves:
    def __init__(self, tenors, RR, discountfactor=None, cds_spread=None):
        self.tenors = tenors
        self.discountfactor = discountfactor
        self.cds_spread = cds_spread
        self.RR = RR
        self.LGD = 1 - RR

    def time_delta(self):
        self.time_delta = np.diff(self.tenors, prepend=0)

    def num_periods(self):
        return len(self.tenors)

    def survival_probability(self):
        p = [1.0]
        periods = self.num_periods()
        for N in range(1, periods):
            s_N = self.cds_spread[N]
            dt_N = self.time_delta[N]
            recursive_term = 0 
            for n in range(1, N):
                recursive_term += self.discountfactor[n] * (self.LGD * p[n-1] - (self.LGD + self.time_delta[n] * s_N) * p[n] )
            p_N = p[N-1] * self.LGD/(self.LGD + dt_N * s_N) + recursive_term/(self.discountfactor[N]*(self.LGD + dt_N * s_N))
            p.append(float(p_N))
            print(p)
        return p

    @staticmethod
    def default_probability(p):
        return [1 - p_i for p_i in p]

    def hazard_rate(self, p):
        return -np.log(np.array(p[1:])/np.array(p[:-1]))/self.time_delta[1:]

    def fair_spread(self, p):
        periods = self.num_periods()
        s = []
        for N in range(1, periods):
            num = 0
            den = 0
            for n in range(1, N + 1):
                num += self.discountfactor[n] * (p[n-1] - p[n]) * self.LGD
                den += self.discountfactor[n] * self.time_delta[n] * p[n]
            s_N = num/den
            s.append(float(s_N))
        return s

    def plot_fair_spread(self, s, ax=None, show=True):
        """Plot the fair (repriced) CDS spreads from `fair_spread()` against
        maturity, in bps, with each point's value labeled above the marker.

        `s` is the list returned by `fair_spread()`, aligned with
        `self.tenors[1:]` (one fair spread per bootstrapped maturity).
        """
        import matplotlib.pyplot as plt

        maturities = self.tenors[1:]
        spreads_bps = np.asarray(s) * 10**4

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        ax.plot(maturities, spreads_bps, color="darkkhaki", marker="o", markersize=5, linewidth=2)
        for x, y in zip(maturities, spreads_bps):
            ax.annotate(f"{y:g}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")

        ax.set_xlabel("CDS Maturity")
        ax.set_ylabel("CDS Spreads (bps)")
        ax.set_title("CDS Spreads as repriced", loc="left", fontsize=14, color="#2a3f5f")
        ax.set_xticks(maturities)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if show:
            plt.tight_layout()
            plt.show()

        return ax

if __name__ == "__main__":
    # example when market CDS spreads are known, short-term rate structure is given and we want to bootstrap hazard rates
    tenors = np.arange(6)
    RR = 0.4
    discountfactor = [0, 0.97, 0.94, 0.92, 0.89, 0.86]
    cds_spread = [0, 50, 77, 94, 109.5, 125]
    cds_spread = [s/10**4 for s in cds_spread]
    curves = Curves(tenors, RR, discountfactor, cds_spread)
    curves.time_delta()
    print("Time Deltas:", curves.time_delta)
    p = curves.survival_probability()
    pd = curves.default_probability(p)
    h = curves.hazard_rate(p)
    print("Survival Probabilities:", p)
    print("Default Probabilities:", pd)
    print("Hazard Rates:", h)

    s = curves.fair_spread(p)
    print("Fair spreads (bps):", [round(x * 10**4, 4) for x in s])
    curves.plot_fair_spread(s)

    # plot CDS spread and survival probability together, dual-axis
    spread_and_survival = pandas.DataFrame(
        {"CDS Spread": np.array(cds_spread) * 10**4, "Survival Probability": np.array(p) * 100},
        index=tenors,
    )
    plot_lines(spread_and_survival,
               title="Credit Spread and Survival Curves",
               xTitle="Maturity",
               yTitle="CDS Spread (bps)",
               secondary_y="Survival Probability",
               secondary_y_title="Survival Probability (%)")
