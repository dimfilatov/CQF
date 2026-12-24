import numpy as np
from scipy.special import ndtr, stdtr
class SimulationEngine:
    def __init__(self, n, chol, seed, nu=None):
        self.n = n
        self.chol = chol
        self.nu = nu
        self.rng = np.random.default_rng(seed)

    def correlated_normal_variates(self):
        """generate correlated normal variates via triangular cholesky matrix 

        Returns:
            np.ndarray: correlated normal variates of shape (n, d)
        """
        d = self.chol.shape[0]
        z = self.rng.standard_normal((self.n, d))
        z_corr = z @ self.chol.T
        return z_corr

    def gaussian_copula_marginal_uniform_variates(self):
        """generate marginal uniform variates via Gaussian copula

        Returns:
            np.ndarray: uniform variates of shape (n, d)
        """

        return ndtr(self.correlated_normal_variates())

    def chi2_variates(self):
        """generate shared chi-squared variates to create tail-dependence

        Returns:
            np.ndarray: chi-squared variates of shape (n,)
        """

        return self.rng.chisquare(self.nu, self.n)

    def t_variates(self):
        """generate correlated t-variates via correlated gaussian variates and shared chi-square variates

        Returns:
            np.ndarray: correlated t variates of shape (n, d)
        """

        z = self.correlated_normal_variates()
        chi2 = self.chi2_variates()[:, None]
        t = z / np.sqrt(chi2 / self.nu)
        return t

    def t_copula_marginal_uniform_variates(self):
        """generate marginal uniform variates via t-copula

        Returns:
            np.ndarray: uniform variates of shape (n, d)
        """
        return stdtr(self.nu, self.t_variates())

    def simulate_ttd(self, marginal_uniform_variates, cum_hazard, tenors):

        H = cum_hazard
        u = marginal_uniform_variates
        time_delta = np.diff(tenors, prepend=0)
        H_prev = np.concatenate(([0.0], H[:-1]))   # H(t_{m-1})
        t_prev = np.concatenate(([0.0], tenors[:-1]))  # t_{m-1}
        P_prev = np.exp(-H_prev)   # survival probability at each t_{m-1}
        PD = 1 - np.exp(-H)                        # cumulative PD at each t_m

        # Identify the year of default: first m with PD_{m-1} <= u <= PD_m.
        m = np.searchsorted(PD, u, side="left")

        default_time = np.full_like(u, np.inf)
        survives_all = m == len(tenors)
        in_horizon = ~survives_all

        m_idx = m[in_horizon]
        # Local (piecewise-constant) hazard rate within bucket m, i.e. the
        # per-period rate implied by the cumulative hazard increment over
        # that bucket -- not the cumulative hazard H(t_m) itself.
        local_hazard_rate = (H[m_idx] - H_prev[m_idx]) / time_delta[m_idx]
        delta_t = -(1.0 / local_hazard_rate) * np.log((1 - u[in_horizon])/P_prev[m_idx])
        default_time[in_horizon] = t_prev[m_idx] + delta_t
        return default_time

    @staticmethod
    def default(default_time, tenors, t2d_floor):
        """Indicate, for every simulated path and every arrear (tenor),
        whether default has occurred by that tenor. Fully vectorized via
        broadcasting (no explicit loop over paths or arrears).

        Args:
            default_time (np.ndarray): simulated default times, shape (n,)
            tenors (np.ndarray): arrear boundaries, shape (m,)

        Returns:
            np.ndarray: boolean matrix of shape (n, m); element [i, j] is
                True when path i has defaulted by tenors[j].
        """
        default_time = np.maximum(default_time, t2d_floor)
        return np.asarray(default_time)[:, None] < np.asarray(tenors)[None, :]
    
    @staticmethod
    def cumulative_default_count(default):
        total = sum(default.values())          # element-wise sum across keys
        cum_default = np.cumsum(total, axis=1)
        return cum_default

    @staticmethod
    def default_frequency(default):
        """Simulated default frequency per arrear, averaged across simulated
        paths (vectorized reduction along the simulation axis).

        Args:
            default (np.ndarray): boolean default indicator of shape (n,)
                for a single arrear or (n, m) for multiple arrears.

        Returns:
            np.ndarray or float: default frequency per arrear (shape (m,) if
                `default` is 2-D), or a single frequency if `default` is 1-D.
        """
        return np.mean(default, axis=0)
