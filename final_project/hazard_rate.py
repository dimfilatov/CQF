import numpy as np


class HazardRate:
    """Mean-reverting (CIR, Cox-Ingersoll-Ross) hazard-rate model used in
    the project extension to simulate each name's hazard rate forward in
    time:

        d(lambda_t) = theta * (mu - lambda_t) dt + sigma * sqrt(lambda_t) dW_t

    `mu` is the name-specific long-run mean hazard rate (Part 1's
    bootstrap-implied, time-averaged hazard rate), while `theta` (speed of
    mean reversion) and `sigma` (instantaneous volatility) are shared
    across names via config.cfg. Scaling the diffusion by sqrt(lambda_t),
    rather than using a flat (name-independent) volatility, keeps paths
    proportionally well-behaved across names whose mu differs a lot (e.g.
    a high-mu name here isn't visibly tighter/more converged than a
    low-mu one purely because the same absolute vol is a much smaller
    fraction of its mean) and all but guarantees non-negativity (Feller
    condition 2*theta*mu >= sigma**2) without relying on the floor below.
    """

    def __init__(self, lam_0, mu, theta, sigma, seed):
        self.lam_0 = lam_0
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def simulate_hazard_rate(self, T, N, dt):
        """Simulate N Euler-Maruyama paths of the hazard-rate SDE.

        Args:
            T (float): simulation horizon (years).
            N (int): number of simulated paths.
            dt (float): time step (years).

        Returns:
            np.ndarray: simulated hazard-rate paths, shape (N, K + 1), with K = round(T / dt).
        """
        sqrt_dt = np.sqrt(dt)
        K = int(round(T / dt))

        paths = np.empty((N, K + 1))
        paths[:, 0] = self.lam_0

        # Vectorized across paths (axis 0); only the K time steps are looped.
        Z = self.rng.standard_normal((N, K))
        for i in range(K):
            lam = paths[:, i]
            drift = self.theta * (self.mu - lam) * dt
            diffusion = self.sigma * np.sqrt(lam) * Z[:, i] * sqrt_dt
            paths[:, i + 1] = np.maximum(lam + drift + diffusion, 0.0)

        return paths

    def cumulative_hazard(self, dt, paths, t):
        """Cumulative hazard up to time `t`, read off the simulation grid
        via a boolean time mask. This lets the SDE be simulated on a finer
        grid (e.g. weekly, `dt` in config.cfg) than the quarterly CDS
        arrear grid, while still reading off the cumulative hazard exactly
        at each arrear tenor `t`.

        Args:
            dt (float): time step (years), as used in `simulate_hazard_rate`.
            paths (np.ndarray): simulated hazard-rate paths, shape (N, K + 1).
            t (float): tenor (years) at which to read off the cumulative hazard.

        Returns:
            np.ndarray: cumulative hazard up to `t` (zero beyond it), shape
                (N, K + 1); the value at time `t` is at column
                `round(t / dt)`.
        """
        mask = np.zeros_like(paths, dtype=bool)
        # find the index corresponding to the given time t
        idx = int(round(t / dt))
        mask[:, :idx + 1] = True

        cumulative_paths = np.cumsum(paths * mask * dt, axis=1)
        return cumulative_paths
