from typing import Tuple
import numpy as np
import pandas as pd
from quantmod.timeseries import dailyReturn
import yfinance as yf
from IPython.display import display
import math
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from scipy.stats import norm
from scipy.special import gammaln, ndtri
from sklearn.preprocessing import QuantileTransformer

class DataEngineering:

    def __init__(
        self,
        start_date: str,
        end_date: str,
        close_price: str,
        volume: str,
        window: int,
    ) -> None:
        self.start_date = start_date
        self.end_date = end_date
        self.close_price = close_price
        self.volume = volume
        self.window = window
        self.returns = pd.DataFrame()

    def load_data(self, yahoo_symbol) -> pd.DataFrame:

        print(f"loading historical data for: {yahoo_symbol}")
        downloaded = yf.download(
            tickers = yahoo_symbol,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=False,
            progress=False,
            multi_level_index=False,
        )

        downloaded.columns = [str(column).lower() for column in downloaded.columns]

        self.downloaded_row_count = len(downloaded)
        self.data = downloaded.loc[:, [self.close_price, self.volume]].copy()
        self.data.index = pd.to_datetime(self.data.index)
        self.data = self.data.sort_index()
        self.original_feature_columns = list(self.data.columns)

        self.clean_data()

    def clean_data(self) -> None:
        """Clean rows in price data with zero trading volume
        """

        self.rows_removed_for_zero_volume = int((self.data[self.volume] == 0).sum())
        self.data = self.data[self.data[self.volume] != 0]

    def create_returns(self, symbol: str) -> None:
        """Compute return for the given name and concatenate with other names

        Args:
            symbol (str): yahoo ticker or name

        Returns:
            None: this method updates the internal returns DataFrame with the computed returns for the given symbol
        """

        self.data["RET"] = dailyReturn(self.data[self.close_price])

        self.data[f"RET{self.window}"] = self.data[f"RET"].rolling(self.window).sum()

        self.data.drop([self.close_price, self.volume], axis=1, inplace=True)

        self.missing_values_before_drop = self.data.isna().sum()
        self.rows_before_missing_value_drop = len(self.data)
        self.data = self.data.dropna()
        self.rows_removed_for_missing_values = (
            self.rows_before_missing_value_drop - len(self.data)
        )
        self.data.drop(["RET"], axis=1, inplace=True)
        self.data.rename(columns={f"RET{self.window}": f"R_{symbol}"}, inplace=True)
        # keep one non-overlapping observation per week (last trading day)
        self.data = self.data.resample("W-FRI").last().dropna()

        if self.returns.empty:
            self.returns = self.data.copy()
        else:
            self.returns = pd.concat([self.returns, self.data], axis=1).sort_index()

        return self.returns

    def data_summary(self) -> pd.DataFrame:
        """Display data summary table for historical returns

        Returns:
            pd.DataFrame: summary statistics for historical returns
        """

        summary = self.returns.describe(include='all').T
        summary['dtype'] = self.returns.dtypes
        summary['missing'] = self.returns.isna().sum()
        summary['missing_pct'] = (self.returns.isna().mean() * 100).round(2)
        summary['unique'] = self.returns.nunique()
        periods_per_year = 52  # weekly observations
        summary['annualized_return'] = self.returns.mean() * periods_per_year
        summary['annualized_volatility'] = self.returns.std() * np.sqrt(periods_per_year)

        display(summary)
        return summary


    def u_hist(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Map historical returns to pseudo-observations via the empirical CDF,
        using QuantileTransformer per reference name.

        Returns:
            pd.DataFrame: uniform pseudo-samples (u)
        """

        n_obs = len(returns)
        transformer = QuantileTransformer(
            n_quantiles=n_obs,
            output_distribution="uniform",
            subsample=n_obs,
        )
        u = transformer.fit_transform(returns.values)
        eps = 1.0 / (2 * n_obs)
        u = np.clip(u, eps, 1 - eps)
        return pd.DataFrame(u, index=returns.index, columns=returns.columns)

    def z_score(self, u_hist: pd.DataFrame) -> pd.DataFrame:
        """Generate standard normal distribution from uniform pseudo-sample

        Args:
            u_hist (pd.DataFrame): uniform pseudo-samples (u)

        Returns:
            pd.DataFrame: standard normal pseudo-samples (z)
        """
        
        z = ndtri(u_hist)
        return pd.DataFrame(z, index=u_hist.index, columns=u_hist.columns)

    def t_copula_total_log_likelihood(self, u_hist: pd.DataFrame, nu: float, corr: pd.DataFrame) -> float:
        """compute log likelihood for given uniform pseudo-sample, dof and correlation matrix

        Args:
            u_hist (pd.DataFrame): pseudo-samples (uniform)
            nu (float): degrees of freedom for the t copula
            corr (pd.DataFrame): correlation matrix for the t copula

        Returns:
            float: log-likelihood of the t copula for the given parameters
        """

        n, d = u_hist.shape
        chol = self.cholesky_decomposition(corr.values)
        logdet = 2.0 * np.sum(np.log(np.diag(chol)))

        x = student_t.ppf(u_hist, df=nu)         # n x d
        z = np.linalg.solve(chol, x.T) # d x n
        q = np.sum(z ** 2, axis=0)          # n

        # multivariate t log-density
        log_mv = (gammaln((nu + d) / 2) - gammaln(nu / 2) - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet - 0.5 * (nu + d) * np.log1p(q / nu))

        # sum of univariate t log-densities
        log_uni = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - 0.5 * (nu + 1) * np.log1p(x ** 2 / nu)).sum(axis=1)

        return np.sum(log_mv - log_uni)

    def find_optimal_t_copula_dof(self, u_hist: pd.DataFrame, nu_grid: list, corr: pd.DataFrame) -> Tuple[int, dict]:
        """Search over a grid of degrees of freedom and return the CML-optimal nu.

        Args:
            u_hist (pd.DataFrame): uniform pseudo-sample
            nu_grid (list): grid of student degrees of freedom
            corr (pd.DataFrame): correlation matrix for the t copula

        Returns:
            Tuple[int, dict]: optimal degrees of freedom and corresponding log-likelihoods
        """
        
        log_likelihoods = {
            nu: self.t_copula_total_log_likelihood(u_hist, nu, corr) for nu in nu_grid
        }
        optimal_nu = max(log_likelihoods, key=log_likelihoods.get)
        return optimal_nu, log_likelihoods

    def plot_t_copula_log_likelihood(self, log_likelihoods: dict, optimal_nu: int = None):
        nus = list(log_likelihoods.keys())
        values = list(log_likelihoods.values())

        plt.figure(figsize=(10, 6))
        plt.plot(nus, values, color="red")
        if optimal_nu is not None:
            plt.axvline(optimal_nu, color="gray", linestyle="--", alpha=0.6)
        plt.xticks(nus)
        plt.xlabel("Degrees of freedom")
        plt.ylabel("Log-likelihood")
        plt.title("Log-likelihood for t copula as a function of degrees of freedom v")
        plt.tight_layout()
        plt.show()
        plt.close()

    @staticmethod
    def nearest_correlation_matrix(corr: np.ndarray, eigenvalue_floor: float) -> np.ndarray:
        """Repair a non-PSD correlation matrix by flooring its eigenvalues.

        Args:
            corr (np.ndarray): symmetric correlation matrix
            eigenvalue_floor (float): minimum eigenvalue allowed in the repaired matrix

        Returns:
            np.ndarray: nearest correlation matrix (unit diagonal, eigenvalues >= eigenvalue_floor)
        """

        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals_floored = np.clip(eigvals, eigenvalue_floor, None)
        repaired = (eigvecs * eigvals_floored) @ eigvecs.T

        # rescale back to a correlation matrix (unit diagonal)
        scale = np.sqrt(np.diag(repaired))
        repaired = repaired / np.outer(scale, scale)
        # guard against asymmetry from floating point round-off
        repaired = (repaired + repaired.T) / 2
        return repaired

    @staticmethod
    def cholesky_decomposition(corr: np.ndarray, eigenvalue_threshold: float = 1e-8) -> np.ndarray:
        """Compute the Cholesky factor of a correlation matrix, repairing it first if needed.

        The minimum eigenvalue of `corr` is checked against `eigenvalue_threshold`:
        if it is at or above the threshold the matrix is (numerically) PSD and is
        used as-is; otherwise the nearest correlation matrix with an eigenvalue
        floor of `eigenvalue_threshold` is used instead.

        Args:
            corr (np.ndarray): correlation matrix
            eigenvalue_threshold (float): minimum eigenvalue to treat `corr` as PSD

        Returns:
            np.ndarray: lower-triangular Cholesky factor
        """

        min_eigenvalue = np.linalg.eigvalsh(corr).min()
        if min_eigenvalue >= eigenvalue_threshold:
            corr_psd = corr
        else:
            print(
                f"Correlation matrix is not PSD (min eigenvalue={min_eigenvalue:.2e}); "
                f"repairing with eigenvalue floor={eigenvalue_threshold:.2e}."
            )
            corr_psd = DataEngineering.nearest_correlation_matrix(corr, eigenvalue_threshold)

        return np.linalg.cholesky(corr_psd)

    def correlation_matrix(self, X: pd.DataFrame, method: str) -> pd.DataFrame:
        """Compute correlation matrix

        Args:
            X (pd.DataFrame): either uniform pseudo-sample or normal pseudo-sample
            method (str): correlation method, either "pearson" or "spearman"

        Raises:
            ValueError: if the correlation method is unsupported

        Returns:
            pd.DataFrame: correlation matrix
        """

        if method == "pearson":
            return X.corr()
        elif method == "spearman":
            corr = X.corr(method=method)
            return 2 * np.sin(math.pi / 6 * corr)
        else:
            raise ValueError(f"Unsupported correlation method: {method}")

    def display_correlation_matrix(self, corr):
        plt.figure(figsize=(12, 8))
        plt.imshow(corr, cmap='coolwarm', interpolation='none')
        plt.colorbar()
        plt.xticks(range(len(corr)), corr.columns, rotation=90)
        plt.yticks(range(len(corr)), corr.columns)
        plt.title("Correlation Matrix")
        plt.show()
        plt.close()

    def plot_histograms_in_grid(self, returns):
        num_columns = len(returns.columns)
        num_rows = (num_columns + 2) // 3  # 3 columns per row
        fig, axes = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))
        axes = axes.flatten()
        for i, column in enumerate(returns.columns):
            data = returns[column].dropna()
            axes[i].hist(data, bins=30, alpha=0.5, density=True, label="Empirical")
            mu, sigma = data.mean(), data.std()
            x = np.linspace(data.min(), data.max(), 200)
            axes[i].plot(x, norm.pdf(x, mu, sigma), color="red", label="Normal fit")
            axes[i].set_title(column)
            axes[i].set_xlabel("Returns")
            axes[i].set_ylabel("Density")
            axes[i].legend()
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def plot_bivariate_scatters(self, u_hist: pd.DataFrame) -> None:
        """Plot pairwise scatters between columns of the pseudo-samples U.

        This is a quick diagnostic for elliptical-copula model risk: an
        elliptical (Gaussian/t) copula implies a roughly elliptical/diamond
        scatter of points that is denser in the corners (tail dependence, for
        a t copula) or center (for a Gaussian copula), and thins out smoothly
        in between. Empirical data with, say, a higher density of joint tail
        observations and a sparser, high-peaked middle will show visibly
        clumped corners/edges that an elliptical copula cannot reproduce.

        Args:
            u_hist (pd.DataFrame): uniform pseudo-samples (u), one column per name
        """

        columns = list(u_hist.columns)
        num_names = len(columns)
        fig, axes = plt.subplots(num_names, num_names, figsize=(3 * num_names, 3 * num_names))
        axes = np.atleast_2d(axes)

        for row, row_name in enumerate(columns):
            for col, col_name in enumerate(columns):
                ax = axes[row, col]
                if row == col:
                    ax.hist(u_hist[row_name], bins=30, alpha=0.5)
                else:
                    ax.scatter(u_hist[col_name], u_hist[row_name], s=8, alpha=0.4)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                if row == num_names - 1:
                    ax.set_xlabel(col_name)
                if col == 0:
                    ax.set_ylabel(row_name)

        fig.suptitle("Bivariate scatters of pseudo-samples U (elliptical copula check)")
        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def plot_bivariate_scatter_comparison(self, u_hist: pd.DataFrame, u_sim, copula_label: str = "") -> None:
        """Overlay historical vs simulated bivariate scatters of the pseudo-samples U.

        Draws the simulated copula sample as a dense background cloud and the
        (much smaller) historical sample on top, so you can visually judge
        whether the historical dependence pattern - e.g. denser joint tails or
        a high-peaked middle - stays within the elliptical shape the fitted
        copula produces, or departs from it (model risk).

        Args:
            u_hist (pd.DataFrame): historical uniform pseudo-samples (u), one column per name
            u_sim (pd.DataFrame or np.ndarray): simulated uniform copula draws, same columns/order as u_hist
            copula_label (str): name of the fitted copula, used in the figure title (e.g. "Gaussian", "t")
        """
        from matplotlib.lines import Line2D

        columns = list(u_hist.columns)
        if not isinstance(u_sim, pd.DataFrame):
            u_sim = pd.DataFrame(np.asarray(u_sim), columns=columns)

        num_names = len(columns)
        fig, axes = plt.subplots(num_names, num_names, figsize=(3 * num_names, 3 * num_names))
        axes = np.atleast_2d(axes)

        for row, row_name in enumerate(columns):
            for col, col_name in enumerate(columns):
                ax = axes[row, col]
                if row == col:
                    ax.hist(u_sim[row_name], bins=30, alpha=0.4, density=True, color="tab:orange")
                    ax.hist(u_hist[row_name], bins=30, alpha=0.6, density=True, color="tab:blue")
                else:
                    ax.scatter(u_sim[col_name], u_sim[row_name], s=6, alpha=0.15, color="tab:orange")
                    ax.scatter(u_hist[col_name], u_hist[row_name], s=10, alpha=0.6, color="tab:blue")
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                if row == num_names - 1:
                    ax.set_xlabel(col_name)
                if col == 0:
                    ax.set_ylabel(row_name)

        legend_elements = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:blue", markersize=6, label="Historical"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:orange", markersize=6, label="Simulated"),
        ]
        fig.legend(handles=legend_elements, loc="upper right")

        title = "Historical vs Simulated Bivariate Scatters of U"
        if copula_label:
            title += f" ({copula_label} copula)"
        fig.suptitle(title)
        plt.tight_layout()
        plt.show()
        plt.close(fig)