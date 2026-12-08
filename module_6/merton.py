from math import log, sqrt, exp
from scipy.stats import norm
import numpy as np

class MertonModel:
    def __init__(self, Interest_rate, Volatility):
        self.Interest_rate = Interest_rate
        self.Volatility = Volatility

    def d1(self, T, Firm_Value, Debt):
        return (log(Firm_Value / Debt) + (self.Interest_rate + 0.5 * self.Volatility ** 2) * T) / (self.Volatility * sqrt(T))
    
    def d2(self, T, Firm_Value, Debt):
        return self.d1(T, Firm_Value, Debt) - self.Volatility * sqrt(T)
    
    def equity_value(self, T, Firm_Value, Debt):
        return Firm_Value * norm.cdf(self.d1(T, Firm_Value, Debt)) - Debt * exp(-self.Interest_rate * T) * norm.cdf(self.d2(T, Firm_Value, Debt))
    
    def debt_value(self, T, Firm_Value, Debt):
        return Firm_Value * norm.cdf(-self.d1(T, Firm_Value, Debt)) + Debt * exp(-self.Interest_rate * T) * norm.cdf(self.d2(T, Firm_Value, Debt))

    def default_probability(self, T, Firm_Value, Debt):
        return norm.cdf(-self.d2(T, Firm_Value, Debt))

    def hazard_rate(self, T, Firm_Value, Debt):
        return -log(1 - self.default_probability(T, Firm_Value, Debt)) / T

    def recovery_rate(self, T, Firm_Value, Debt):
        return Firm_Value / Debt * exp(self.Interest_rate * T) * norm.cdf(-self.d1(T, Firm_Value, Debt))/norm.cdf(-self.d2(T, Firm_Value, Debt))

    def risk_free_bond(self, T, Debt):
        return Debt * exp(-self.Interest_rate * T)
     
    def credit_spread(self, T, Firm_Value, Debt, method):
        if method == "triangular":
            return self.hazard_rate(T, Firm_Value, Debt) * ( 1- self.recovery_rate(T, Firm_Value, Debt))
        elif method == "merton":
            return -log(self.debt_value(T, Firm_Value, Debt) / self.risk_free_bond(T, Debt)) / T

    def credit_spread_curve(self, tenors, Firm_Value, Debt, method):
        return [self.credit_spread(float(T), Firm_Value, Debt, method) for T in tenors]

    def plot_credit_spread_curve(self, tenors, credit_spreads):
        import matplotlib.pyplot as plt
        plt.plot(tenors, credit_spreads, marker='o')
        plt.xlabel("Tenors")
        plt.ylabel("Credit Spread")
        plt.title("Credit Spread Curve")
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    Firm_Value = 150
    Debt = 100
    Interest_rate = 0.05
    Volatility = 0.3
    Maturity = 1
    
    model = MertonModel(Interest_rate, Volatility)
    d1 = model.d1(Maturity, Firm_Value, Debt)
    print(f"d1: {d1}")
    d2 = model.d2(Maturity, Firm_Value, Debt)
    print(f"d2: {d2}")
    equity = model.equity_value(Maturity, Firm_Value, Debt)
    print(f"Equity Value: {equity}")
    debt = model.debt_value(Maturity, Firm_Value, Debt)
    print(f"Debt Value: {debt}")
    default_prob = model.default_probability(Maturity, Firm_Value, Debt)
    print(f"Default Probability: {default_prob}")
    recovery = model.recovery_rate(Maturity, Firm_Value, Debt)
    print(f"Recovery Rate: {recovery}")

    implied_credit_spread = model.credit_spread(T=Maturity, Firm_Value=Firm_Value, Debt=Debt, method="merton")
    print(f"Implied Credit Spread: {implied_credit_spread}")

    # credit spread curve
    tenors = np.linspace(0.25, 10, 40)

    credit_spread_curve = model.credit_spread_curve(tenors, Firm_Value, Debt, method="triangular")
    model.plot_credit_spread_curve(tenors, credit_spread_curve)

    # equity and debt value curves
    firm_values = np.linspace(0.1, 250, 25)
    equity_values = [model.equity_value(Maturity, V, Debt) for V in firm_values]
    debt_values = [model.debt_value(Maturity, V, Debt) for V in firm_values]

    import matplotlib.pyplot as plt
    plt.plot(firm_values, equity_values, label='Equity Value', marker='o')
    plt.plot(firm_values, debt_values, label='Debt Value', marker='o')
    plt.xlabel("Firm Value")
    plt.ylabel("Value")
    plt.title("Equity and Debt Value Curves")
    plt.legend()
    plt.grid(True)
    plt.show()
    