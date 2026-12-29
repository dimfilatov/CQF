import ast
from configparser import ConfigParser, ExtendedInterpolation


class ModelConfiguration:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_params(self) -> None:
        config = ConfigParser(interpolation=ExtendedInterpolation())
        config.optionxform = lambda key: key
        config.read(self.config_path)

        # data params
        self.names = ast.literal_eval(
            config.get("data", "names")
        )
        # Counterparty ticker (its own row in spread.csv): the entity whose
        # own default risk -- distinct from the basket reference names in
        # `names` -- drives the CVA marginal PD/LGD, see `cva.CVA`.
        self.cty = config.get("data", "cty")
        self.start_date = config.get("data", "start_date")
        self.end_date = config.get("data", "end_date")
        self.close_price = config.get("data", "close_price")
        self.volume = config.get("data", "volume")
        self.window = config.getint("data", "window")

        # model params
        self.random_state = config.getint("model", "random_state")
        self.copula = config.get("model", "copula")
        self.n_simulations = config.getint("model", "n_simulations")
        self.recovery = config.getfloat("model", "recovery")
        self.arrears = config.getfloat("model", "arrears")
        self.maturity = config.getint("model", "maturity")
        self.t2d_floor = config.getfloat("model", "t2d_floor")
        self.basket_size = config.getint("model", "basket_size")
        self.notional = config.getfloat("model", "notional")

        # stress params
        self.correlation_shift = config.getfloat("stress", "correlation_shift")
        self.credit_shift = config.getfloat("stress", "credit_shift")
        self.recovery_shift = config.getfloat("stress", "recovery_shift")

        # hazard-rate simulation params (project extension): theta/sigma are
        # shared across names; mu is computed per name in Part 1 instead.
        self.hazard_theta = config.getfloat("hazard_rate_sim", "theta")
        self.hazard_sigma = config.getfloat("hazard_rate_sim", "sigma")
        self.hazard_dt = 1 / config.getint("hazard_rate_sim", "n_steps")
        self.hazard_n_paths = config.getint("hazard_rate_sim", "n_paths")
