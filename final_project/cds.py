import numpy as np

class CDS:

    def __init__(self, recovery, zcb, cum_default, num_names, arrears, notional):
        self.LGD = 1 - recovery
        self.zcb = zcb
        self.cum_default = cum_default
        self.num_names = num_names
        self.notional = notional
        self.arrears = arrears

    def default_indicator(self):
        return self.cum_default > 0

    def survival_indicator(self):
        return self.cum_default == 0

    def notional_premium(self):
        notional_premium = np.full_like(self.cum_default, fill_value=self.num_names) - self.cum_default
        return notional_premium * self.notional
    
    def premium_leg(self, kth_to_def):
        mask = (self.cum_default < kth_to_def)
        notional_premium = self.notional_premium()
        pl = mask * notional_premium @ (self.arrears * self.zcb)
        return float(np.mean(pl))

    def default_leg(self, kth_to_def):
        mask = (self.cum_default >= kth_to_def)
        triggered = mask.any(axis=1)
        kth_default_idx = np.where(triggered, mask.argmax(axis=1), -1)
        dl = self.LGD * self.zcb[kth_default_idx] * triggered * self.notional
        return float(np.mean(dl))

    def fair_basket_spread(self, kth_to_def):
        pl = self.premium_leg(kth_to_def)
        dl = self.default_leg(kth_to_def)
        return dl / pl * 1/ self.arrears

    def fair_spread(self, p, zcb, t):
        num_arrears = len(t)
        s = []
        for N in range(1, num_arrears):
            num = 0
            den = 0
            for n in range(1, N + 1):
                num += zcb[n] * (p[n-1] - p[n]) * self.LGD
                den += zcb[n] * (t[n] - t[n-1]) * p[n]
            s_N = num/den
            s.append(float(s_N))
        return s