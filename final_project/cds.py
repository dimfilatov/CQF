import numpy as np

class CDS:

    def __init__(self, recovery, zcb, cum_default, num_names, arrears):
        self.LGD = 1 - recovery
        self.zcb = zcb
        self.cum_default = cum_default
        self.num_names = num_names
        self.arrears = arrears

    def default_indicator(self):
        return self.cum_default > 0

    def survival_indicator(self):
        return self.cum_default == 0
    
    def premium_leg(self, kth_to_def):
        survival = self.survival_indicator()
        if kth_to_def==1:
            pl = survival @ (self.arrears * self.zcb)
            return np.mean(pl)

    def default_leg(self, kth_to_def):
        survival = self.survival_indicator()
        default_idx = np.where(survival.any(axis=1), survival.argmax(axis=1), -1)
        if kth_to_def==1:
            dl = self.LGD * self.zcb[default_idx] * kth_to_def/self.num_names
            return np.mean(dl)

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