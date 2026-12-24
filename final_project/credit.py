import numpy as np

class CreditCurve:
    def __init__(self, m, recovery, cds_spread):
        self.m = m
        self.cds_spread = cds_spread
        self.LGD = 1 - recovery

    def time_delta(self, tenors):
        time_delta = np.diff(tenors, prepend=0)
        return time_delta

    def spread_linear(self, cds_tenors):
        return np.interp(cds_tenors, self.m, self.cds_spread)

    def survival_probability(self, zcb, cds_tenors):
        p = [1.0]
        num_periods = len(cds_tenors)
        time_delta = self.time_delta(cds_tenors)
        s = self.spread_linear(cds_tenors)
        for N in range(1, num_periods):
            s_N = s[N]
            dt_N = time_delta[N]
            recursive_term = 0 
            for n in range(1, N):
                recursive_term += zcb[n] * (self.LGD * p[n-1] - (self.LGD + time_delta[n] * s_N) * p[n] )
            p_N = p[N-1] * self.LGD/(self.LGD + dt_N * s_N) + recursive_term/(zcb[N]*(self.LGD + dt_N * s_N))
            p.append(float(p_N))
            print(p)
        return p

    @staticmethod
    def default_probability(p):
        return [1 - p_i for p_i in p]

    def hazard_rate(self, p, cds_tenors):
        time_delta = self.time_delta(cds_tenors)
        return -np.log(np.array(p[1:])/np.array(p[:-1]))/time_delta[1:]

    def cumulative_hazard(self, p, cds_tenors):
        return np.cumsum(self.hazard_rate(p, cds_tenors) * self.time_delta(cds_tenors)[1:])
