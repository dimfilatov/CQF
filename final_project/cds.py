class CDS:

    def __init__(self, LGD):
        self.LGD = LGD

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