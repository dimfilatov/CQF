import numpy as np

class ZCBCurve:
    def __init__(self, m, zcb):
        self.m = m
        self.zcb = zcb

    def df_log_linear(self, t):
        m, d, t = map(np.asarray, (self.m, self.zcb, t)); r = t.ravel()
        idx = np.clip(np.searchsorted(m, r, 'right') - 1, 0, len(m) - 2)
        
        w   = (r - m[idx]) / (m[idx + 1] - m[idx])
        
        ln  = (1 - w) * np.log(d[idx]) + w * np.log(d[idx + 1]) # (1-w) ... + (w) ...
        ln  = np.where(r == 0, 0, np.where(r < m[0], np.log(d[0]),
            np.where(r >= m[-1], np.log(d[-1]), ln)))
        return np.exp(ln).reshape(t.shape)