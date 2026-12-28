from ast import Slice

import numpy as np

class CDS:

    def __init__(self, recovery, zcb, cum_default, num_names, arrears, notional, cds_tenors):
        self.LGD = 1 - recovery
        self.zcb = zcb
        self.cum_default = cum_default
        self.num_names = num_names
        self.notional = notional
        self.arrears = arrears
        self.cds_tenors = cds_tenors

    def default_indicator(self):
        return self.cum_default > 0

    def survival_indicator(self):
        return self.cum_default == 0

    def notional_premium(self):
        notional_premium = np.full_like(self.cum_default, fill_value=self.num_names) - self.cum_default
        return notional_premium * self.notional

    def forward_value(self, t):
        # Boolean-mask equality (`== t`) returns an array (length 1 if a
        # match is found, length 0 otherwise), not a scalar -- any such
        # mismatch silently turns every downstream pl/dl/mtm value into a
        # ragged array instead of a float. Locate the tenor index directly
        # and return a true scalar.
        idx = int(np.argmin(np.abs(self.cds_tenors[1:] - t)))
        return 1.0 / self.zcb[idx]
    
    def premium_leg(self, kth_to_def, t = None):
        default_mask = (self.cum_default < kth_to_def)
        if t is None:
            mask = default_mask
            time_filter = slice(None)
        else:
            time_filter = self.cds_tenors[1:] > t
            time_mask = np.tile(time_filter, (self.cum_default.shape[0], 1))
            mask = default_mask & time_mask
        notional_premium = self.notional_premium()
        pl = mask * notional_premium @ (self.arrears * self.zcb)
        return 1/ self.arrears * float(np.mean(pl))

    def default_leg(self, kth_to_def, t = None):
        default_mask = (self.cum_default >= kth_to_def)
        # Find each path's k-th-to-default trigger tenor on the *full*,
        # unmasked path -- cum_default is monotonically non-decreasing, so
        # AND-ing default_mask with a tenor>=t mask would otherwise still
        # find a (wrong, later) "first" True index for paths that already
        # triggered before t, misdating/duplicating an already-paid claim.
        triggered = default_mask.any(axis=1)
        kth_default_idx = np.where(triggered, default_mask.argmax(axis=1), -1)
        if t is not None:
            # Only count the trigger as a *remaining* (not yet paid) claim
            # as of t if it actually occurs at or after t.
            trigger_tenor = np.where(triggered, self.cds_tenors[1:][kth_default_idx], np.inf)
            triggered = triggered & (trigger_tenor > t)
        dl = self.LGD * self.zcb[kth_default_idx] * triggered * self.notional
        return 1/ self.arrears * float(np.mean(dl))

    def mtm(self, spread, kth_to_def, t, protection_buyer):
        pl = self.premium_leg(kth_to_def, t) * self.forward_value(t)
        dl = self.default_leg(kth_to_def, t) * self.forward_value(t)
        if protection_buyer:
            return dl - spread * pl
        else:
            return spread * pl - dl

    def fair_basket_spread(self, kth_to_def):
        pl = self.premium_leg(kth_to_def)
        dl = self.default_leg(kth_to_def)
        return dl / pl

    def fair_spread(self, p, zcb):
        num_arrears = len(self.cds_tenors)
        s = []
        for N in range(1, num_arrears):
            num = 0
            den = 0
            for n in range(1, N + 1):
                num += zcb[n] * (p[n-1] - p[n]) * self.LGD
                den += zcb[n] * (self.cds_tenors[n] - self.cds_tenors[n-1]) * p[n]
            s_N = num/den
            s.append(float(s_N))
        return s