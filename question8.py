import numpy as np
import pandas as pd
from scipy.stats import chi2

file = r"qmf_assignment.xlsx"   # <-- put your local path here (same filename is fine)
sheet = "Sheet1"

date = "dateid"   
returns = "r"                       
hit= "hit_var90rm"                  
eps = 1e-12                                # to avoid log(0)


df = pd.read_excel(file, sheet_name=sheet)

# dateid format: YYYY-MM-DD used as index
date_col = "dateid"
df[date_col] = pd.to_datetime(df[date_col], format="%Y-%m-%d", errors="coerce")
df = df.set_index(date_col).sort_index()


def christoffersen_lr_ind(hit: pd.Series, eps: float = 1e-12) -> dict:
 
    # keep only valid 0/1 observations
    h = hit.dropna().astype(int).to_numpy()
    if h.size < 2:
        raise ValueError("Need 2 obs to transition")

    h_lag = h[:-1] #It-1, all values but the last
    h_now = h[1:] #It, all values but first

    n11 = int(np.sum((h_lag == 1) & (h_now == 1))) 
    n10 = int(np.sum((h_lag == 1) & (h_now == 0)))
    n01 = int(np.sum((h_lag == 0) & (h_now == 1)))
    n00 = int(np.sum((h_lag == 0) & (h_now == 0)))
    T = n00 + n01 + n10 + n11

    # estimated probabilities
    pi   = (n01 + n11) / T if T > 0 else 0.0 #under H0
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0 #under H1
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0 #under H1

    #avoid log(0)
    pi   = float(np.clip(pi,   eps, 1 - eps))
    pi01 = float(np.clip(pi01, eps, 1 - eps))
    pi11 = float(np.clip(pi11, eps, 1 - eps))

    # log-likelihoods
    ll_0 = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
    ll_1 = (
        n00 * np.log(1 - pi01) + n01 * np.log(pi01) +
        n10 * np.log(1 - pi11) + n11 * np.log(pi11)
    )

    LR_ind = -2.0 * (ll_0 - ll_1)
    p_value = 1.0 - chi2.cdf(LR_ind, df=1)

    return {
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "pi": pi, "pi01": pi01, "pi11": pi11,
        "LR_ind": float(LR_ind),
        "p_value": float(p_value),
        "T_transitions": int(T)
    }


res = christoffersen_lr_ind(df[hit], eps=eps)
print(res)


