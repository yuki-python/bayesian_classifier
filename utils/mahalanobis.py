
# ---- マハラノビス距離^2 ----
def mahalanobis2(x, mu, Sigma_inv):
    d = x - mu
    return float(d.T @ Sigma_inv @ d)
