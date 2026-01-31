import numpy as np
from utils.mahalanobis import mahalanobis2


# ---- 予測器 ----
class GaussianBayesEllipses:
    def __init__(self, mus, Sigmas_class, priors=None, reg_lambda=1e-2, ridge_alpha=1.0):
        """
        mus: List[np.array(5,)] クラスごとの平均
        Sigmas_class: List[np.array(5,5)] or a single shared np.array(5,5)
        priors: 事前確率（Noneは等確率）
        reg_lambda, ridge_alpha: 共分散の数値安定化用
        """
        self.mus = [np.asarray(m, float) for m in mus]
        self.C = len(self.mus)
        self.d = self.mus[0].shape[0]
        self.priors = np.asarray(priors if priors is not None else [1.0/self.C]*self.C, float)
        # Sigmas（クラス別または共有）を保持
        if isinstance(Sigmas_class, list):
            self.Sigmas_class = [self._regularize(S, reg_lambda, ridge_alpha) for S in Sigmas_class]
        else:
            S_reg = self._regularize(np.asarray(Sigmas_class, float), reg_lambda, ridge_alpha)
            self.Sigmas_class = [S_reg for _ in range(self.C)]

    @staticmethod
    def _regularize(S, reg_lambda, ridge_alpha):
        return (1.0 - reg_lambda)*S + reg_lambda*ridge_alpha*np.eye(S.shape[0])

    def predict(self, x_obs, Sigma_obs=None, reject_threshold=None, tie_margin=None, return_scores=False):
        """
        x_obs: 観測された楕円の特徴（5,）
        Sigma_obs: 観測誤差の共分散（5x5）。Noneならゼロ行列として扱う。
        reject_threshold: 最大確率がこの値未満なら拒否（-1）
        tie_margin: 上位2確率の差がこの値未満なら曖昧（-2）
        return_scores: Trueなら各クラスの対数スコアも返却
        """
        x_obs = np.asarray(x_obs, float)
        Sobs = np.zeros((self.d, self.d)) if Sigma_obs is None else np.asarray(Sigma_obs, float)
        log_scores = []
        for i, mu in enumerate(self.mus):
            Seff = self.Sigmas_class[i] + Sobs
            Seff_inv = np.linalg.inv(Seff)
            d2 = mahalanobis2(x_obs, mu, Seff_inv)
            logdet = np.log(np.linalg.det(Seff))
            # 対数事後の比較（定数項は省略してもランクは不変）
            log_score = np.log(self.priors[i]) - 0.5*d2 - 0.5*logdet
            log_scores.append(log_score)
        log_scores = np.array(log_scores)
        # softmaxで確率化（数値安定: maxシフト）
        m = np.max(log_scores)
        probs = np.exp(log_scores - m)
        probs /= probs.sum()
        idx = int(np.argmax(probs))
        # 拒否/曖昧オプション
        if reject_threshold is not None and probs[idx] < reject_threshold:
            return (-1, probs, log_scores) if return_scores else (-1, probs)
        if tie_margin is not None:
            s = np.sort(probs)
            if s[-1] - s[-2] < tie_margin:
                return (-2, probs, log_scores) if return_scores else (-2, probs)
        return (idx, probs, d2, logdet, log_scores) if return_scores else (idx, probs, d2, logdet)