import numpy as np
from .angle_normalizer import wrap_angle_pi_over2

# ---- ログ出力 ----
def write_log_txt(path, header, angles_deg, mus, observed_param, observed_feat,
                  Sigma_class, Sigma_obs, details):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(header + "\n")
        f.write("\n[クラス角度 (deg)]\n")
        f.write(str(angles_deg) + "\n")

        f.write("\n[基準 μ（幾何パラメータ順: xc, yc, a, b, theta(rad))]\n")
        for i, m in enumerate(mus):
            f.write(f"角度 {angles_deg[i]:>2}°: μ = {np.round(m, 6)}\n")

        f.write("\n[観測 楕円パラメータ] (xc, yc, a, b, theta(rad))\n")
        f.write(str(tuple(float(f"{v:.6f}") for v in observed_param)) + "\n")
        f.write("[観測 特徴ベクトル] x_obs_feat\n")
        f.write(str(np.round(observed_feat, 6)) + "\n")

        f.write("\n[クラス共分散 Sigma_class] (共有例)\n")
        f.write(str(np.round(Sigma_class, 6)) + "\n")

        f.write("\n[観測誤差 Sigma_obs]\n")
        f.write(str(np.round(Sigma_obs, 6)) + "\n")

        f.write("\n[有効共分散 Seff = Sigma_class + Sigma_obs（各クラス）]\n")
        for i, Seff in enumerate(details['Seffs']):
            f.write(f"角度 {angles_deg[i]:>2}°:\n{np.round(Seff, 6)}\n")

        f.write("\n[マハラノビス距離^2 d_i^2]\n")
        f.write(str(np.round(details['d2'], 6)) + "\n")
        f.write("[log|Seff|]\n")
        f.write(str(np.round(details['logdets'], 6)) + "\n")
        f.write("[対数スコア (log prior - 0.5*d2 - 0.5*logdet)]\n")
        f.write(str(np.round(details['log_scores'], 6)) + "\n")
        f.write("[確信度（擬似事後確率）]\n")
        f.write(str(np.round(details['probs'], 6)) + "\n")

        pred_i = details['pred_index']
        f.write("\n[最終判定]\n")
        f.write(f"pred_index = {pred_i}, 角度 = {angles_deg[pred_i]}°\n")

        # 追加の統計量：中心距離・軸長差・角度差
        f.write("\n[追加の統計量（観測 vs 各クラス）]\n")
        for i, mu in enumerate(mus):
            dx = observed_feat[0] - mu[0]
            dy = observed_feat[1] - mu[1]
            center_dist = float(np.hypot(dx, dy))
            da = observed_feat[2] - mu[2]
            db = observed_feat[3] - mu[3]
            dth = wrap_angle_pi_over2(observed_feat[4] - mu[4])
            area_obs = np.pi * observed_feat[2] * observed_feat[3]
            area_mu = np.pi * mu[2] * mu[3]
            f.write(
                f"角度 {angles_deg[i]:>2}°: center_dist={center_dist:.6f}, "
                f"Δa={da:.6f}, Δb={db:.6f}, Δθ(rad)={dth:.6f}, area_obs={area_obs:.6f}, area_mu={area_mu:.6f}\n"
            )
