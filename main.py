
from datetime import datetime

import numpy as np

from gaussian_model import GaussianBayesEllipses
from utils.angle_normalizer import feature_vector5
from utils.draw_graph import plot_ellipses_and_save
from utils.logger import write_log_txt

# ===========================
# 楕円 × ベイズ分類（5クラス：0,15,30,45,60 度）最小実装
# - 特徴: x = (xc, yc, a, b, theta)
# - クラス分布: N(mu_i, Sigma_class)
# - 観測誤差: Sigma_obs（有効共分散 = Sigma_class + Sigma_obs）
# - 判定: マハラノビス距離最小 ≒ ベイズ最適
# ===========================

# ---- デモセットアップ ----
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # クラス（角度）リスト
    angles_deg = [0, 15, 30, 45, 60]
    angles_rad = [np.deg2rad(a) for a in angles_deg]

    # 5つの基準楕円（角度に紐づく代表パラメータ）を適当に定義
    # 実運用では実測からフィットして置き換えてください(xc, yc, a, b, theta)
    base_params = [
        (100,  80, 60, 40, 10),  # 0°
        (110,  85, 58, 38, 20),  # 15°
        (120,  90, 62, 36, 30),  # 30°
        (130, 100, 65, 35, 40),  # 45°
        (140, 110, 68, 32, 50),  # 60°
    ]

    mus = [feature_vector5(*p) for p in base_params]

    # クラスの共分散（許容幅）: 共有・対角の例
    # ※最初はこれでOK。サンプルが貯まったら各クラス固有の推定へ
    sigma_xc = 3.0                 # px
    sigma_yc = 3.0                 # px
    sigma_a  = 0.06 * 60           # 軸長の6%を代表値で近似
    sigma_b  = 0.06 * 40
    sigma_th = np.deg2rad(3.0)     # 3度
    Sigma_class = np.diag([sigma_xc**2, sigma_yc**2, sigma_a**2, sigma_b**2, sigma_th**2])

    # 観測誤差（測定ノイズ）の想定: こちらも対角で良い
    obs_sigma_xc = 2.0
    obs_sigma_yc = 2.0
    obs_sigma_a  = 0.05 * 60
    obs_sigma_b  = 0.05 * 40
    obs_sigma_th = np.deg2rad(2.0)
    Sigma_obs = np.diag([obs_sigma_xc**2, obs_sigma_yc**2, obs_sigma_a**2, obs_sigma_b**2, obs_sigma_th**2])

    # 分類器の作成（共有共分散）
    clf = GaussianBayesEllipses(mus, Sigmas_class=Sigma_class, priors=None, reg_lambda=1e-2, ridge_alpha=1.0)

    # ---- 観測サンプルを適当に生成（例：真の角度=30°の周辺にノイズ） ----
    true_idx = 2  # 30°
    mu_true = base_params[true_idx]
    rng = np.random.default_rng(42)
    # 幾何パラメータ空間で加法ノイズ（実運用のイメージ）
    x_obs_param = (
        mu_true[0] + rng.normal(0, obs_sigma_xc),
        mu_true[1] + rng.normal(0, obs_sigma_yc),
        mu_true[2] + rng.normal(0, obs_sigma_a),
        mu_true[3] + rng.normal(0, obs_sigma_b),
        mu_true[4] + rng.normal(0, obs_sigma_th),
    )
    x_obs_feat = feature_vector5(*x_obs_param)

    # 予測（有効共分散 = Sigma_class + Sigma_obs を内部で使用）
    pred_idx, probs, log_scores, maharanobis, logdet = clf.predict(x_obs_feat, Sigma_obs, return_scores=True)
    
    details = {
        'pred_index': int(pred_idx),
        'probs': probs,
        'log_scores': log_scores,
        'Seffs': angles_deg,
        'd2': maharanobis,
        'logdets': logdet
    }

    pred_idx = details['pred_index']
    probs = details['probs']


    # 画像出力
    img_path = 'ellipse_comparison.jpg'
    plot_ellipses_and_save(base_params, x_obs_param, pred_idx, angles_deg, probs, out_path=img_path)

    # ログ出力
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    header = f"楕円ベイズ比較ログ / 生成: {now}\n" \
             f"pred_index={pred_idx}, pred_angle={angles_deg[pred_idx]}°, probs={np.round(probs,6)}"
    log_path = 'ellipse_stats.txt'
    write_log_txt(log_path, header, angles_deg, mus, x_obs_param, x_obs_feat, Sigma_class, Sigma_obs, details)

    print({'image_saved': img_path, 'log_saved': log_path, 'pred_idx': int(pred_idx), 'pred_angle_deg': int(angles_deg[pred_idx])})
