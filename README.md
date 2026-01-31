# 楕円関数のベイズ分類
事前に保有している複数の楕円関数に対して、追加で取得された楕円関数がどの楕円関数に近いかを分類する処理です。

# python環境
python3.11.4/3.12.0で動作確認済み

①main.pyの下記28行目に、まず基準となる角度毎のパラメータを記載する。
    # 実運用では実測からフィットして置き換えてください(xc, yc, a, b, theta)
    base_params = [
        (100,  80, 60, 40, 10),  # 0°
        (110,  85, 58, 38, 20),  # 15°
        (120,  90, 62, 36, 30),  # 30°
        (130, 100, 65, 35, 40),  # 45°
        (140, 110, 68, 32, 50),  # 60°
    ]

②ノイズ情報がもしあれば下記main.py39行目を修正する。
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



③取得されたパラメータを下記main.py63行目に記載する。
    # 幾何パラメータ空間で加法ノイズ（実運用のイメージ）
    x_obs_param = (
        mu_true[0] + rng.normal(0, obs_sigma_xc),
        mu_true[1] + rng.normal(0, obs_sigma_yc),
        mu_true[2] + rng.normal(0, obs_sigma_a),
        mu_true[3] + rng.normal(0, obs_sigma_b),
        mu_true[4] + rng.normal(0, obs_sigma_th),
    )
    x_obs_feat = feature_vector5(*x_obs_param)