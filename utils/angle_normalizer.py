import numpy as np


# ---- 角度のwrap ----
def wrap_angle_pi(angle):
    """角度を(-pi, pi]にwrap"""
    return (angle + np.pi) % (2*np.pi) - np.pi


def wrap_angle_pi_over2(angle):
    """楕円はπ周期のため、角度を[-pi/2, pi/2]に折りたたむ"""
    a = wrap_angle_pi(angle)
    if a > np.pi/2:
        a -= np.pi
    elif a < -np.pi/2:
        a += np.pi
    return a


# ---- 楕円の特徴ベクトル（5次元） ----
def feature_vector5(xc, yc, a, b, theta):
    # a>=b に正規化（軸入替時はthetaにpi/2加算）
    if b > a:
        a, b = b, a
        theta = theta + np.pi/2
    theta = wrap_angle_pi_over2(theta)
    return np.array([xc, yc, a, b, theta], dtype=float)
