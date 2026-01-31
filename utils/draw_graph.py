import numpy as np
import matplotlib
import matplotlib.pyplot as plt



# ---- 楕円のサンプリング（描画用） ----
def sample_ellipse_points(xc, yc, a, b, theta, n=360):
    t = np.linspace(0, 2*np.pi, n)
    ct, st = np.cos(theta), np.sin(theta)
    cost, sint = np.cos(t), np.sin(t)
    x = xc + a*cost*ct - b*sint*st
    y = yc + a*cost*st + b*sint*ct
    return x, y

# ---- プロット & 保存 ----
def plot_ellipses_and_save(base_params, observed_param, pred_idx, angles_deg, probs,
                           out_path='ellipse_comparison.jpg'):

    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=160)

    # 参照楕円の描画
    colors = plt.cm.tab10.colors
    for i, p in enumerate(base_params):
        x, y = sample_ellipse_points(*p, n=720)
        lw = 2.5 if i == pred_idx else 1.5
        zorder = 2 if i == pred_idx else 1
        label = f" {angles_deg[i]}° (p={probs[i]:.3f})"
        ax.plot(x, y, color=colors[i % len(colors)], lw=lw, label=label, zorder=zorder)
        # 中心点
        ax.plot(p[0], p[1], 'o', color=colors[i % len(colors)], ms=4, alpha=0.7)

    # 観測楕円の描画（赤）
    xo, yo = sample_ellipse_points(*observed_param, n=720)
    ax.plot(xo, yo, color='crimson', lw=2.5, linestyle='--', label='obtain', zorder=3)
    ax.plot(observed_param[0], observed_param[1], 'o', color='crimson', ms=5, alpha=0.9)

    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, ls='--', alpha=0.3)
    ax.set_title('superposition of functions', fontsize=14)
    ax.set_xlabel('x [px]')
    ax.set_ylabel('y [px]')
    ax.legend(loc='best', fontsize=9)

    # 枠に少し余裕
    all_x = np.concatenate([sample_ellipse_points(*p, n=90)[0] for p in base_params] + [xo])
    all_y = np.concatenate([sample_ellipse_points(*p, n=90)[1] for p in base_params] + [yo])
    xmin, xmax = all_x.min(), all_x.max()
    ymin, ymax = all_y.min(), all_y.max()
    dx = (xmax - xmin) * 0.1 + 1
    dy = (ymax - ymin) * 0.1 + 1
    ax.set_xlim(xmin - dx, xmax + dx)
    ax.set_ylim(ymin - dy, ymax + dy)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
