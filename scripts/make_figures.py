from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# Clean font stack with Windows-safe fallback
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["IBM Plex Sans", "Lato", "Segoe UI", "Noto Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent.parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEMES = {
    "dark": {
        "bg": "#0E1116",
        "panel": "#131820",
        "grid": "#232B38",
        "spine": "#2E3748",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "sub": "#A0AAB6",
        "slate": "#4B5568",
        "slate_ghost": "#2A3241",
        "green": "#00E676",
        "green_ghost": "#0D3B26",
        "coral": "#FF5A36",
        "blue": "#6EA8FE",
        "heat_low": "#D94A38",
        "heat_mid": "#1F2633",
        "heat_high": "#00C864",
        "badge_bg": "#1A212C",
        "divider": "#3B4454",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "sub": "#64748B",
        "slate": "#5B6778",
        "slate_ghost": "#DCE3EC",
        "green": "#059669",
        "green_ghost": "#D1FAE5",
        "coral": "#E0482A",
        "blue": "#2563EB",
        "heat_low": "#E0482A",
        "heat_mid": "#F1F5F9",
        "heat_high": "#059669",
        "badge_bg": "#F1F5F9",
        "divider": "#CBD5E1",
    },
}


def relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def rgba_to_hex(rgba) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        int(round(rgba[0] * 255)),
        int(round(rgba[1] * 255)),
        int(round(rgba[2] * 255)),
    )


def make_fig1(theme_name: str = "dark") -> None:
    T = THEMES[theme_name]
    fig, ax = plt.subplots(figsize=(11.0, 5.75), dpi=300)
    fig.patch.set_facecolor(T["bg"])
    ax.set_facecolor(T["bg"])

    stages = [
        ("v0.3\nRandom Split", "homology leaked"),
        ("v0.4\nCluster CV", "ES leaked on x_val"),
        ("v0.4.9\nCatBoost Default", "leak-free ES, 28 feats"),
        ("v0.4.9\nNested LGBM", "5×3 CV, 28 feats"),
        ("v0.5\nLogReg + PLM", "5×5 CV, 31 feats*"),
    ]
    vals = [0.9301, 0.7622, 0.6519, 0.6644, 0.7736]
    base_floor = 0.50

    xs = np.arange(len(stages))
    bar_w = 0.58

    ax.yaxis.grid(True, color=T["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Random chance reference line with clean background mask
    ax.axhline(0.50, color=T["muted"], linestyle="--", linewidth=1.1, zorder=1, alpha=0.85)
    ax.text(
        4.43, 0.50, "Random\nchance\n(0.500)",
        fontsize=7.3, color=T["muted"], ha="left", va="center", style="italic",
        linespacing=1.15, zorder=5,
        bbox=dict(facecolor=T["bg"], edgecolor="none", pad=2.0),
    )

    ax.axvline(2.5, color=T["divider"], linestyle=":", linewidth=1.2, zorder=1)
    ax.text(
        1.0, 1.002, "PHASE 1  ·  LEAKAGE AUDIT  (−0.2782 bias removed)",
        fontsize=8.3, fontweight="bold", color=T["coral"], ha="center", va="bottom",
    )
    ax.text(
        3.5, 1.002, "PHASE 2  ·  MODELING & PLM FEATURE  (+0.1217 gain)",
        fontsize=8.3, fontweight="bold", color=T["green"], ha="center", va="bottom",
    )

    for i, val in enumerate(vals):
        if i == 0:
            ax.bar(
                xs[i], val - base_floor, bottom=base_floor, width=bar_w,
                color=T["slate"], edgecolor="none", zorder=3,
            )
            ax.plot([xs[i] - bar_w / 2, xs[i] + bar_w / 2], [val, val], color=T["text"], lw=1.6, zorder=4)
            ax.text(
                xs[i], val + 0.014, "APPARENT\nBASELINE",
                fontsize=7.0, fontweight="bold", color=T["sub"], ha="center", va="bottom",
                linespacing=1.15,
            )
        else:
            prev = vals[i - 1]
            delta = val - prev
            delta_color = T["green"] if delta >= 0 else T["coral"]
            lower_end = min(prev, val)
            ghost_color = T["green_ghost"] if i == len(vals) - 1 else T["slate_ghost"]

            ax.plot(
                [xs[i - 1] + bar_w / 2, xs[i] - bar_w / 2],
                [prev, prev], color=T["divider"], linestyle="--", linewidth=1.0, zorder=2,
            )
            ax.bar(
                xs[i], lower_end - base_floor, bottom=base_floor, width=bar_w,
                color=ghost_color, edgecolor="none", zorder=2.5,
            )
            ax.bar(
                xs[i], abs(delta), bottom=lower_end, width=bar_w,
                color=delta_color, edgecolor=T["bg"], linewidth=0.6, zorder=3.5,
            )

            cap_col = T["green"] if i == len(vals) - 1 else T["text"]
            cap_lw = 2.2 if i == len(vals) - 1 else 1.5
            ax.plot([xs[i] - bar_w / 2, xs[i] + bar_w / 2], [val, val], color=cap_col, lw=cap_lw, zorder=4)

            if i == len(vals) - 1:
                rect = mpatches.Rectangle(
                    (xs[i] - bar_w / 2, base_floor), bar_w, val - base_floor,
                    fill=False, edgecolor=T["green"], linewidth=1.2, alpha=0.65, zorder=3.8,
                )
                ax.add_patch(rect)

            ax.text(
                xs[i], max(prev, val) + 0.014, f"{delta:+.4f}",
                fontsize=9.5, fontweight="bold", color=delta_color,
                ha="center", va="bottom", fontfamily="monospace",
            )

        ax.text(
            xs[i], 0.562, f"{val:.4f}",
            fontsize=10.5, fontweight="bold", color="#FFFFFF" if i == 0 else T["text"],
            ha="center", va="center", zorder=5, fontfamily="monospace",
        )

    ax.set_xlim(-0.56, 4.78)
    ax.set_ylim(0.468, 1.035)
    ax.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax.set_yticklabels(["0.50", "0.60", "0.70", "0.80", "0.90", "1.00"], fontsize=9.2, color=T["muted"], fontfamily="monospace")
    ax.set_ylabel("Validation / Outer AUROC", fontsize=10.0, fontweight="bold", color=T["text"], labelpad=8)

    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in stages], fontsize=9.3, fontweight="bold", color=T["text"])
    ax.tick_params(axis="x", length=0, pad=9)
    ax.tick_params(axis="y", length=0, pad=6)

    for i, (_, sub) in enumerate(stages):
        ax.text(
            xs[i], -0.145, sub, transform=ax.get_xaxis_transform(),
            fontsize=7.6, color=T["sub"], ha="center", va="top", style="italic",
        )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(T["spine"])
        ax.spines[spine].set_linewidth(0.9)

    fig.text(
        0.072, 0.935,
        "From Inflated CV to Honest Generalization: Leakage Audit & v0.5 Recovery",
        fontsize=13.5, fontweight="bold", color=T["text"], ha="left", va="top",
    )
    fig.text(
        0.072, 0.888,
        "EGFR binder prediction (n = 376 cleaned sequences, 55 positives [14.6%])  ·  Coral = inflation removed  ·  Green = real gain",
        fontsize=9.1, color=T["muted"], ha="left", va="top",
    )
    fig.text(
        0.072, 0.024,
        "*v0.5 switches to 5×5 Repeated Cluster CV (25 folds, 100% x_train), regularized LogReg (C=0.05), and length-normalized esm_pll_per_res (31 feats, no mw).  "
        "Axes zoomed to 0.47–1.00.",
        fontsize=7.2, color=T["sub"], ha="left", va="bottom",
    )

    plt.subplots_adjust(left=0.075, right=0.968, top=0.815, bottom=0.175)
    out_path = OUT_DIR / f"leakage_audit_progression_{theme_name}.png"
    fig.savefig(out_path, dpi=300, facecolor=T["bg"])
    plt.close(fig)
    print(f"Saved: {out_path}")


def make_fig2(theme_name: str = "dark") -> None:
    T = THEMES[theme_name]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 5.45), dpi=300,
        gridspec_kw={"width_ratios": [1.02, 1.24], "wspace": 0.29},
    )
    fig.patch.set_facecolor(T["bg"])

    # Panel A: ID vs OOD Slope Chart
    ax1.set_facecolor(T["bg"])
    regimes = [
        "5×5 Cluster CV\n(In-Distribution)",
        "Username 5-Fold\n(Unseen Teams)",
        "Length Regime OOD\n(Unseen Scaffolds)",
    ]
    x_pos = np.array([0.0, 1.0, 2.0])
    y_31 = np.array([0.7736, 0.7181, 0.6767])
    y_4 = np.array([0.7410, 0.7504, 0.7312])

    ax1.yaxis.grid(True, color=T["grid"], linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.axvspan(0.5, 2.38, color=T["panel"], alpha=0.85, zorder=0)
    ax1.axvline(0.5, color=T["divider"], linestyle=":", linewidth=1.1, zorder=1)
    ax1.text(0.0, 0.822, "ID", fontsize=7.6, fontweight="bold", color=T["sub"], ha="center", va="bottom")
    ax1.text(1.42, 0.822, "OUT-OF-DISTRIBUTION (OOD)", fontsize=7.4, fontweight="bold", color=T["sub"], ha="center", va="bottom")

    ax1.plot(
        x_pos, y_31, color=T["blue"], linewidth=2.6, zorder=3,
        marker="o", markersize=9.2, markerfacecolor=T["blue"], markeredgecolor=T["bg"], markeredgewidth=1.6,
        label="all_pllpr_no_mw_31 (31 feats)",
    )
    ax1.plot(
        x_pos, y_4, color=T["green"], linewidth=2.8, zorder=4,
        marker="o", markersize=9.8, markerfacecolor=T["green"], markeredgecolor=T["bg"], markeredgewidth=1.6,
        label="struct_pllpr_4 (4 feats)",
    )

    for i, (off31, off4) in enumerate([(0.0115, -0.0175), (-0.0175, 0.0115), (-0.0175, 0.0115)]):
        ax1.text(
            x_pos[i], y_31[i] + off31, f"{y_31[i]:.4f}",
            fontsize=8.8, fontweight="bold", color=T["blue"], ha="center",
            va="bottom" if off31 > 0 else "top", fontfamily="monospace",
        )
        ax1.text(
            x_pos[i], y_4[i] + off4, f"{y_4[i]:.4f}",
            fontsize=8.8, fontweight="bold", color=T["green"], ha="center",
            va="bottom" if off4 > 0 else "top", fontfamily="monospace",
        )

    ax1.text(2.075, y_4[2], "−0.010\nvs ID", fontsize=7.3, fontweight="bold", color=T["green"], ha="left", va="center", linespacing=1.15)
    ax1.text(2.075, y_31[2], "−0.097\nvs ID", fontsize=7.3, fontweight="bold", color=T["coral"], ha="left", va="center", linespacing=1.15)

    ax1.set_xlim(-0.32, 2.38)
    ax1.set_ylim(0.615, 0.835)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(regimes, fontsize=8.4, fontweight="bold", color=T["text"])
    ax1.set_yticks([0.65, 0.70, 0.75, 0.80])
    ax1.set_yticklabels(["0.65", "0.70", "0.75", "0.80"], fontsize=8.8, color=T["muted"], fontfamily="monospace")
    ax1.set_ylabel("Mean AUROC (LogReg, C=0.05)", fontsize=9.5, fontweight="bold", color=T["text"], labelpad=6)
    ax1.tick_params(axis="both", length=0, pad=7)

    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax1.spines[spine].set_color(T["spine"])

    leg = ax1.legend(
        loc="lower left", frameon=True, facecolor=T["badge_bg"], edgecolor=T["spine"],
        fontsize=7.8, borderpad=0.55, handlelength=2.0,
    )
    for txt in leg.get_texts():
        txt.set_color(T["text"])

    # Panel B: Diverging Heatmap (Table 4D)
    ax2.set_facecolor(T["bg"])
    rows = [
        "short ≤ 80 aa\n(n=189, 28 pos)",
        "med 81–160 aa\n(n=120, 8 pos*)",
        "long > 160 aa\n(n=67, 19 pos)",
    ]
    cols = [
        "−pae_inter.\n(1 − AUROC)",
        "iptm",
        "plddt",
        "esm_pll\n(raw sum)",
        "esm_pll\nper residue",
    ]
    mat = np.array([
        [0.753, 0.732, 0.721, 0.681, 0.805],
        [0.401, 0.506, 0.517, 0.579, 0.636],
        [0.650, 0.662, 0.589, 0.627, 0.678],
    ])
    sub_notes = {(0, 0): "raw 0.247", (1, 0): "raw 0.599", (2, 0): "raw 0.350"}

    cmap = LinearSegmentedColormap.from_list("bio_div", [T["heat_low"], T["heat_mid"], T["heat_high"]])
    norm = TwoSlopeNorm(vmin=0.35, vcenter=0.50, vmax=0.82)
    im = ax2.imshow(mat, cmap=cmap, norm=norm, aspect="auto", zorder=1)

    ax2.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax2.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax2.grid(which="minor", color=T["bg"], linestyle="-", linewidth=3.0, zorder=2)
    ax2.tick_params(which="minor", bottom=False, left=False)

    for r in range(len(rows)):
        for c in range(len(cols)):
            v = mat[r, c]
            lum = relative_luminance(rgba_to_hex(cmap(norm(v))))
            txt_col = "#0E1116" if lum > 0.36 else "#FFFFFF"
            sub_col = "#1E293B" if lum > 0.36 else "#E2E8F0"
            y_shift = -0.09 if (r, c) in sub_notes else 0.0
            ax2.text(c, r + y_shift, f"{v:.3f}", fontsize=10.2, fontweight="bold", color=txt_col, ha="center", va="center", zorder=4, fontfamily="monospace")
            if (r, c) in sub_notes:
                ax2.text(c, r + 0.19, sub_notes[(r, c)], fontsize=6.8, color=sub_col, ha="center", va="center", zorder=4, style="italic")

    ax2.set_xlim(-0.54, 4.54)
    ax2.set_ylim(2.54, -0.54)

    ax2.add_patch(mpatches.Rectangle((-0.46, 0.54), 2.92, 0.92, fill=False, edgecolor=T["coral"], linewidth=1.8, linestyle="--", zorder=5, clip_on=False))
    ax2.add_patch(mpatches.Rectangle((3.54, -0.46), 0.92, 2.92, fill=False, edgecolor=T["green"], linewidth=1.8, linestyle="-", zorder=5, clip_on=False))

    ax2.text(1.0, -0.60, "AlphaFold collapse on VHH/nanobody", fontsize=7.3, fontweight="bold", color=T["coral"], ha="center", va="bottom")
    ax2.text(4.0, -0.60, "Best overall", fontsize=7.3, fontweight="bold", color=T["green"], ha="center", va="bottom")

    ax2.set_xticks(np.arange(len(cols)))
    ax2.set_xticklabels(cols, fontsize=8.0, fontweight="bold", color=T["text"])
    ax2.set_yticks(np.arange(len(rows)))
    ax2.set_yticklabels(rows, fontsize=8.2, fontweight="bold", color=T["text"])
    ax2.tick_params(axis="both", length=0, pad=7)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax2, orientation="horizontal", fraction=0.055, pad=0.22, aspect=34)
    cbar.set_ticks([0.35, 0.50, 0.65, 0.80])
    cbar.set_ticklabels(["0.35\n(inverted)", "0.50\n(chance)", "0.65\n(signal)", "0.80\n(strong)"])
    cbar.ax.tick_params(labelsize=7.3, colors=T["muted"], length=0, pad=4)
    cbar.outline.set_edgecolor(T["spine"])
    cbar.outline.set_linewidth(0.7)

    fig.subplots_adjust(left=0.068, right=0.975, top=0.765, bottom=0.205)
    pos1, pos2 = ax1.get_position(), ax2.get_position()
    fig.text(pos1.x0, 0.830, "A.  In-Distribution vs. OOD Crossover", fontsize=10.8, fontweight="bold", color=T["text"], ha="left", va="bottom")
    fig.text(pos2.x0, 0.830, "B.  Standalone Signal by Length Regime (Directional AUROC)", fontsize=10.8, fontweight="bold", color=T["text"], ha="left", va="bottom")

    fig.text(0.055, 0.942, "Why 4 Physical/PLM Features Generalize Better Out-of-Distribution", fontsize=13.5, fontweight="bold", color=T["text"], ha="left", va="top")
    fig.text(0.055, 0.892, "31 features win inside known clusters, while compact physical/PLM descriptors stay stable on unseen teams & nanobody-length scaffolds", fontsize=9.0, color=T["muted"], ha="left", va="top")
    fig.text(0.055, 0.025, "*Caveat: med 81–160 aa bucket contains only 8 positives (wide CI).  Panel B shows non-NaN standalone AUROC (n = 374); pae_interaction inverted (1 − AUROC) so higher = stronger signal.", fontsize=7.1, color=T["sub"], ha="left", va="bottom")

    out_path = OUT_DIR / f"ood_nanobody_audit_{theme_name}.png"
    fig.savefig(out_path, dpi=300, facecolor=T["bg"])
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    for theme in ("dark", "light"):
        make_fig1(theme)
        make_fig2(theme)