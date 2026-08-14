"""
온도(temp)와 총 대여 건수(cnt) 간의 관계를 산점도로 시각화한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "eda"

# 팔레트 (dataviz 스킬 reference/palette.md 기준, light mode)
SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES_1 = "#2a78d6"  # blue


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_temp_cnt_scatter(df: pd.DataFrame, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.scatter(
        df["temp"], df["cnt"],
        s=22, color=SERIES_1, alpha=0.55,
        edgecolors="none", linewidths=0,
    )

    # 추세선 (선형 회귀)
    coeffs = np.polyfit(df["temp"], df["cnt"], deg=1)
    x_line = np.linspace(df["temp"].min(), df["temp"].max(), 100)
    y_line = np.polyval(coeffs, x_line)
    ax.plot(x_line, y_line, color=SECONDARY_INK, linewidth=2, linestyle="--")

    ax.set_title("온도와 자전거 대여량의 관계", fontsize=14, color=PRIMARY_INK, pad=14, loc="left")
    ax.set_xlabel("정규화된 기온 (temp)", fontsize=11, color=SECONDARY_INK)
    ax.set_ylabel("총 대여 건수 (cnt)", fontsize=11, color=SECONDARY_INK)

    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)

    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(BASELINE)

    ax.tick_params(colors=MUTED_INK, labelsize=9)

    corr = df["temp"].corr(df["cnt"])
    ax.text(
        0.02, 0.96, f"상관계수 r = {corr:.2f}",
        transform=ax.transAxes, fontsize=10, color=MUTED_INK, va="top",
    )

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "temp_cnt_scatter.png"
    plot_temp_cnt_scatter(df, out_path)
    print(f"저장 완료: {out_path}")
