"""
날씨 등급(weathersit)별 총 대여 건수(cnt) 분포를 박스플롯으로 시각화한다.
weathersit는 순서형(ordinal) 변수이므로 단일 색조의 순서형(ordinal) 램프를 사용한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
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

# 순서형(ordinal) 램프: 단일 색조(blue) light -> dark, weathersit 등급이 나쁠수록 진하게
ORDINAL_STEPS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # step 250/400/550/700

WEATHERSIT_LABELS = {
    1: "1. 맑음/약간 흐림",
    2: "2. 안개/흐림",
    3: "3. 약한 눈·비",
    4: "4. 폭우/폭설 등",
}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_weathersit_cnt_boxplot(df: pd.DataFrame, out_path: Path):
    categories = sorted(df["weathersit"].unique())
    groups = [df.loc[df["weathersit"] == c, "cnt"] for c in categories]
    colors = [ORDINAL_STEPS[c - 1] for c in categories]
    labels = [f"{WEATHERSIT_LABELS[c]}\n(n={len(g)})" for c, g in zip(categories, groups)]

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bp = ax.boxplot(
        groups, patch_artist=True, widths=0.5,
        medianprops=dict(color=PRIMARY_INK, linewidth=2),
        whiskerprops=dict(color=BASELINE, linewidth=1.5),
        capprops=dict(color=BASELINE, linewidth=1.5),
        flierprops=dict(
            marker="o", markersize=4, markerfacecolor=MUTED_INK,
            markeredgecolor="none", alpha=0.6,
        ),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(0.85)

    ax.set_xticks(range(1, len(categories) + 1))
    ax.set_xticklabels(labels, fontsize=9, color=SECONDARY_INK)

    ax.set_title("날씨 등급별 자전거 대여량 분포", fontsize=14, color=PRIMARY_INK, pad=14, loc="left")
    ax.set_xlabel("날씨 등급 (weathersit)", fontsize=11, color=SECONDARY_INK)
    ax.set_ylabel("총 대여 건수 (cnt)", fontsize=11, color=SECONDARY_INK)

    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)

    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(BASELINE)

    ax.tick_params(colors=MUTED_INK, labelsize=9)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "weathersit_cnt_boxplot.png"
    plot_weathersit_cnt_boxplot(df, out_path)
    print(f"저장 완료: {out_path}")
