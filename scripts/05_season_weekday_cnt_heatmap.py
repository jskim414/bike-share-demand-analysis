"""
계절(season) x 요일(weekday) 조합별 평균 대여 건수(cnt)를 히트맵으로 시각화한다.
season, weekday 모두 범주형이므로 매트릭스 형태(히트맵)를 사용하고,
색상은 대여량 크기를 나타내는 단일 색조(sequential blue) 램프를 적용한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
BASELINE = "#c3c2b7"

# sequential blue 램프 (step 100 -> 700, 연속형 매트릭스용)
SEQUENTIAL_BLUE_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]

SEASON_LABELS = {1: "봄", 2: "여름", 3: "가을", 4: "겨울"}
WEEKDAY_LABELS = {0: "일", 1: "월", 2: "화", 3: "수", 4: "목", 5: "금", 6: "토"}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _text_color_for(rgba) -> str:
    r, g, b = rgba[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return PRIMARY_INK if luminance > 0.6 else "#ffffff"


def plot_season_weekday_heatmap(df: pd.DataFrame, out_path: Path):
    pivot = df.pivot_table(index="season", columns="weekday", values="cnt", aggfunc="mean")
    pivot = pivot.reindex(index=sorted(SEASON_LABELS), columns=sorted(WEEKDAY_LABELS))

    cmap = LinearSegmentedColormap.from_list("blue_sequential", SEQUENTIAL_BLUE_STEPS)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([WEEKDAY_LABELS[c] for c in pivot.columns], fontsize=10, color=SECONDARY_INK)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([SEASON_LABELS[i] for i in pivot.index], fontsize=10, color=SECONDARY_INK)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            rgba = im.cmap(im.norm(value))
            ax.text(
                j, i, f"{value:,.0f}",
                ha="center", va="center", fontsize=9,
                color=_text_color_for(rgba),
            )

    ax.set_title("계절 x 요일별 평균 자전거 대여량", fontsize=14, color=PRIMARY_INK, pad=14, loc="left")
    ax.set_xlabel("요일", fontsize=11, color=SECONDARY_INK)
    ax.set_ylabel("계절", fontsize=11, color=SECONDARY_INK, rotation=0, ha="right", va="center", labelpad=10)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED_INK, length=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.set_title("평균 대여\n건수 (cnt)", fontsize=9, color=SECONDARY_INK, pad=10, loc="left")
    cbar.ax.tick_params(colors=MUTED_INK, labelsize=8)
    cbar.outline.set_edgecolor(BASELINE)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "season_weekday_cnt_heatmap.png"
    plot_season_weekday_heatmap(df, out_path)
    print(f"저장 완료: {out_path}")
