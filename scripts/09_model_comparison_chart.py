"""
cnt 예측 3개 모델(선형회귀/랜덤포레스트/XGBoost)의 성능지표(RMSE, MAE, R2)를
막대그래프(소형 다중, small multiples)로 비교 시각화한다.
06/07/08 스크립트가 생성한 outputs/model/*.csv (누수 변수 제외 버전)를 읽어서 그린다.
원본 데이터는 읽지 않으며, 기존 모델 산출물(csv)만 읽어 시각화한다.
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

# 팔레트 (dataviz 스킬 reference/palette.md 기준, light mode, categorical slot 1/2/3)
SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

MODELS = [
    {"name": "선형회귀", "file": "model_metrics.csv", "color": "#2a78d6"},       # categorical slot 1 blue
    {"name": "랜덤포레스트", "file": "rf_model_metrics.csv", "color": "#eb6834"},  # categorical slot 2 orange
    {"name": "XGBoost", "file": "xgb_model_metrics.csv", "color": "#1baf7a"},     # categorical slot 3 aqua
]

METRICS = [
    {"key": "RMSE", "title": "RMSE (낮을수록 좋음)", "fmt": "{:,.0f}"},
    {"key": "MAE", "title": "MAE (낮을수록 좋음)", "fmt": "{:,.0f}"},
    {"key": "R2", "title": "R² (높을수록 좋음)", "fmt": "{:.3f}"},
]


def load_metrics() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        df = pd.read_csv(MODEL_DIR / m["file"])
        row = df.iloc[0].to_dict()
        row["model"] = m["name"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def plot_model_comparison(metrics_df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    names = [m["name"] for m in MODELS]
    colors = [m["color"] for m in MODELS]

    for ax, metric in zip(axes, METRICS):
        values = [metrics_df.loc[n, metric["key"]] for n in names]
        ax.set_facecolor(SURFACE)

        bars = ax.bar(names, values, color=colors, width=0.55, edgecolor="none", zorder=3)

        ymax = max(values)
        ax.set_ylim(0, ymax * 1.18)

        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + ymax * 0.025,
                metric["fmt"].format(v),
                ha="center", va="bottom", fontsize=10, color=PRIMARY_INK,
            )

        ax.set_title(metric["title"], fontsize=11.5, color=PRIMARY_INK, pad=10)
        ax.grid(axis="y", color=GRIDLINE, linewidth=1, zorder=0)
        ax.set_axisbelow(True)

        for spine_name in ("top", "right", "left"):
            ax.spines[spine_name].set_visible(False)
        ax.spines["bottom"].set_color(BASELINE)

        ax.tick_params(axis="x", colors=SECONDARY_INK, labelsize=10)
        ax.tick_params(axis="y", colors=MUTED_INK, labelsize=8.5)

    fig.suptitle(
        "cnt 예측 모델 성능 비교 (테스트셋, 동일 train/test 분할)",
        fontsize=14.5, color=PRIMARY_INK, x=0.02, ha="left", y=1.02,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    metrics_df = load_metrics()
    print(metrics_df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "model_comparison_metrics.png"
    plot_model_comparison(metrics_df, out_path)
    print(f"저장 완료: {out_path}")
