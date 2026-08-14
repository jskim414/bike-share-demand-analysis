"""
XGBoost(튜닝) 모델의 변수 중요도(feature importance)를 정리하고 가로 막대그래프로 시각화한다.
10_hyperparameter_tuning.py가 생성한 outputs/model/xgb_tuned_feature_importances.csv를 읽어서 그린다
(모델을 다시 학습하지 않고 기존 산출물만 사용).
원본 데이터는 읽지 않는다.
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
IMPORTANCE_FILE = MODEL_DIR / "xgb_tuned_feature_importances.csv"

# 팔레트 (dataviz 스킬 reference/palette.md 기준, light mode)
SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
AQUA = "#1baf7a"  # categorical slot 3 - 이전 모델 비교 차트에서 XGBoost에 지정한 색과 동일하게 유지

FEATURE_LABELS_KO = {
    "yr": "연도 (yr)",
    "temp": "온도 (temp)",
    "season": "계절 (season)",
    "atemp": "체감온도 (atemp)",
    "weathersit": "날씨 등급 (weathersit)",
    "hum": "습도 (hum)",
    "mnth": "월 (mnth)",
    "weekday": "요일 (weekday)",
    "windspeed": "풍속 (windspeed)",
    "workingday": "근무일 여부 (workingday)",
    "holiday": "공휴일 여부 (holiday)",
}


def load_importances(path: Path = IMPORTANCE_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["share_pct"] = df["importance"] / df["importance"].sum() * 100
    df["label_ko"] = df["feature"].map(FEATURE_LABELS_KO).fillna(df["feature"])
    return df


def plot_feature_importance(df: pd.DataFrame, out_path: Path):
    plot_df = df.sort_values("importance", ascending=True)  # barh는 아래->위로 그리므로 오름차순 정렬

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bars = ax.barh(plot_df["label_ko"], plot_df["importance"], color=AQUA, height=0.6, zorder=3)

    xmax = plot_df["importance"].max()
    ax.set_xlim(0, xmax * 1.2)

    for bar, val, pct in zip(bars, plot_df["importance"], plot_df["share_pct"]):
        ax.text(
            bar.get_width() + xmax * 0.02, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f} ({pct:.1f}%)",
            va="center", ha="left", fontsize=9.5, color=PRIMARY_INK,
        )

    ax.set_title(
        "XGBoost(튜닝) 변수 중요도 — 총 대여 건수(cnt) 예측",
        fontsize=14, color=PRIMARY_INK, pad=14, loc="left",
    )
    ax.set_xlabel("중요도 (feature_importances_)", fontsize=11, color=SECONDARY_INK)

    ax.grid(axis="x", color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)

    for spine_name in ("top", "right", "left"):
        ax.spines[spine_name].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    ax.tick_params(axis="y", colors=PRIMARY_INK, labelsize=10.5)
    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=9)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load_importances()
    print(df[["feature", "importance", "share_pct"]].to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "xgb_tuned_feature_importance.png"
    plot_feature_importance(df, out_path)
    print(f"저장 완료: {out_path}")
