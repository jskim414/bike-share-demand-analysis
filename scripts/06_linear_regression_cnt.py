"""
day.csv를 이용해 총 대여 건수(cnt)를 예측하는 선형회귀 모델을 학습하고
성능지표(RMSE, MAE, R2)를 확인한다.

입력값: instant, dteday, cnt(타깃) 제외 나머지 컬럼
  - 기본값: casual, registered도 제외 (권장) — cnt = casual + registered라서
    이 둘을 입력에 포함하면 사실상 항등식(덧셈)만으로 100%에 가깝게 예측되는
    데이터 누수(data leakage) 상태가 되어 실질적인 예측 모델이 아니게 된다.
  - `--include-leaky-features` 옵션을 주면 casual/registered를 포함한
    (참고용, 데이터 누수 있는) 버전으로 학습한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import argparse
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

TARGET = "cnt"
LEAKY_COLUMNS = ["casual", "registered"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def train_and_evaluate(df: pd.DataFrame, include_leaky_features: bool = False):
    drop_columns = ["instant", "dteday", TARGET]
    if not include_leaky_features:
        drop_columns += LEAKY_COLUMNS

    X = df.drop(columns=drop_columns)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    metrics = pd.DataFrame([{"RMSE": rmse, "MAE": mae, "R2": r2}])
    coefficients = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_,
    }).sort_values("coefficient", key=abs, ascending=False)

    print(f"입력 변수({len(X.columns)}개): {list(X.columns)}")
    print(f"학습/테스트 분할: {len(X_train)} / {len(X_test)} (test_size={TEST_SIZE}, random_state={RANDOM_STATE})")
    print()
    print("[성능지표 (테스트셋 기준)]")
    print(metrics.to_string(index=False))
    print()
    print("[회귀계수 (절대값 큰 순)]")
    print(coefficients.to_string(index=False))
    if include_leaky_features:
        print()
        print("주의: casual/registered를 입력에 포함하면 cnt=casual+registered 항등식 때문에")
        print("      RMSE/MAE가 0에 가깝고 R2가 1에 가깝게 나옴 (데이터 누수, 실질적 예측력 아님)")

    return metrics, coefficients


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-leaky-features", action="store_true",
        help="casual/registered를 입력에 포함 (참고용, 데이터 누수 있음)",
    )
    args = parser.parse_args()

    df = load_data()
    metrics, coefficients = train_and_evaluate(df, include_leaky_features=args.include_leaky_features)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_with_leakage" if args.include_leaky_features else ""
    metrics.to_csv(OUTPUT_DIR / f"model_metrics{suffix}.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / f"model_coefficients{suffix}.csv", index=False)
