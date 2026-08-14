"""
day.csv를 이용해 총 대여 건수(cnt)를 예측하는 XGBoost 회귀 모델을 학습하고
성능지표(RMSE, MAE, R2)를 확인한다.
06_linear_regression_cnt.py, 07_random_forest_regression_cnt.py와 동일한 입력 변수 구성
및 train/test 분할(test_size=0.2, random_state=42)을 사용하여 세 모델의 성능을 직접
비교할 수 있도록 한다.

입력값: instant, dteday, cnt(타깃) 제외 나머지 컬럼
  - 기본값: casual, registered도 제외 (권장) — cnt = casual + registered라서
    이 둘을 입력에 포함하면 데이터 누수(data leakage) 상태가 되어 실질적인 예측 모델이 아니게 된다.
  - `--include-leaky-features` 옵션을 주면 casual/registered를 포함한
    (참고용, 데이터 누수 있는) 버전으로 학습한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import argparse
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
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
N_ESTIMATORS = 300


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

    model = XGBRegressor(
        n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    metrics = pd.DataFrame([{"RMSE": rmse, "MAE": mae, "R2": r2}])
    importances = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print(f"입력 변수({len(X.columns)}개): {list(X.columns)}")
    print(f"학습/테스트 분할: {len(X_train)} / {len(X_test)} (test_size={TEST_SIZE}, random_state={RANDOM_STATE})")
    print(f"모델: XGBRegressor(n_estimators={N_ESTIMATORS}, random_state={RANDOM_STATE})")
    print()
    print("[성능지표 (테스트셋 기준)]")
    print(metrics.to_string(index=False))
    print()
    print("[변수 중요도 (큰 순)]")
    print(importances.to_string(index=False))
    if include_leaky_features:
        print()
        print("주의: casual/registered를 입력에 포함하면 cnt=casual+registered 항등식 때문에")
        print("      RMSE/MAE가 0에 가깝고 R2가 1에 가깝게 나옴 (데이터 누수, 실질적 예측력 아님)")

    return metrics, importances


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-leaky-features", action="store_true",
        help="casual/registered를 입력에 포함 (참고용, 데이터 누수 있음)",
    )
    args = parser.parse_args()

    df = load_data()
    metrics, importances = train_and_evaluate(df, include_leaky_features=args.include_leaky_features)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_with_leakage" if args.include_leaky_features else ""
    metrics.to_csv(OUTPUT_DIR / f"xgb_model_metrics{suffix}.csv", index=False)
    importances.to_csv(OUTPUT_DIR / f"xgb_feature_importances{suffix}.csv", index=False)
