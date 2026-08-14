"""
cnt 예측 랜덤포레스트/XGBoost 모델의 하이퍼파라미터를 GridSearchCV로 튜닝한다.
06/07/08 스크립트와 동일한 입력 변수(11개, 누수 변수 casual/registered 제외) 및
train/test 분할(test_size=0.2, random_state=42)을 사용해, 튜닝 전(기본값) 대비
성능 개선 여부를 같은 테스트셋 기준으로 비교할 수 있게 한다.
학습 데이터(X_train, y_train)에 대해서만 5-fold 교차검증으로 탐색하고,
최종 성능은 별도로 떼어둔 테스트셋으로만 평가한다 (테스트셋은 튜닝에 사용하지 않음).
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "model"

TARGET = "cnt"
LEAKY_COLUMNS = ["casual", "registered"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SCORING = "neg_root_mean_squared_error"

PARAM_GRIDS = {
    "rf": {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 1.0],
    },
    "xgb": {
        "n_estimators": [200, 300, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    drop_columns = ["instant", "dteday", TARGET] + LEAKY_COLUMNS
    X = df.drop(columns=drop_columns)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return pd.DataFrame([{"RMSE": rmse, "MAE": mae, "R2": r2}])


def tune_model(model_key: str, base_estimator, X_train, y_train, X_test, y_test, feature_names):
    grid = GridSearchCV(
        base_estimator, PARAM_GRIDS[model_key],
        cv=CV_FOLDS, scoring=SCORING, n_jobs=-1, refit=True,
    )
    grid.fit(X_train, y_train)

    metrics = evaluate(grid.best_estimator_, X_test, y_test)
    importances = pd.DataFrame({
        "feature": feature_names,
        "importance": grid.best_estimator_.feature_importances_,
    }).sort_values("importance", ascending=False)

    print(f"=== {model_key.upper()} ===")
    print(f"탐색 조합 수: {len(grid.cv_results_['params'])} (cv={CV_FOLDS})")
    print(f"최적 하이퍼파라미터: {grid.best_params_}")
    print(f"CV 최적 RMSE: {-grid.best_score_:.2f}")
    print("[테스트셋 성능 (튜닝 후)]")
    print(metrics.to_string(index=False))
    print()

    return grid.best_params_, metrics, importances


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["rf", "xgb", "both"], default="both",
        help="튜닝할 모델 선택 (기본값: both)",
    )
    args = parser.parse_args()

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    feature_names = X_train.columns

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.model in ("rf", "both"):
        best_params, metrics, importances = tune_model(
            "rf", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            X_train, y_train, X_test, y_test, feature_names,
        )
        metrics.to_csv(OUTPUT_DIR / "rf_tuned_model_metrics.csv", index=False)
        importances.to_csv(OUTPUT_DIR / "rf_tuned_feature_importances.csv", index=False)
        (OUTPUT_DIR / "rf_tuned_best_params.json").write_text(
            json.dumps(best_params, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

    if args.model in ("xgb", "both"):
        best_params, metrics, importances = tune_model(
            "xgb", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            X_train, y_train, X_test, y_test, feature_names,
        )
        metrics.to_csv(OUTPUT_DIR / "xgb_tuned_model_metrics.csv", index=False)
        importances.to_csv(OUTPUT_DIR / "xgb_tuned_feature_importances.csv", index=False)
        (OUTPUT_DIR / "xgb_tuned_best_params.json").write_text(
            json.dumps(best_params, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
