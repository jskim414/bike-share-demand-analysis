"""
day.csv의 데이터 품질을 점검한다.
1) 컬럼별 결측치 개수/비율
2) 중복값 (전체 행 완전 중복 + 고유해야 할 키 컬럼(instant, dteday) 기준 중복)
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import pandas as pd
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "quality"
KEY_COLUMNS = ["instant", "dteday"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def check_missing(df: pd.DataFrame) -> pd.DataFrame:
    n_missing = df.isnull().sum()
    pct_missing = (n_missing / len(df) * 100).round(2)
    result = pd.DataFrame({
        "column": df.columns,
        "n_missing": n_missing.values,
        "pct_missing": pct_missing.values,
    })

    print("[결측치]")
    print(result.to_string(index=False))
    total_missing = n_missing.sum()
    print("결측치 없음." if total_missing == 0 else f"총 결측치 개수: {total_missing}")

    return result


def check_duplicates(df: pd.DataFrame) -> dict:
    full_dup_mask = df.duplicated(keep=False)
    full_dup = df[full_dup_mask]

    print("\n[중복값]")
    print(f"전체 컬럼 기준 완전 중복 행 개수: {full_dup_mask.sum()}")

    key_dup_frames = {}
    for col in KEY_COLUMNS:
        if col not in df.columns:
            continue
        dup_mask = df[col].duplicated(keep=False)
        key_dup_frames[col] = df[dup_mask]
        print(f"'{col}' 컬럼 기준 중복 값 개수: {dup_mask.sum()}")

    if full_dup_mask.sum() == 0 and all(v.empty for v in key_dup_frames.values()):
        print("중복값 없음.")

    return {"full": full_dup, **key_dup_frames}


if __name__ == "__main__":
    df = load_data()
    print(f"전체 행 개수: {len(df)}\n")

    missing_result = check_missing(df)
    dup_results = check_duplicates(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    missing_result.to_csv(OUTPUT_DIR / "day_missing_values.csv", index=False)
    for name, frame in dup_results.items():
        frame.to_csv(OUTPUT_DIR / f"day_duplicates_{name}.csv", index=False)
