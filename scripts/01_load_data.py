"""
day.csv 데이터를 로드하고 기본 정보(행렬 개수, 컬럼명, 데이터타입)를 출력한다.
원본 데이터는 읽기만 하며 수정하지 않는다.
"""
import sys
import pandas as pd
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "day.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "quality"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    n_rows, n_cols = df.shape
    print(f"행 개수: {n_rows}")
    print(f"열 개수: {n_cols}")
    print()
    print("컬럼별 이름 및 데이터타입:")
    info = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
    })
    print(info.to_string(index=False))
    return info


if __name__ == "__main__":
    df = load_data()
    info = summarize(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    info.to_csv(OUTPUT_DIR / "day_column_info.csv", index=False)
