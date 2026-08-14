# 🚲 자전거 대여량(cnt) 예측 분석

UCI Bike Sharing Dataset(`day.csv`, 2011~2012년 일별 자전거 대여 기록 731건)으로 날씨·계절·시간 요인이
자전거 대여량에 미치는 영향을 분석하고, 총 대여 건수(`cnt`)를 예측하는 회귀 모델을 만든 프로젝트다.

데이터 로드부터 품질 점검, EDA, 3개 모델 비교, 하이퍼파라미터 튜닝, 결과 해석까지 전 과정을
**[Claude Code](https://claude.com/product/claude-code)**(CLI 기반 AI 코딩 에이전트)와의 대화형 세션으로
수행했다. 이 저장소는 분석 결과뿐 아니라, **Claude Code를 이용해 데이터 분석 워크플로우를 어떻게
설계·실행·검증했는지**를 함께 보여주기 위해 정리했다.

> 실제 작업 과정: [`docs/CLAUDE_CODE_WORKFLOW.md`](./docs/CLAUDE_CODE_WORKFLOW.md) ·
> 원본 작업 타임라인: [`docs/worklog_2026-08-14.md`](./docs/worklog_2026-08-14.md) ·
> 상세 분석 리포트: [`REPORT.md`](./REPORT.md)

## 핵심 결과

동일한 입력 변수(11개, `casual`/`registered` 제외)와 동일한 train/test 분할(8:2, random_state=42)로
세 모델을 비교했다.

| 모델 | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| 선형회귀 | 831.3 | 617.4 | 0.828 |
| 랜덤포레스트 (n=300) | 674.2 | 426.2 | 0.887 |
| XGBoost (n=300) | 672.6 | 457.1 | 0.887 |
| **XGBoost (GridSearchCV 튜닝) — 최종 모델** | **656.2** | **443.0** | **0.893** |

- 트리 기반 모델이 선형회귀보다 뚜렷이 우수, 랜덤포레스트와 XGBoost는 거의 동률
- 최종 모델(XGBoost 튜닝) 변수 중요도 1위는 `yr`(35.1%), 2~3위는 `temp`(18.5%)·`season`(17.8%)
- ⚠️ `yr`은 2011/2012 두 값뿐인 더미변수라 트리 모델이 그 범위 밖(2013년 이후)으로 외삽하지 못함 —
  자세한 한계는 [REPORT.md #5](./REPORT.md#5-한계-및-향후-과제) 참고

## 주요 시각화

| 온도 vs 대여량 | 날씨등급별 대여량 |
|---|---|
| ![temp-cnt](./outputs/eda/temp_cnt_scatter.png) | ![weathersit-cnt](./outputs/eda/weathersit_cnt_boxplot.png) |

| 계절 × 요일 평균 대여량 | XGBoost(튜닝) 변수 중요도 |
|---|---|
| ![season-weekday heatmap](./outputs/eda/season_weekday_cnt_heatmap.png) | ![feature importance](./outputs/model/xgb_tuned_feature_importance.png) |

## Claude Code로 수행한 작업 과정과 역량

이 프로젝트는 단순히 "AI에게 분석을 맡긴" 것이 아니라, Claude Code를 도구로 활용해 아래를 직접 수행했다.

- **프로젝트 규칙 설계**: 작업 로그 형식·스크립트/산출물 관리 기준을 [`CLAUDE.md`](./CLAUDE.md)로 먼저
  문서화하고, 세션 내내 이 규칙에 따라 로그를 갱신하고 산출물을 분류했다.
- **방법론적 함정 사전 감지**: `casual + registered = cnt` 항등식으로 인한 데이터 누수를 모델 학습 전에
  먼저 짚어냈고, 랜덤포레스트/XGBoost 간 변수 중요도 1위가 다르게 나온 결과를 숨기지 않고 보고했다.
- **결과에 대한 비판적 해석**: `yr` 변수가 1위로 나온 것에 대해 "더미변수 특성상 외삽이 불가능해 미래
  예측에 그대로 쓰면 안 된다"는 한계를 사용자가 지적했고, 이를 워크로그와 리포트에 명시적으로 기록했다.
- **피드백 기반 리팩터링**: `outputs/` 폴더가 평평한 구조라 찾기 어렵다는 피드백을 받아 `quality/eda/model`
  하위 폴더로 재분류하고, 관련 스크립트를 일괄 수정한 뒤 재실행으로 결과가 그대로 재현되는지 검증했다.

실제 사례별 "Claude Code가 한 일"과 "사용자가 판단/결정한 일"을 표로 정리한 문서:
[`docs/CLAUDE_CODE_WORKFLOW.md`](./docs/CLAUDE_CODE_WORKFLOW.md)

## 프로젝트 구조

```
portfolio/
├── README.md                        # 이 파일 (프로젝트 개요)
├── REPORT.md                        # 상세 분석 리포트
├── CLAUDE.md                        # 이 프로젝트에서 사용한 Claude Code 작업 규칙
├── requirements.txt
├── data/
│   └── day.csv                      # UCI Bike Sharing Dataset (일별)
├── scripts/                         # 재실행 가능한 분석 파이프라인 (01~11 순서로 실행)
│   ├── 01_load_data.py              # 데이터 로드 및 기본 정보 확인
│   ├── 02_data_quality_check.py     # 결측치/중복값 점검
│   ├── 03_temp_cnt_scatter.py       # 온도-대여량 산점도
│   ├── 04_weathersit_cnt_boxplot.py # 날씨등급-대여량 박스플롯
│   ├── 05_season_weekday_cnt_heatmap.py  # 계절x요일 히트맵
│   ├── 06_linear_regression_cnt.py  # 선형회귀 (--include-leaky-features 옵션)
│   ├── 07_random_forest_regression_cnt.py  # 랜덤포레스트 (동일 옵션)
│   ├── 08_xgboost_regression_cnt.py # XGBoost (동일 옵션)
│   ├── 09_model_comparison_chart.py # 3개 모델 성능 비교 차트 (재학습 없음)
│   ├── 10_hyperparameter_tuning.py  # GridSearchCV 튜닝 (--model rf|xgb|both)
│   └── 11_xgboost_feature_importance_chart.py  # 최종 모델 변수 중요도 차트 (재학습 없음)
├── outputs/
│   ├── quality/                     # 결측치/중복값/컬럼정보/데이터사전
│   ├── eda/                         # EDA 시각화 (png)
│   └── model/                       # 모델 성능지표/계수/변수중요도(csv), 튜닝 파라미터(json), 차트(png)
└── docs/
    ├── CLAUDE_CODE_WORKFLOW.md      # Claude Code 활용 과정 상세 정리
    └── worklog_2026-08-14.md        # 원본 작업 타임라인 (가공 없이 보존)
```

## 재현 방법

```bash
pip install -r requirements.txt

python scripts/01_load_data.py
python scripts/02_data_quality_check.py
python scripts/03_temp_cnt_scatter.py
python scripts/04_weathersit_cnt_boxplot.py
python scripts/05_season_weekday_cnt_heatmap.py
python scripts/06_linear_regression_cnt.py
python scripts/07_random_forest_regression_cnt.py
python scripts/08_xgboost_regression_cnt.py
python scripts/09_model_comparison_chart.py
python scripts/10_hyperparameter_tuning.py --model both
python scripts/11_xgboost_feature_importance_chart.py
```

- 실행 환경: Python 3.14
- 각 스크립트는 프로젝트 루트(`portfolio/`) 기준 상대경로(`data/`, `outputs/`)를 사용하므로, `portfolio/`
  디렉터리 구조를 그대로 유지한 채 실행하면 된다.
- `06`/`07`/`08`은 `--include-leaky-features` 플래그로 데이터 누수 버전(참고용)도 재현할 수 있다.
- 차트의 한글 라벨은 Windows `Malgun Gothic` 폰트를 사용한다(`plt.rcParams["font.family"]`). macOS/Linux에서
  재현하려면 각 시각화 스크립트 상단의 폰트 설정을 `AppleGothic`, `NanumGothic` 등 보유 중인 한글 폰트로
  바꿔야 한다.

## 데이터 출처

Fanaee-T, H. and Gama, J., "Event labeling combining ensemble detectors and background knowledge",
Progress in Artificial Intelligence (2013), Springer Berlin Heidelberg.
[UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
