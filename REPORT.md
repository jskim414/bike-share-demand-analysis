# 상세 분석 리포트 — 자전거 대여량(cnt) 예측

UCI Bike Sharing Dataset(`data/day.csv`)을 이용해 날씨·계절·시간 요인으로 하루 총 자전거 대여 건수(`cnt`)를
예측하는 회귀 분석 리포트다. 데이터 확인부터 품질 점검, EDA, 3개 모델 비교, 하이퍼파라미터 튜닝, 결과 해석
순서로 정리했다. 모든 수치는 `scripts/`의 재현 가능한 스크립트를 실제로 실행해 얻은 결과이며, `outputs/`에
동일한 산출물(csv/png)이 남아 있다.

## 1. 데이터 개요

- 파일: `data/day.csv` (UCI Bike Sharing Dataset, 일별 집계)
- 크기: 731행 × 16열 (2011-01-01 ~ 2012-12-31, 2년치 일별 기록)
- 타깃: `cnt` (총 대여 건수) = `casual`(비회원) + `registered`(회원)

| 컬럼 | 타입 | 설명 |
|---|---|---|
| instant | int64 | 레코드 순번 |
| dteday | object | 날짜 (YYYY-MM-DD) |
| season | int64 | 계절 (1=봄, 2=여름, 3=가을, 4=겨울) |
| yr | int64 | 연도 (0=2011년, 1=2012년) |
| mnth | int64 | 월 (1~12) |
| holiday | int64 | 공휴일 여부 (0/1) |
| weekday | int64 | 요일 (0=일요일~6=토요일) |
| workingday | int64 | 근무일 여부 (0/1) |
| weathersit | int64 | 날씨 상태 (1=맑음~4=폭우/폭설) |
| temp | float64 | 정규화된 기온 (원래 범위 -8~39도) |
| atemp | float64 | 정규화된 체감온도 (원래 범위 -16~50도) |
| hum | float64 | 정규화된 습도 (0~1) |
| windspeed | float64 | 정규화된 풍속 (0~1) |
| casual | int64 | 비회원 대여 건수 |
| registered | int64 | 회원 대여 건수 |
| cnt | int64 | 총 대여 건수 (타깃) |

전체 데이터 사전: [`outputs/quality/day_data_dictionary.csv`](./outputs/quality/day_data_dictionary.csv)
(생성: [`scripts/01_load_data.py`](./scripts/01_load_data.py))

## 2. 데이터 품질 점검

[`scripts/02_data_quality_check.py`](./scripts/02_data_quality_check.py)로 결측치와 중복값을 점검했다.

- **결측치**: 16개 컬럼 전부 0건 (731행 기준)
- **완전 중복 행**: 0건
- **키 컬럼 중복**(`instant`, `dteday` 각각): 0건

→ 별도 결측치 대체나 중복 제거 없이 바로 EDA/모델링에 사용 가능한 상태였다.
(산출물: `outputs/quality/day_missing_values.csv`, `day_duplicates_*.csv`)

## 3. 탐색적 데이터 분석 (EDA)

### 3.1 온도 vs 대여량

![온도-대여량 산점도](./outputs/eda/temp_cnt_scatter.png)

`temp`와 `cnt`의 상관계수는 **r = 0.63** (중간~강한 양의 상관). 다만 고온 구간(temp > 0.7, 대략 섭씨
27도 이상)에서는 대여량이 정체되거나 오히려 소폭 감소하는 경향이 관찰됐다 — 더운 날씨가 자전거 이용을
오히려 억제할 수 있음을 시사한다.
(스크립트: [`scripts/03_temp_cnt_scatter.py`](./scripts/03_temp_cnt_scatter.py))

### 3.2 날씨 등급 vs 대여량

![날씨등급별 박스플롯](./outputs/eda/weathersit_cnt_boxplot.png)

`weathersit`(날씨 등급)는 데이터에 1(맑음, n=463) / 2(안개·흐림, n=247) / 3(약한 눈·비, n=21)만 존재하며,
4(폭우/폭설급 악천후)에 해당하는 날은 2년치 기록에 없었다. 날씨가 나쁠수록 대여량 중앙값이 뚜렷하게
감소한다: 1등급 ≈4,850건 → 2등급 ≈4,050건 → 3등급 ≈1,800건.
(스크립트: [`scripts/04_weathersit_cnt_boxplot.py`](./scripts/04_weathersit_cnt_boxplot.py))

### 3.3 계절 × 요일 조합

![계절x요일 히트맵](./outputs/eda/season_weekday_cnt_heatmap.png)

계절별 평균 대여량은 가을(≈5,585) > 여름(≈4,996) ≈ 겨울(≈4,759) > 봄(≈2,610) 순이었다. 같은 계절 안에서
요일 간 차이는 계절 간 차이보다 작아, 대여량은 요일보다 계절적 요인의 영향을 더 크게 받는 것으로 보인다.
(스크립트: [`scripts/05_season_weekday_cnt_heatmap.py`](./scripts/05_season_weekday_cnt_heatmap.py))

## 4. 모델링

### 4.1 데이터 누수(data leakage) 주의사항

`cnt = casual + registered`이므로 `casual`, `registered`를 입력 변수에 포함하면 모델이 사실상 덧셈만
학습하는 셈이 되어 RMSE·MAE≈0, R²=1.0이라는 무의미한 결과가 나온다. 이 사실을 모델 학습 전에 먼저
확인했고, 실질적인 모델은 **`instant`, `dteday`, `cnt`(타깃), `casual`, `registered`를 제외한 11개 변수**
(`season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`,
`windspeed`)만 사용한다. 참고용 누수 버전 결과는 `outputs/model/*_with_leakage.csv`에 남겨 두었다.

### 4.2 베이스라인 3개 모델 비교

세 모델 모두 동일한 입력 변수·동일한 `train_test_split(test_size=0.2, random_state=42)`(학습 584행 /
테스트 147행)로 학습해 공정하게 비교했다.

| 모델 | RMSE ↓ | MAE ↓ | R² ↑ | 스크립트 |
|---|---:|---:|---:|---|
| 선형회귀 | 831.3 | 617.4 | 0.828 | [`06_linear_regression_cnt.py`](./scripts/06_linear_regression_cnt.py) |
| 랜덤포레스트 (n_estimators=300) | 674.2 | 426.2 | 0.887 | [`07_random_forest_regression_cnt.py`](./scripts/07_random_forest_regression_cnt.py) |
| XGBoost (n_estimators=300) | 672.6 | 457.1 | 0.887 | [`08_xgboost_regression_cnt.py`](./scripts/08_xgboost_regression_cnt.py) |

![모델 성능 비교](./outputs/model/model_comparison_metrics.png)

- 트리 기반 두 모델(랜덤포레스트/XGBoost)이 선형회귀보다 뚜렷하게 우수하며, 서로는 거의 동률이다
  (RMSE는 XGBoost가, MAE는 랜덤포레스트가 근소하게 앞섬).
- **선형회귀 계수**(절대값 큰 순): `atemp`(+3488) > `temp`(+2097) > `windspeed`(-2081) > `yr`(+2024) >
  `hum`(-865) > `weathersit`(-633) — 체감온도·기온이 오를수록, 풍속·습도가 낮을수록 대여량이 늘어나는
  직관적인 방향성을 보였다.
- **변수 중요도 1위가 모델마다 다르다**: 랜덤포레스트는 `temp`(0.361)가, XGBoost는 `yr`(0.485)이 압도적
  1위였다. 같은 데이터·같은 성능이라도 "어떤 변수가 가장 중요한가"에 대한 답은 모델 종류에 따라 달라질 수
  있다는 점에 유의해야 한다.

### 4.3 하이퍼파라미터 튜닝

[`scripts/10_hyperparameter_tuning.py`](./scripts/10_hyperparameter_tuning.py)로 `GridSearchCV`(cv=5,
scoring=neg_root_mean_squared_error)를 수행했다. 튜닝은 학습 데이터에서만 5-fold 교차검증으로 진행하고,
테스트셋은 최종 평가에만 사용해 튜닝-평가 데이터가 섞이지 않게 했다.

| 모델 | 탐색 조합 수 | 최적 파라미터 | 테스트 RMSE | 테스트 R² | 기본값 대비 |
|---|---:|---|---:|---:|---|
| 랜덤포레스트 | 72 (×5-fold) | `n_estimators=500, max_features='sqrt', min_samples_leaf=1, max_depth=None` | 691.2 | 0.881 | **하락** (기본값 RMSE 674.2, R² 0.887) |
| XGBoost | 108 (×5-fold) | `max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0, n_estimators=300` | **656.2** | **0.893** | 개선 (기본값 RMSE 672.6, R² 0.887) |

랜덤포레스트는 교차검증 기준으로는 최적이었던 파라미터 조합이 실제 테스트셋에서는 기본값보다 오히려
성능이 떨어졌다 — 표본 크기(731행)가 크지 않아 CV 최적값이 특정 테스트 분할에 그대로 일반화되지 않을 수
있음을 보여주는 사례다. **튜닝이 항상 테스트 성능을 개선하는 것은 아니다.**

### 4.4 최종 모델: XGBoost(튜닝) 변수 중요도

[`scripts/11_xgboost_feature_importance_chart.py`](./scripts/11_xgboost_feature_importance_chart.py)로
최종 모델(XGBoost, GridSearchCV 튜닝)의 변수 중요도를 시각화했다.

![XGBoost 튜닝 변수 중요도](./outputs/model/xgb_tuned_feature_importance.png)

| 순위 | 변수 | 중요도 | 비중 |
|---:|---|---:|---:|
| 1 | yr (연도) | 0.351 | 35.1% |
| 2 | temp (온도) | 0.185 | 18.5% |
| 3 | season (계절) | 0.178 | 17.8% |
| 4 | atemp (체감온도) | 0.105 | 10.5% |
| 5 | weathersit (날씨등급) | 0.058 | 5.8% |
| 6 | hum (습도) | 0.029 | 2.9% |
| 7 | mnth (월) | 0.023 | 2.3% |
| 8 | weekday (요일) | 0.019 | 1.9% |
| 9 | windspeed (풍속) | 0.018 | 1.8% |
| 10 | workingday (근무일) | 0.016 | 1.6% |
| 11 | holiday (공휴일) | 0.016 | 1.6% |

상위 3개(연도·온도·계절)가 전체 중요도의 71.4%를 차지한다. 대여량은 **장기 성장 추세(yr)**와
**계절적 요인**(temp/season/atemp/weathersit 합산 52.6%)이 지배적이며, 요일·공휴일·근무일 여부 등
"특정 날짜" 요인은 상대적으로 영향이 작다.

참고로 랜덤포레스트(튜닝)는 `yr`(0.238) > `temp`(0.213) > `atemp`(0.200) > `season`(0.093) 순으로,
`yr`이 1위인 것은 XGBoost와 같지만 격차는 XGBoost보다 훨씬 작다.

## 5. 한계 및 향후 과제

- **⚠️ `yr` 변수 중요도 1위의 해석상 한계**: `yr`은 값이 2개(2011=0, 2012=1)뿐인 더미변수로, 정류소
  확충·서비스 인지도 상승·마케팅 등 여러 성장 요인이 뒤섞인 대리지표일 뿐 원인 자체를 설명하지 못한다.
  트리 기반 모델(랜덤포레스트/XGBoost)은 **학습 범위 밖(yr=2, 즉 2013년 이후)으로 값을 외삽할 수 없어**,
  이 모델을 그대로 미래 연도 예측에 쓰면 2012년 수준의 값으로 고정되는 문제가 생긴다. 따라서 현재 모델은
  **"2011~2012년 패턴 재현용"**으로만 유효하며, 향후 연도 예측이나 다른 서비스에 재활용하려면 추세(연도/
  날짜 인덱스)를 선형모델로 먼저 적합하고 잔차를 트리모델로 학습하는 **추세-잔차 분리**, 또는 `yr`을
  제외하고 재학습(이식성↑, 설명력↓)하는 방식 중 하나로 보정이 필요하다. 이번 프로젝트에서는 이 한계를
  기록하는 데 그치고, 실제 보정은 재활용 목적이 구체화된 뒤로 보류했다.
- **악천후(weathersit=4) 데이터 부재**: 2년치 기록에 폭우·폭설급 데이터가 없어, 해당 조건에서 모델이
  어떻게 동작할지는 검증되지 않았다.
- **랜덤포레스트 튜닝 결과의 일반화 한계**: CV 기준 최적 파라미터가 테스트셋에서는 기본값보다 나빴다.
  표본이 크지 않은 만큼 튜닝 결과를 그대로 신뢰하기보다, 여러 시드/분할로 재검증하는 절차가 필요하다.
- **미완료 항목**: 이상치(outlier) 정식 점검은 아직 수행하지 않았다 (다음 작업 후보로 남겨둠).

## 6. 결론

11개 변수(날씨/계절/시간 요인)만으로 총 대여 건수의 약 89%(R²≈0.887~0.893)를 설명할 수 있었고, 트리
기반 모델이 선형회귀보다 뚜렷이 우수했다. 다만 최종적으로 가장 중요한 변수로 나온 `yr`은 그 자체로
정책적 함의를 주기보다 "서비스가 성장하는 중이었다"는 배경 신호에 가까우며, 실제로 의미 있는 두 번째
축은 온도·계절·날씨 같은 기상 요인이다. 이 모델을 다른 시점/서비스에 재활용하려면 `yr`의 외삽 한계를
먼저 해소해야 한다는 점이 이번 분석에서 얻은 가장 중요한 실무적 교훈이다.
