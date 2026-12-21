#!/usr/bin/env python
"""
End-to-end pipeline: a csv/Excel file of date, close price and risk-free rate in, and
regime signals plus a 0/1 strategy backtest out, following Shu, Yu and Mulvey (2024).

Three run modes share the same options: the default backtest, which walks the whole history;
`--inference`, which fits once on the window preceding the current half-year and infers
that half-year alone -- the answer to "what regime are we in now" without the backtest; and
`--search`, which runs every feature option through the backtest and reports the one with the
best Sharpe ratio, chosen in sample and checked out of sample.

`--select-penalty` changes how every refit of the first two modes is fitted: the jump penalty
is chosen on the last six months of the training window, held out of the fit, and the model
is then refitted with it on the whole window.

Example
-------
    python run_pipeline.py --input my_index.xlsx --outdir out
    python run_pipeline.py --input my_index.xlsx --hmm --extra-feature VIX:ewm:20
    python run_pipeline.py --input my_index.xlsx --feature-set extra --remove-series var
    python run_pipeline.py --input my_index.xlsx --inference
    python run_pipeline.py --input sector.xlsx --relative-benchmark kospi.xlsx  # 코스피 차감 섹터 신호
    python run_pipeline.py --input my_index.xlsx --search          # 최적 변수 옵션 탐색 + OOS 검증
    python run_pipeline.py --input my_index.xlsx --select-penalty  # 재추정마다 λ를 직전 6개월로 선택

Run `python run_pipeline.py --help` for the full list of options.
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import (BACKTEST_RETURNS, DEFAULT_COST_BPS, DEFAULT_MAX_CASH, DEFAULT_MIN_CASH,
                      SharpeScorer, build_weights, delay_robustness_table,
                      format_performance_table, performance_by_period, performance_table,
                      regime_summary, resolve_backtest_basis,
                      resolve_cash_limits, resolve_cost_bps, run_0_1_strategy)
from data_io import (REL_METHODS, RF_UNITS, SIGNAL_RETURNS, TRADING_DAYS, attach_benchmark,
                     join_extra_table, load_benchmark_series, load_extra_table,
                     load_market_data, normalize_header, resolve_signal_return)
from features import (FEATURE_SETS, build_extra_features, build_features,
                      feature_set_columns, parse_extra_spec, resolve_pinned_features)
from regime_episodes import (ALIGN_CRITERIA, DEFAULT_HORIZON, DEFAULT_MAX_LAG,
                             DEFAULT_PATH_HORIZON, DEFAULT_SIMILARITY_METRICS,
                             compare_episode_paths, episode_metrics, extract_episodes,
                             length_scenarios, rank_similar_episodes, resolve_target_episode,
                             select_episodes)
from rolling import (DEFAULT_GRID_SIZE, DEFAULT_PENALTY_GRID, DEFAULT_VAL_MONTHS, MODELS,
                     centroid_distances, parse_penalty_grid, run_rolling_jm, state_name)
from weights import GROUPINGS, group_feature_weights, weight_group_summary


def build_parser() -> argparse.ArgumentParser:
    """Define the command line interface."""
    parser = argparse.ArgumentParser(
        description="회귀 레짐 스위칭 신호(JM) 파이프라인: csv/엑셀 → 레짐 신호 → 0/1 전략 백테스트",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    group = parser.add_argument_group("입력 데이터")
    group.add_argument("--input", required=True, help="csv 또는 엑셀 파일 경로 (날짜/종가/무위험금리 열)")
    group.add_argument("--sheet", default=None, help="엑셀 시트 이름 또는 번호")
    group.add_argument("--date-col", default=None, help="날짜 열 이름 (미지정 시 자동 인식)")
    group.add_argument("--close-col", default=None, help="종가 열 이름 (미지정 시 자동 인식)")
    group.add_argument("--rf-col", default=None, help="무위험금리 열 이름 (미지정 시 자동 인식)")
    group.add_argument("--rf-unit", default="annual_percent", choices=RF_UNITS,
                       help="무위험금리 단위: 연율 %%(4.25) / 연율 소수(0.0425) / 이미 일간")
    group.add_argument("--trading-days", type=int, default=TRADING_DAYS, help="연간 거래일 수")
    group.add_argument("--start-date", default=None, help="분석 시작일 (예: 1990-01-01)")
    group.add_argument("--end-date", default=None, help="분석 종료일")

    group = parser.add_argument_group("피처")
    group.add_argument("--feature-set", default="paper", choices=FEATURE_SETS,
                       help="paper: 논문 Table 2의 3개 피처 / example: 레포 예제의 9개 피처 / "
                            "extra: example의 수익률·Sortino 6개 + 수익률·변동성 파생 25개 + "
                            "DD_5/DD_10/DD_20/DD_60 = 35개 (--model sjm 권장)")
    group.add_argument("--log-dd", action="store_true",
                       help="paper·extra의 downside deviation을 로그 변환 (DD_10 → DD-log_10). "
                            "example 세트는 원래 로그 스케일이라 영향이 없습니다")
    group.add_argument("--remove-series", action="append", default=None, metavar="NAME",
                       help="피처 시리즈를 통째로 제거. 예: --remove-series var 는 var_5·var_20·var_60을 "
                            "모두 뺍니다. 개별 피처 이름(var_20, ret-cumlog)이나 커스텀 변수 지정"
                            "(VIX:ewm:20)도 받으며, 여러 번 지정할 수 있습니다")
    group.add_argument("--remove-horizon", action="append", default=None, metavar="DAYS",
                       help="기간(거래일)을 통째로 제거. 예: --remove-horizon 5 는 ret_5·sortino_5·std_5·DD_5 등 "
                            "5일로 잰 피처를 모두 빼고, 5일 변동성을 쓰는 vol-ratio_5-20 도 뺍니다. "
                            "기간이 없는 피처(ret-cumlog, 커스텀 변수)는 영향이 없습니다. 여러 번 지정할 수 있습니다")
    group.add_argument("--warmup", type=int, default=252, help="EWM 워밍업으로 버릴 초기 행 수")

    group = parser.add_argument_group("커스텀 변수")
    group.add_argument("--extra-feature", action="append", default=None, metavar="SPEC",
                       help="커스텀 변수를 피처로 추가. 형식은 '열이름[:변환[:파라미터]]' "
                            "(변환: raw/ewm/diff/pct/log/logdiff). 예: --extra-feature VIX:ewm:20. "
                            "여러 번 지정할 수 있습니다")
    group.add_argument("--extra-file", default=None,
                       help="커스텀 변수가 든 별도 csv/엑셀 파일. 날짜 기준으로 결합되며 "
                            "저빈도 값은 직전 값으로 채웁니다. --extra-feature 없이 쓰면 모든 열을 그대로 사용")
    group.add_argument("--extra-sheet", default=None, help="커스텀 변수 파일의 엑셀 시트")
    group.add_argument("--extra-date-col", default=None, help="커스텀 변수 파일의 날짜 열 이름")

    group = parser.add_argument_group("벤치마크 차감 (섹터 지수 분석)")
    group.add_argument("--relative-benchmark", "--bench-file", dest="bench_file", default=None,
                       metavar="FILE",
                       help="벤치마크(코스피 등) 종가가 담긴 별도 csv/엑셀 파일. 날짜 열과 종가(close) 열을 "
                            "자동 인식해 자산 수익률에서 이 지수의 수익률을 차감합니다")
    group.add_argument("--relative-benchmark-col", "--bench-col", dest="bench_col", default=None,
                       metavar="COL",
                       help="벤치마크가 같은 입력 파일 안에 있을 때 그 종가 열 이름. 자동 인식하지 않으므로 "
                            "직접 지정합니다. --relative-benchmark 와 택일")
    group.add_argument("--bench-sheet", default=None, help="벤치마크 파일의 엑셀 시트")
    group.add_argument("--bench-date-col", default=None, help="벤치마크 파일의 날짜 열 이름 (미지정 시 자동 인식)")
    group.add_argument("--bench-close-col", default=None, help="벤치마크 파일의 종가 열 이름 (미지정 시 자동 인식)")
    group.add_argument("--rel-method", default="diff", choices=REL_METHODS,
                       help="차감 방식: diff(수익률 단순 차감) / log(로그수익률 차감) / ratio(상대지수 수익률)")
    group.add_argument("--signal-ret", default="auto", choices=SIGNAL_RETURNS,
                       help="피처를 만들 수익률: auto(벤치마크가 있으면 상대수익률, 없으면 초과수익률) / "
                            "excess(초과수익률 고정) / relative(상대수익률 고정)")
    group.add_argument("--backtest-ret", default="asset", choices=BACKTEST_RETURNS,
                       help="백테스트가 매매하는 대상: asset(섹터 자체 — 국면이 좋으면 섹터, 나쁘면 현금) / "
                            "relative(섹터 매수·벤치마크 매도 — 성과표가 벤치마크 대비 초과성과가 됩니다)")

    group = parser.add_argument_group("모델 & 재추정")
    group.add_argument("--model", default="jm", choices=MODELS,
                       help="jm: 논문의 원본(이산) 점프 모델 / sjm: 피처 선택이 있는 sparse 점프 모델. "
                            "커스텀 변수로 피처를 늘렸을 때 sjm이 노이즈 피처를 걸러 줍니다")
    group.add_argument("--max-feats", type=float, default=None,
                       help="sjm 전용. 남길 유효 피처 개수(kappa^2). 미지정 시 피처 개수의 절반")
    group.add_argument("--pin-feature", action="append", default=None, metavar="NAME",
                       help="sjm 전용. 재추정마다 항상 남길 피처. 피처 세트 이름(paper/example/extra), "
                            "커스텀 변수 전체를 뜻하는 custom, 전체를 뜻하는 all, 개별 피처 이름"
                            "(예: sortino_60), 또는 커스텀 변수 지정(예: VIX:ewm:20)을 받습니다. "
                            "여러 번 지정할 수 있습니다")
    group.add_argument("--jump-penalty", type=float, default=50.,
                       help="점프 페널티 lambda. --select-penalty 에서는 검증 점수가 같을 때 가장 가까운 후보를 "
                            "고르는 기준값이자, λ를 고를 수 없는 재추정에 쓰는 대체값")
    group.add_argument("--window", type=int, default=3000, help="학습창 길이 (거래일)")
    group.add_argument("--min-window", type=int, default=500,
                       help="허용하는 최소 학습창 길이. 데이터가 부족하면 이 길이까지 자동 축소")
    group.add_argument("--n-components", type=int, default=2, help="레짐 개수")
    group.add_argument("--clip-mul", type=float, default=3., help="윈저라이징 표준편차 배수")
    group.add_argument("--n-init", type=int, default=10, help="좌표하강 알고리즘 재시작 횟수")
    group.add_argument("--random-state", type=int, default=0, help="초기화 난수 시드")
    group.add_argument("--refit-start", default=None, help="이 날짜 이후의 재추정 시점만 사용")
    group.add_argument("--no-cont", action="store_true",
                       help="연속형 점프 모델(CJM) 대신 논문의 이산 모델을 사용 "
                            "(regimes.csv의 proba_* 열이 0/1 원핫이 됨)")
    group.add_argument("--grid-size", type=float, default=DEFAULT_GRID_SIZE,
                       help="연속형 모델의 확률 격자 간격 (출력 확률의 해상도)")

    group = parser.add_argument_group("점프 페널티 선택")
    group.add_argument("--select-penalty", action="store_true",
                       help="재추정마다 점프 페널티를 고릅니다. 학습창의 마지막 --penalty-val-months 개월을 "
                            "빼고 --penalty-grid 의 후보마다 적합해 빼 둔 구간을 온라인 추론하고, 그 구간의 "
                            "0/1 전략 Sharpe(거래 지연·비용·현금 한도·--backtest-ret 동일 적용)가 가장 높은 λ로 "
                            "빼 둔 구간까지 포함한 학습창 전체를 다시 적합합니다. 백테스트와 --inference 에 적용")
    group.add_argument("--penalty-grid", default=",".join(f"{lam:g}" for lam in DEFAULT_PENALTY_GRID),
                       help="--select-penalty 의 λ 후보 (쉼표로 구분)")
    group.add_argument("--penalty-val-months", type=int, default=DEFAULT_VAL_MONTHS,
                       help="--select-penalty 에서 학습창 끝에서 빼 두고 λ를 비교할 기간(개월). "
                            "6이면 직전 반기 전체")
    group.add_argument("--penalty-jobs", type=int, default=-1,
                       help="--select-penalty 의 후보 적합을 나눌 병렬 프로세스 수 (0 이하: CPU 코어 수만큼)")

    group = parser.add_argument_group("HMM 벤치마크 (hmmlearn 필요)")
    group.add_argument("--hmm", action="store_true", help="2-state 가우시안 HMM 벤치마크를 함께 실행")
    group.add_argument("--hmm-window", type=int, default=None,
                       help="HMM 학습·lookback 창 길이. 미지정 시 --window 와 동일")
    group.add_argument("--hmm-refit-every", type=int, default=21,
                       help="HMM 파라미터 재추정 주기(거래일). 1이면 논문과 동일한 매일 재추정이지만 매우 느림")
    group.add_argument("--hmm-smooth-k", type=int, default=6,
                       help="온라인 추론 상태에 적용할 median filter 길이 (Bulla et al. 2011)")
    group.add_argument("--hmm-n-init", type=int, default=10, help="HMM 적합 초기값 개수")
    group.add_argument("--hmm-covariance-type", default="diag", help="hmmlearn 공분산 형태")
    group.add_argument("--hmm-simple-ret", action="store_true",
                       help="로그수익률 대신 단순수익률로 HMM을 적합")

    group = parser.add_argument_group("전략")
    group.add_argument("--delay", type=int, default=1,
                       help="거래 지연 일수. t일 신호는 t+delay+1일부터 적용")
    group.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS,
                       help="편도 거래비용 (bp). --buy-cost-bps/--sell-cost-bps를 주지 않은 쪽에 적용")
    group.add_argument("--buy-cost-bps", type=float, default=None,
                       help="매수 거래비용 (bp). 미지정 시 --cost-bps 사용 (예: 10)")
    group.add_argument("--sell-cost-bps", type=float, default=None,
                       help="매도 거래비용 (bp). 증권거래세처럼 매도가 더 비쌀 때 지정 (예: 25)")
    group.add_argument("--max-cash", type=float, default=DEFAULT_MAX_CASH,
                       help="bear 레짐에서 허용하는 최대 현금 비중 (0~1). "
                            "1이면 논문과 동일하게 100%% 현금, 0.5면 위험자산을 절반만 줄임")
    group.add_argument("--min-cash", type=float, default=DEFAULT_MIN_CASH,
                       help="bull 레짐에서도 항상 유지할 최소 현금 비중 (0~1)")
    group.add_argument("--delays", default="1,5,10",
                       help="거래 지연 로버스트니스 표(논문 Table 5)에 사용할 지연 일수 목록")
    group.add_argument("--no-robustness", action="store_true", help="지연 로버스트니스 표를 건너뜀")

    group = parser.add_argument_group("실행 모드")
    group.add_argument("--inference", action="store_true",
                       help="추론 전용 모드. 과거 롤링·백테스트를 건너뛰고, 현재 반기 직전 "
                            "--window 거래일로 한 번만 적합해 현재 반기의 레짐만 추론합니다. "
                            "로버스트니스·HMM·국면 분석 옵션은 이 모드에서 쓰이지 않고, 거래비용과 "
                            "--backtest-ret 은 --select-penalty 의 검증 전략에만 쓰입니다")
    group.add_argument("--search", action="store_true",
                       help="변수 옵션 탐색 모드. 피처 세트 × --log-dd × 시리즈 제거 조합을 모두 백테스트해 "
                            "Sharpe가 가장 높은 조합을 찾고, 과최적화를 막기 위해 IS 구간에서만 고른 뒤 "
                            "OOS 구간에서 검증합니다. 모델·창·비용 등 나머지 옵션은 주어진 값으로 고정되고, "
                            "--feature-set/--log-dd/--remove-series 는 비교 기준(baseline)이 됩니다")

    group = parser.add_argument_group("변수 옵션 탐색 (--search 전용)")
    group.add_argument("--search-sets", default="paper,example,extra",
                       help="탐색할 피처 세트 (쉼표로 구분)")
    group.add_argument("--search-log-dd", default="both", choices=("both", "off", "on"),
                       help="--log-dd 를 켠 경우와 끈 경우를 모두(both) / 끈 경우만(off) / 켠 경우만(on) 탐색")
    group.add_argument("--search-removal", default="auto",
                       choices=("auto", "exhaustive", "forward", "backward", "greedy", "single", "none"),
                       help="변수 조합 탐색 방식. exhaustive: 제거 가능한 항목의 모든 부분집합 / "
                            "forward: 빈 상태에서 IS Sharpe를 가장 올리는 시리즈를 하나씩 늘리는 전진 선택 / "
                            "backward(=greedy): 전체에서 하나씩 빼는 후진 제거 / "
                            "single: 한 항목씩만 제거 / none: 제거 없이 세트만 비교 / "
                            "auto: 부분집합이 --search-max-subsets 이하면 exhaustive, 아니면 forward")
    group.add_argument("--search-unit", default="series", choices=("series", "horizon", "both"),
                       help="제거 단위. series: 통계 종류별(var → var_5·var_20·var_60) / "
                            "horizon: 기간별(5일 → ret_5·sortino_5·std_5·DD_5 …) / both: 둘을 섞어 "
                            "(예: var 와 5일을 함께 제거)")
    group.add_argument("--search-max-subsets", type=int, default=64,
                       help="auto 에서 exhaustive 로 돌릴 최대 부분집합 수 (paper 3개, example 7개, "
                            "extra 는 2^15-1개라 forward)")
    group.add_argument("--search-min-improve", type=float, default=0.,
                       help="forward/backward 에서 한 단계를 채택할 최소 IS Sharpe 상승폭 (예: 0.02). "
                            "양수로 두면 잡음 수준의 개선을 쫓지 않습니다")
    group.add_argument("--search-oos-start", default=None,
                       help="검증(OOS) 구간 시작일. 미지정 시 평가 구간의 마지막 --search-oos-frac 를 OOS로 둡니다")
    group.add_argument("--search-oos-frac", type=float, default=.3,
                       help="OOS로 떼어 둘 평가 구간의 비율")
    group.add_argument("--search-wf-folds", type=int, default=3,
                       help="OOS 구간을 나눌 워크포워드 재선택 구간 수 (구간마다 직전까지의 Sharpe로 다시 고름)")
    group.add_argument("--search-jobs", type=int, default=-1,
                       help="병렬 프로세스 수 (0 이하: CPU 코어 수만큼). 롤링 1회가 수십 초라 병렬을 권장합니다")
    group.add_argument("--search-max-runs", type=int, default=300,
                       help="롤링 적합 최대 횟수 (안전장치)")
    group.add_argument("--search-top", type=int, default=10, help="화면에 출력할 상위 조합 수")

    group = parser.add_argument_group("변수 유형별 가중치 (--model sjm 전용)")
    group.add_argument("--weight-group", default="type", choices=GROUPINGS,
                       help="피처를 묶는 기준 (type: 변수 유형, type-horizon: 유형×기간, "
                            "series: 피처 시리즈, horizon: 기간)")

    group = parser.add_argument_group("국면 분석 & 유사 국면 탐색")
    group.add_argument("--no-episodes", action="store_true", help="국면 분석을 건너뜀")
    group.add_argument("--episode-state", type=int, default=None,
                       help="국면을 끊을 상태 번호 (기본: 마지막 상태 = bear)")
    group.add_argument("--episode-horizon", type=int, default=DEFAULT_HORIZON,
                       help="국면 진입 후 전방 구간 길이 (거래일)")
    group.add_argument("--false-signal-return", type=float, default=0.,
                       help="구간수익이 이 값을 넘으면 오탐으로 표시 (표시만 하고 제외하지 않음)")
    group.add_argument("--min-episode-len", type=int, default=0,
                       help="유사도 후보와 길이 통계에서 이보다 짧은 국면을 제외 (기본: 제외 없음)")
    group.add_argument("--drop-false-signal", action="store_true",
                       help="유사도 후보와 길이 통계에서 오탐 국면을 제외 (기본: 제외 없음)")
    group.add_argument("--similar-target", default=None,
                       help="기준 국면의 시작일 (기본: 마지막 국면)")
    group.add_argument("--similar-metric", action="append", default=None, metavar="NAME",
                       help="유사도에 쓸 지표 (여러 번 지정 가능, 기본: 국면 표의 지표 전체)")
    group.add_argument("--similar-top", type=int, default=3, help="표에 남길 유사 국면 개수")
    group.add_argument("--similar-include-later", action="store_true",
                       help="기준 국면 이후에 일어난 국면도 비교 대상에 넣음 "
                            "(기본은 기준 국면 이전에 끝난 국면만)")
    group.add_argument("--path-horizon", type=int, default=DEFAULT_PATH_HORIZON,
                       help="경로 비교 구간 길이 (거래일)")
    group.add_argument("--max-lag", type=int, default=DEFAULT_MAX_LAG,
                       help="경로 정렬에서 탐색할 최대 시차 (거래일)")
    group.add_argument("--align-by", default="rmse", choices=ALIGN_CRITERIA,
                       help="경로 정렬 기준 (rmse: 수준 차이 최소화, corr: 상관계수 최대화)")

    group = parser.add_argument_group("출력")
    group.add_argument("--outdir", default="out", help="결과 저장 폴더")
    group.add_argument("--no-plot", action="store_true", help="플롯 생성을 건너뜀")
    group.add_argument("--save-features", action="store_true", help="피처 행렬도 csv로 저장")
    group.add_argument("--centroid-distance", action="store_true",
                       help="regimes.csv에 날짜별 레짐 중심까지의 거리(dist_bull·dist_bear) 열과, "
                            "그 거리가 해당 재추정 학습창의 거리 분포에서 몇 백분위인지"
                            "(dist_bull_pct·dist_bear_pct, 0~100) 열을 추가. "
                            "모델이 군집하는 표준화(sjm이면 가중) 피처 공간의 유클리드 거리")
    group.add_argument("--excel", action="store_true",
                       help="csv 결과표를 시트별로 모은 엑셀 파일(results.xlsx, 추론 모드는 "
                            "inference_results.xlsx)도 함께 저장")
    group.add_argument("--plot-font", default=None,
                       help="그림에 사용할 폰트 이름. 한글 라벨이 깨질 때 지정 (예: NanumGothic)")
    group.add_argument("--quiet", action="store_true", help="진행 상황 출력을 최소화")
    return parser


def parse_episode_date(value):
    """
    Parse the ``--similar-target`` date into the type the regime index holds.

    The pipeline indexes everything by `datetime.date`, so a date given on the command line
    has to arrive as one for the lookup to hit.
    """
    if value is None or str(value).strip() == "":
        return None
    try:
        return pd.Timestamp(str(value).strip()).date()
    except ValueError as exc:
        raise ValueError(f"--similar-target 의 날짜를 읽지 못했습니다: '{value}' ({exc})") from exc


def market_columns(data: pd.DataFrame) -> list:
    """
    The columns of the market data to write next to the regimes: the price, the returns the
    strategy is computed on, and -- when a benchmark was subtracted -- the benchmark level,
    its return and the relative return the model actually saw.
    """
    return [col for col in ("close", "ret", "rf", "excess_ret",
                            "bench_close", "bench_ret", "rel_ret") if col in data.columns]


def write_excel(path: str, outputs: list) -> str:
    """
    Write the `(file name, table)` pairs of a run into one workbook, one sheet per csv.

    Each sheet is named after its csv without the extension (Excel caps names at 31
    characters), and holds the same table, so the workbook is the csv files side by side.
    """
    with pd.ExcelWriter(path) as writer:
        for name, obj in outputs:
            frame = obj.to_frame() if isinstance(obj, pd.Series) else obj
            frame.to_excel(writer, sheet_name=os.path.splitext(name)[0][:31])
    return path


def parse_delays(delays) -> tuple:
    """Turn the `--delays` option into a tuple of non-negative integers."""
    if isinstance(delays, str):
        delays = [part for part in delays.replace(" ", "").split(",") if part]
    out = []
    for value in delays:
        delay = int(value)
        if delay < 0:
            raise ValueError(f"거래 지연은 0 이상이어야 합니다: {delay}")
        out.append(delay)
    if not out:
        raise ValueError("거래 지연 목록이 비어 있습니다.")
    return tuple(out)


def penalty_fit_kwargs(select_penalty: bool,
                       penalty_grid,
                       penalty_val_months: int,
                       penalty_jobs: int,
                       bt_ret: pd.Series,
                       bt_rf: pd.Series,
                       trading_days: int = TRADING_DAYS,
                       strategy_kwargs: dict = None) -> dict:
    """
    The options of `rolling.run_rolling_jm` that switch on the per-refit selection of the
    jump penalty, or none at all when `select_penalty` is off.

    The candidates are scored on the held-out months by the Sharpe ratio of the same 0/1
    strategy the backtest runs -- on the same position (`bt_ret`, `bt_rf`) and with the same
    delay, costs and cash limits (`strategy_kwargs`) -- so the penalty is selected on the
    criterion the backtest reports. The backtest and the inference mode build it the same
    way, which keeps the penalty of a refit identical across the two.
    """
    if not select_penalty:
        return {}
    return {"penalty_grid": parse_penalty_grid(penalty_grid),
            "val_months": int(penalty_val_months),
            "penalty_scorer": SharpeScorer(bt_ret, bt_rf, trading_days=trading_days,
                                           **(strategy_kwargs or {})),
            "penalty_jobs": penalty_jobs}


def describe_penalty_selection(result) -> list:
    """The console lines that summarize the penalty selection of a rolling fit."""
    table = result.penalty_selection
    if table is None:
        return []
    grid = result.penalty_grid
    counts = table["jump_penalty"].value_counts()
    status = table["status"].value_counts()
    n_fallback = int(sum(status.get(key, 0) for key in ("short_fit", "short_val", "failed")))
    lines = [f"점프 페널티 선택 (학습창 마지막 {result.val_months}개월 검증, 후보 "
             f"{'/'.join(f'{lam:g}' for lam in grid)}):",
             "  λ별 선택 횟수: " + ", ".join(f"{lam:g} → {int(n)}회" for lam, n in counts.sort_index().items())]
    notes = []
    if status.get("tie", 0):
        notes.append(f"동점이라 --jump-penalty 에 가까운 쪽을 고른 재추정 {int(status['tie'])}회")
    if n_fallback:
        notes.append(f"고를 수 없어 --jump-penalty 를 쓴 재추정 {n_fallback}회")
    if notes:
        lines.append("  (" + ", ".join(notes) + ")")
    last_date, last = table.index[-1], table.iloc[-1]
    if last["status"] in ("best", "tie"):
        lines.append(f"  최근 재추정 {last_date}: λ={last['jump_penalty']:g} "
                     f"(검증 {last['val_start']} ~ {last['val_end']}, Sharpe {last['score']:.2f})")
    else:
        lines.append(f"  최근 재추정 {last_date}: λ={last['jump_penalty']:g} (선택 불가: {last['status']})")
    return lines


def load_data_with_extras(input_path: str,
                          extra_features=None,
                          extra_file: str = None,
                          extra_sheet=None,
                          extra_date_col: str = None,
                          bench_col: str = None,
                          bench_file: str = None,
                          bench_sheet=None,
                          bench_date_col: str = None,
                          bench_close_col: str = None,
                          rel_method: str = "diff",
                          **load_kwargs) -> tuple:
    """
    Load the market data together with any custom variables, and build their features.

    Custom variables may live in the main file, in a second file joined on the date, or in
    both. When a second file is given without any explicit specification, every one of its
    columns is used as a feature as is.

    The benchmark whose return is to be subtracted follows the same two routes -- a column
    of the main file (`bench_col`) or a file of its own (`bench_file`) -- and adds the
    `bench_close`, `bench_ret` and `rel_ret` columns rather than a feature of its own.

    Parameters
    ----------
    input_path : str
        Path of the main csv/Excel file.

    extra_features : iterable of str, optional
        Specifications of the form ``column[:transform[:param]]``, see
        `features.parse_extra_spec`.

    extra_file, extra_sheet, extra_date_col : optional
        The second file holding custom variables, its sheet and its date column.

    bench_col : str, optional
        The benchmark close column inside the main file.

    bench_file, bench_sheet, bench_date_col, bench_close_col : optional
        The separate benchmark file, its sheet, its date column and its close column.

    rel_method : str, optional (default="diff")
        How the benchmark return is taken out, see `data_io.relative_return`.

    **load_kwargs
        Passed through to `data_io.load_market_data`.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame or None)
        The market data including the raw custom variables, and the transformed custom
        features (None when no custom variable was requested).
    """
    if bench_col is not None and bench_file is not None:
        raise ValueError("--relative-benchmark 와 --relative-benchmark-col 은 함께 쓸 수 없습니다. "
                         "벤치마크가 있는 쪽 하나만 지정해 주세요.")
    specs = list(extra_features or [])
    extra_table = None
    if extra_file is not None:
        wanted = [parse_extra_spec(spec)[0] for spec in specs] or None
        extra_table = load_extra_table(extra_file, sheet=extra_sheet, date_col=extra_date_col,
                                       columns=None)
        if wanted:      # keep only the columns the specs actually need, if present here
            by_header = {normalize_header(col): col for col in extra_table.columns}
            keep, rename = [], {}
            for name in wanted:
                col = by_header.get(normalize_header(name))
                if col is not None:
                    keep.append(col)
                    rename[col] = name      # refer to it under the name used in the spec
            extra_table = extra_table[keep].rename(columns=rename) if keep else None
        else:
            specs = list(extra_table.columns)

    from_main = [col for col in dict.fromkeys(parse_extra_spec(spec)[0] for spec in specs)
                 if extra_table is None or col not in extra_table.columns]
    data = load_market_data(input_path, extra_cols=from_main, bench_col=bench_col,
                            rel_method=rel_method, **load_kwargs)
    if bench_file is not None:
        bench_close = load_benchmark_series(bench_file, sheet=bench_sheet,
                                            date_col=bench_date_col, close_col=bench_close_col)
        data = attach_benchmark(data, bench_close, rel_method=rel_method)
    if extra_table is not None:
        data = join_extra_table(data, extra_table)
    extra_df = build_extra_features(data, specs) if specs else None
    return data, extra_df


def load_signal_data(input_path: str,
                     sheet=None,
                     date_col=None,
                     close_col=None,
                     rf_col=None,
                     rf_unit: str = "annual_percent",
                     trading_days: int = TRADING_DAYS,
                     start_date=None,
                     end_date=None,
                     extra_features=None,
                     extra_file: str = None,
                     extra_sheet=None,
                     extra_date_col: str = None,
                     bench_col: str = None,
                     bench_file: str = None,
                     bench_sheet=None,
                     bench_date_col: str = None,
                     bench_close_col: str = None,
                     rel_method: str = "diff",
                     signal_ret: str = "auto",
                     verbose: bool = True) -> tuple:
    """
    Load the market data and the custom features, and pick the return series the features
    are to be built on -- everything `prepare_inputs` does before the feature matrix.

    It is split out for the feature search, which builds a different matrix per candidate
    from the same data. The chosen series is left in `data` under `signal_ret`.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame or None)
        The market data with `signal_ret`, and the custom features (None when there are none).
    """
    data, extra_df = load_data_with_extras(
        input_path, extra_features=extra_features, extra_file=extra_file,
        extra_sheet=extra_sheet, extra_date_col=extra_date_col,
        bench_col=bench_col, bench_file=bench_file, bench_sheet=bench_sheet,
        bench_date_col=bench_date_col, bench_close_col=bench_close_col, rel_method=rel_method,
        sheet=sheet, date_col=date_col, close_col=close_col, rf_col=rf_col,
        rf_unit=rf_unit, trading_days=trading_days, start_date=start_date, end_date=end_date)
    # the return series the features are built on, and with them the bull/bear ordering
    signal_col = resolve_signal_return(data, signal_ret)
    data["signal_ret"] = data[signal_col]
    if verbose:
        print(f"데이터: {len(data)}거래일, {data.index[0]} ~ {data.index[-1]}")
        print(f"연율 무위험금리 평균: {data.rf.mean() * trading_days:.2%}, "
              f"자산 연율 수익률 평균: {data.ret.mean() * trading_days:.2%}")
        if "rel_ret" in data:
            print(f"벤치마크 연율 수익률 평균: {data.bench_ret.mean() * trading_days:.2%}, "
                  f"상대(차감 후) 연율 수익률 평균: {data.rel_ret.mean() * trading_days:.2%} "
                  f"(차감 방식 {rel_method})")
        label = ("상대수익률 rel_ret — 벤치마크 신호를 뺀 자산 고유 신호"
                 if signal_col == "rel_ret" else "초과수익률 excess_ret — 무위험금리만 뺀 논문 기준")
        print(f"신호 기준 수익률: {label}")
        if signal_col == "rel_ret":
            print("  · 레짐 0(bull) = 벤치마크 대비 초과 국면, 레짐 1(bear) = 열위 국면입니다.")
        if extra_df is not None:
            print(f"커스텀 변수: {list(extra_df.columns)}")
    return data, extra_df


def prepare_inputs(input_path: str,
                   sheet=None,
                   date_col=None,
                   close_col=None,
                   rf_col=None,
                   rf_unit: str = "annual_percent",
                   trading_days: int = TRADING_DAYS,
                   start_date=None,
                   end_date=None,
                   feature_set: str = "paper",
                   log_dd: bool = False,
                   remove_series=None,
                   remove_horizons=None,
                   warmup: int = 252,
                   extra_features=None,
                   extra_file: str = None,
                   extra_sheet=None,
                   extra_date_col: str = None,
                   bench_col: str = None,
                   bench_file: str = None,
                   bench_sheet=None,
                   bench_date_col: str = None,
                   bench_close_col: str = None,
                   rel_method: str = "diff",
                   signal_ret: str = "auto",
                   model: str = "jm",
                   pin_features=None,
                   cont: bool = True,
                   grid_size: float = DEFAULT_GRID_SIZE,
                   verbose: bool = True):
    """
    Load the price file and build the feature matrix -- the prelude both run modes share.

    `run_pipeline` and `run_inference` differ only in what they do with the features, so
    everything up to and including them is done here once: the file is read into daily
    returns and excess returns, the benchmark is joined and subtracted when there is one,
    the custom variables are joined and transformed, the feature set is built on the return
    series the model is to see, and the pin specifications are expanded into the columns
    they stand for.

    That series is the excess return of the article by default, and the benchmark-subtracted
    (relative) return once a benchmark is given -- the sector-level use, where the point of
    supplying a market index is to keep its regimes out of the sector's. Whichever it is, it
    is left in `data` under `signal_ret`, so that everything built on top of the fit -- the
    bull/bear ordering of the states, the episode metrics -- reads the same series the
    features were built from. The strategy is unaffected: it trades the asset itself, on
    `ret` and `rf`, whatever the signal was computed on.

    Parameters
    ----------
    input_path : str
        Path of the csv/Excel file holding the date, close price and risk-free rate columns.

    Other parameters mirror the command line options; see `build_parser`.

    Returns
    -------
    tuple
        `data` (the market data, with `signal_ret`), `X` (the feature matrix) and `pinned`
        (the resolved pinned feature columns, empty unless the sparse model is in use).
    """
    data, extra_df = load_signal_data(
        input_path, sheet=sheet, date_col=date_col, close_col=close_col, rf_col=rf_col,
        rf_unit=rf_unit, trading_days=trading_days, start_date=start_date, end_date=end_date,
        extra_features=extra_features, extra_file=extra_file, extra_sheet=extra_sheet,
        extra_date_col=extra_date_col, bench_col=bench_col, bench_file=bench_file,
        bench_sheet=bench_sheet, bench_date_col=bench_date_col,
        bench_close_col=bench_close_col, rel_method=rel_method, signal_ret=signal_ret,
        verbose=verbose)

    X = build_features(data.signal_ret, ver=feature_set, warmup=warmup, log_dd=log_dd,
                       extra_features=extra_df, remove_series=remove_series,
                       remove_horizons=remove_horizons)
    if verbose:
        if remove_series or remove_horizons:
            built = (feature_set_columns(feature_set, log_dd=log_dd)
                     + (list(extra_df.columns) if extra_df is not None else []))
            dropped = [col for col in built if col not in set(X.columns)]
            given = list(remove_series or []) + [f"{h}일" for h in remove_horizons or []]
            print(f"제거한 피처: {dropped} ({len(dropped)}/{len(built)}개, 지정: {given})")
        print(f"피처({feature_set}): {list(X.columns)} / {len(X)}행, {X.index[0]} ~ {X.index[-1]}")

    # feature-set names such as "paper" become the columns they stand for
    pinned = resolve_pinned_features(X.columns, pin_features, ver=feature_set, log_dd=log_dd,
                                     remove_series=remove_series, remove_horizons=remove_horizons)
    if verbose and pinned and model == "sjm":       # `run_rolling_jm` warns and ignores them otherwise
        print(f"고정 피처: {pinned} ({len(pinned)}/{X.shape[1]}개, 재추정마다 항상 유지)")

    if verbose:
        variant = (f"연속형(CJM, grid_size={grid_size:g}) → proba_* 열이 확률값"
                   if cont else "이산형(논문 원본) → proba_* 열이 0/1 원핫")
        print(f"모델: {model.upper()} {variant}")
    return data, X, pinned


def analyze_episodes(result,
                     data,
                     state: int = None,
                     horizon: int = DEFAULT_HORIZON,
                     false_signal_return: float = 0.,
                     min_length: int = 0,
                     drop_false_signal: bool = False,
                     target=None,
                     metrics=None,
                     include_later: bool = False,
                     top: int = 3,
                     path_horizon: int = DEFAULT_PATH_HORIZON,
                     max_lag: int = DEFAULT_MAX_LAG,
                     align_by: str = "rmse",
                     trading_days: int = TRADING_DAYS) -> dict:
    """
    Describe the regime episodes of a run and search for the one closest to the target.

    Everything past the episode table degrades rather than fails: a run with a single
    episode has nothing to compare it against, and a target whose match is too short to
    overlap has no lag to report. Each of those warns and leaves its part of the result
    None, so the pipeline still writes what it does have.

    Parameters
    ----------
    result : rolling.RollingJMResult
        The output of the rolling fit.

    data : pd.DataFrame
        The market data, with `close`, `ret` and `excess_ret`.

    state : int, optional
        The state to cut into episodes; defaults to the last one, i.e. the bear state.

    Other parameters mirror the command line options; see `build_parser` and
    `regime_episodes`.

    Returns
    -------
    dict
        `episodes` (the table with its metrics), `similar` (the ranking), `comparison` (the
        path comparison against the closest match), `scenarios` (the projected end dates)
        and `target` (the episode all three are built around).
    """
    regimes = result.regimes
    state = result.params["state"].max() if state is None else int(state)
    episodes = extract_episodes(regimes["regime"], data["ret"].reindex(regimes.index),
                                state=state, false_signal_return=false_signal_return)
    out = {"episodes": episodes, "similar": None, "comparison": None,
           "scenarios": None, "target": None}
    if episodes.empty:
        warnings.warn(f"상태 {state}의 국면이 하나도 없어 국면 분석을 건너뜁니다. "
                      f"--jump-penalty 가 너무 크지 않은지 확인해 주세요.")
        return out

    episodes = episode_metrics(episodes, regimes, data, result.params, state=state,
                               horizon=horizon, trading_days=trading_days)
    out["episodes"] = episodes
    out["target"] = target = resolve_target_episode(episodes, target)

    # by default the comparison looks backwards only: an episode that had not happened yet
    # when the target began is not evidence about how long the target will run
    before = None if include_later else target
    candidates = select_episodes(episodes, min_length=min_length,
                                 drop_false_signal=drop_false_signal, drop_ongoing=True,
                                 before=before, exclude=[target])
    if candidates.empty:
        warnings.warn(f"{target} 이전에 끝난 비교 대상 국면이 없어 유사 국면 탐색을 건너뜁니다 "
                      "(--min-episode-len / --drop-false-signal 을 완화하거나 "
                      "--similar-include-later 를 써 보세요).")
        return out

    out["similar"] = similar = rank_similar_episodes(episodes, target=target, columns=metrics,
                                                     candidates=candidates)
    out["scenarios"] = length_scenarios(episodes, regimes.index, target=target, similar=similar,
                                        top=top, min_length=min_length,
                                        drop_false_signal=drop_false_signal, before=before)
    try:
        out["comparison"] = compare_episode_paths(data["close"].reindex(regimes.index),
                                                  target, similar.index[0],
                                                  horizon=path_horizon, max_lag=max_lag,
                                                  criterion=align_by)
    except ValueError as exc:                 # too little overlap to align the two paths
        warnings.warn(f"유사 국면 경로 비교를 건너뜁니다: {exc}")
    return out


def run_inference(input_path: str,
                  outdir: str = "out",
                  sheet=None,
                  date_col=None,
                  close_col=None,
                  rf_col=None,
                  rf_unit: str = "annual_percent",
                  trading_days: int = TRADING_DAYS,
                  start_date=None,
                  end_date=None,
                  feature_set: str = "paper",
                  log_dd: bool = False,
                  remove_series=None,
                  remove_horizons=None,
                  warmup: int = 252,
                  extra_features=None,
                  extra_file: str = None,
                  extra_sheet=None,
                  extra_date_col: str = None,
                  bench_col: str = None,
                  bench_file: str = None,
                  bench_sheet=None,
                  bench_date_col: str = None,
                  bench_close_col: str = None,
                  rel_method: str = "diff",
                  signal_ret: str = "auto",
                  model: str = "jm",
                  max_feats: float = None,
                  pin_features=None,
                  jump_penalty: float = 50.,
                  window: int = 3000,
                  min_window: int = 500,
                  n_components: int = 2,
                  clip_mul: float = 3.,
                  n_init: int = 10,
                  random_state: int = 0,
                  cont: bool = True,
                  grid_size: float = DEFAULT_GRID_SIZE,
                  select_penalty: bool = False,
                  penalty_grid=DEFAULT_PENALTY_GRID,
                  penalty_val_months: int = DEFAULT_VAL_MONTHS,
                  penalty_jobs: int = -1,
                  backtest_ret: str = "asset",
                  delay: int = 1,
                  cost_bps: float = DEFAULT_COST_BPS,
                  buy_cost_bps: float = None,
                  sell_cost_bps: float = None,
                  min_cash: float = DEFAULT_MIN_CASH,
                  max_cash: float = DEFAULT_MAX_CASH,
                  weight_group: str = "type",
                  plot: bool = True,
                  plot_font: str = None,
                  save_features: bool = False,
                  centroid_distance: bool = False,
                  excel: bool = False,
                  verbose: bool = True) -> dict:
    """
    Infer the regimes of the current half-year only, and report where the market stands now.

    The backtest walks the whole history: it re-estimates every six months and infers every
    day from 1990 onwards, which is what one needs to judge the model but not what one needs
    to act on it. This mode does the last step of that walk and nothing else -- the model is
    fitted once, on the `window` trading days that precede the current half-year, and the
    regimes of that half-year are inferred online from its first trading day to the end of
    the data. The result is the answer to "지금 국면이 무엇인가", at a fraction of the cost,
    and with no strategy attached: there is no backtest here to be misread as a track record.

    The current half-year is the one that began at the most recent semiannual anchor the data
    covers -- the first trading day on or after January 1st or July 1st (`rolling.semiannual_anchors`).
    Its regimes are inferred exactly as the backtest infers them, so a day common to both runs
    gets the same signal: the fit sees only the pre-half window, and the inference of a day
    sees only that window plus the days of the half up to it.

    The recommended weight is the plain mapping of the regime through `min_cash`/`max_cash`,
    with the trading delay applied, i.e. the position the 0/1 strategy would be holding. It
    is a restatement of the signal, not a backtested result.

    `centroid_distance` and `excel` work as in `run_pipeline`: the distances of every day to
    the regime centroids, and their percentiles within the training window, join
    `inference_regimes.csv`, and the tables are also written into one workbook,
    `inference_results.xlsx`.

    With a benchmark given (`bench_col` / `bench_file`), the regimes are those of the
    benchmark-subtracted return, so the answer is "이 섹터가 지금 시장을 이기는 국면인가"
    rather than "시장이 지금 어떤 국면인가"; the recommended weight then reads as an
    overweight/underweight of the sector, not as a risk-on/risk-off call on the market.

    Parameters
    ----------
    input_path : str
        Path of the csv/Excel file holding the date, close price and risk-free rate columns.

    outdir : str, optional (default="out")
        Folder the results are written to. Every file is prefixed `inference_`, so an
        inference run and a backtest run can share a folder without overwriting each other.

    `select_penalty` selects the jump penalty of the single refit exactly as `run_pipeline`
    selects that of its last one -- on the last `penalty_val_months` months of the training
    window, by the Sharpe ratio of the 0/1 strategy over them -- which is the one use this
    mode has for `backtest_ret` and the transaction costs: they define that strategy. Given
    the same options, the two runs therefore fit the current half-year with the same penalty
    and infer the same regimes.

    Other parameters mirror the command line options; see `build_parser`. The ones that only
    make sense for a backtest -- the robustness delays, the HMM benchmark, the episode
    analysis -- have no counterpart here.

    Returns
    -------
    dict
        `data`, `X`, `result` (the single-refit `RollingJMResult`), `regimes` (the inferred
        half with its prices and recommended weight), `summary` (the headline table, with
        the jump penalty the half was fitted with), `weight_groups`, `penalty_selection`
        and `written`.
    """
    os.makedirs(outdir, exist_ok=True)
    data, X, pinned = prepare_inputs(
        input_path, sheet=sheet, date_col=date_col, close_col=close_col, rf_col=rf_col,
        rf_unit=rf_unit, trading_days=trading_days, start_date=start_date, end_date=end_date,
        feature_set=feature_set, log_dd=log_dd, remove_series=remove_series,
        remove_horizons=remove_horizons, warmup=warmup,
        extra_features=extra_features, extra_file=extra_file, extra_sheet=extra_sheet,
        extra_date_col=extra_date_col, bench_col=bench_col, bench_file=bench_file,
        bench_sheet=bench_sheet, bench_date_col=bench_date_col,
        bench_close_col=bench_close_col, rel_method=rel_method, signal_ret=signal_ret,
        model=model, pin_features=pin_features,
        cont=cont, grid_size=grid_size, verbose=verbose)

    # the strategy the penalty is selected on is the backtest's, so the basis and the costs
    # are only needed -- and only checked -- when there is a selection to make
    penalty_kwargs = {}
    if select_penalty:
        bt_ret, bt_rf, _ = resolve_backtest_basis(data, backtest_ret)
        cost_kwargs = {"cost_bps": cost_bps, "buy_cost_bps": buy_cost_bps,
                       "sell_cost_bps": sell_cost_bps, "min_cash": min_cash, "max_cash": max_cash}
        penalty_kwargs = penalty_fit_kwargs(select_penalty, penalty_grid, penalty_val_months,
                                            penalty_jobs, bt_ret, bt_rf, trading_days=trading_days,
                                            strategy_kwargs=dict(delay=delay, **cost_kwargs))

    # one fit, on the window preceding the current half-year, then that half-year online
    result = run_rolling_jm(X, data.signal_ret, jump_penalty=jump_penalty, window=window,
                            min_window=min_window, last_refit_only=True,
                            n_components=n_components, clip_mul=clip_mul, n_init=n_init,
                            random_state=random_state, model=model, max_feats=max_feats,
                            pin_feats=pinned, cont=cont, grid_size=grid_size, verbose=verbose,
                            **penalty_kwargs)

    regimes = result.regimes
    if centroid_distance:
        regimes = regimes.join(centroid_distances(regimes, n_components,
                                                  train_losses=result.train_losses))
    regimes = regimes.join(data[market_columns(data)])
    regimes["weight"] = build_weights(result.regimes.regime, delay=delay, bull_state=0,
                                      min_cash=min_cash, max_cash=max_cash)

    bear_state = n_components - 1
    asof = regimes.index[-1]
    refit_date, _, train_len = result.schedule[-1]
    train_start = X.index[X.index.get_loc(refit_date) - train_len]
    current = int(regimes.loc[asof, "regime"])
    # how long the market has been in the state it is in now, within the inferred half
    run_length = int((regimes["regime"] != current)[::-1].cumsum().eq(0).sum())
    summary = pd.Series({
        "asof": asof,
        "refit_date": refit_date,
        "train_start": train_start,
        "train_end": X.index[X.index.get_loc(refit_date) - 1],
        "n_train": train_len,
        "inference_start": regimes.index[0],
        "n_inference": len(regimes),
        "regime": current,
        "regime_name": state_name(current, n_components),
        "proba": float(regimes.loc[asof, f"proba_{current}"]),
        "run_length": run_length,
        "run_start": regimes.index[len(regimes) - run_length],
        "bear_share": float((regimes["regime"] == bear_state).mean()),
        "weight": float(regimes.loc[asof, "weight"]),
        "close": float(regimes.loc[asof, "close"]),
        "jump_penalty": float(result.params["jump_penalty"].iloc[0]),
    }, name="inference")
    if result.penalty_selection is not None:
        chosen = result.penalty_selection.iloc[-1]
        summary = pd.concat([summary, pd.Series({
            "penalty_status": chosen["status"],
            "val_start": chosen["val_start"],
            "val_end": chosen["val_end"],
            "val_score": chosen["score"],
        })]).rename("inference")

    weight_shares = None
    if result.feat_weights is not None:
        weight_shares = group_feature_weights(result.feat_weights, grouping=weight_group)

    written = []
    outputs = [("inference_regimes.csv", regimes),
               ("inference_refit_params.csv", result.params.set_index("refit_date")),
               ("inference_summary.csv", summary.to_frame())]
    if result.penalty_selection is not None:
        outputs.append(("inference_penalty_selection.csv", result.penalty_selection))
    if result.feat_weights is not None:
        outputs.append(("inference_feat_weights.csv", result.feat_weights))
    if weight_shares is not None:
        outputs.append(("inference_weight_groups.csv", weight_shares))
    if save_features:
        outputs.append(("inference_features.csv", X.loc[train_start:]))
    for name, obj in outputs:
        path = os.path.join(outdir, name)
        obj.to_csv(path)
        written.append(path)
    if excel:
        written.append(write_excel(os.path.join(outdir, "inference_results.xlsx"), outputs))

    if plot:
        from plotting import plot_inference, setup_font
        if plot_font:
            setup_font(plot_font)
        written.append(plot_inference(
            regimes, os.path.join(outdir, "inference_regimes.png"), bear_state=bear_state,
            title=f"{result.model.upper()} regimes of the current half-year "
                  f"(fitted on {train_len} days to {summary['train_end']}, "
                  f"lambda={summary['jump_penalty']:g})"))

    if verbose:
        print("\n" + "=" * 72)
        print(f"추론 모드 — 현재 반기만 (재추정 {refit_date})")
        print(f"학습창: {train_start} ~ {summary['train_end']} ({train_len}거래일)")
        if result.penalty_selection is None:
            print(f"점프 페널티: λ={summary['jump_penalty']:g} (고정)")
        elif summary["penalty_status"] in ("best", "tie"):
            print(f"점프 페널티: λ={summary['jump_penalty']:g} — 학습창 마지막 {result.val_months}개월"
                  f"({summary['val_start']} ~ {summary['val_end']})을 빼고 후보 "
                  f"{'/'.join(f'{lam:g}' for lam in result.penalty_grid)} 중 검증 Sharpe "
                  f"{summary['val_score']:.2f}로 선택한 뒤 학습창 전체로 다시 적합"
                  f"{' (동점 → --jump-penalty 에 가장 가까운 값)' if summary['penalty_status'] == 'tie' else ''}")
        else:
            print(f"점프 페널티: λ={summary['jump_penalty']:g} — 선택 불가({summary['penalty_status']})라 "
                  f"--jump-penalty 사용")
        print(f"추론 구간: {summary['inference_start']} ~ {asof} "
              f"({summary['n_inference']}거래일, bear 비중 {summary['bear_share']:.1%})")
        print("-" * 72)
        print(f"현재 국면({asof}): {summary['regime_name'].upper()} "
              f"(확률 {summary['proba']:.0%}) — {run_length}거래일째 "
              f"({summary['run_start']}부터)")
        print(f"권장 위험자산 비중: {summary['weight']:.0%} "
              f"(거래 지연 {delay}일 반영, 현금 {min_cash:.0%}~{max_cash:.0%})")
        if weight_shares is not None:
            shares = weight_shares.drop(columns="total").iloc[-1].sort_values(ascending=False)
            top = ", ".join(f"{group} {share:.0%}" for group, share in shares.items() if share > 0.)
            print(f"변수 {weight_group}별 가중 비중: {top}")
        print("=" * 72)
        print("저장된 파일:")
        for path in written:
            print(f"  {path}")

    return {"data": data, "X": X, "result": result, "regimes": regimes, "summary": summary,
            "weight_groups": weight_shares, "penalty_selection": result.penalty_selection,
            "written": written}


def run_pipeline(input_path: str,
                 outdir: str = "out",
                 sheet=None,
                 date_col=None,
                 close_col=None,
                 rf_col=None,
                 rf_unit: str = "annual_percent",
                 trading_days: int = TRADING_DAYS,
                 start_date=None,
                 end_date=None,
                 feature_set: str = "paper",
                 log_dd: bool = False,
                 remove_series=None,
                 remove_horizons=None,
                 warmup: int = 252,
                 extra_features=None,
                 extra_file: str = None,
                 extra_sheet=None,
                 extra_date_col: str = None,
                 bench_col: str = None,
                 bench_file: str = None,
                 bench_sheet=None,
                 bench_date_col: str = None,
                 bench_close_col: str = None,
                 rel_method: str = "diff",
                 signal_ret: str = "auto",
                 backtest_ret: str = "asset",
                 model: str = "jm",
                 max_feats: float = None,
                 pin_features=None,
                 jump_penalty: float = 50.,
                 window: int = 3000,
                 min_window: int = 500,
                 n_components: int = 2,
                 clip_mul: float = 3.,
                 n_init: int = 10,
                 random_state: int = 0,
                 refit_start=None,
                 cont: bool = True,
                 grid_size: float = DEFAULT_GRID_SIZE,
                 select_penalty: bool = False,
                 penalty_grid=DEFAULT_PENALTY_GRID,
                 penalty_val_months: int = DEFAULT_VAL_MONTHS,
                 penalty_jobs: int = -1,
                 hmm: bool = False,
                 hmm_window: int = None,
                 hmm_refit_every: int = 21,
                 hmm_smooth_k: int = 6,
                 hmm_n_init: int = 10,
                 hmm_covariance_type: str = "diag",
                 hmm_simple_ret: bool = False,
                 delay: int = 1,
                 cost_bps: float = DEFAULT_COST_BPS,
                 buy_cost_bps: float = None,
                 sell_cost_bps: float = None,
                 min_cash: float = DEFAULT_MIN_CASH,
                 max_cash: float = DEFAULT_MAX_CASH,
                 delays=(1, 5, 10),
                 robustness: bool = True,
                 weight_group: str = "type",
                 episodes: bool = True,
                 episode_state: int = None,
                 episode_horizon: int = DEFAULT_HORIZON,
                 false_signal_return: float = 0.,
                 min_episode_len: int = 0,
                 drop_false_signal: bool = False,
                 similar_target=None,
                 similar_metrics=None,
                 similar_include_later: bool = False,
                 similar_top: int = 3,
                 path_horizon: int = DEFAULT_PATH_HORIZON,
                 max_lag: int = DEFAULT_MAX_LAG,
                 align_by: str = "rmse",
                 plot: bool = True,
                 plot_font: str = None,
                 save_features: bool = False,
                 centroid_distance: bool = False,
                 excel: bool = False,
                 verbose: bool = True) -> dict:
    """
    Run the whole pipeline and write the results to `outdir`.

    The steps are: load and clean the price file, convert prices into excess returns -- or,
    with a benchmark given, into returns with the benchmark's taken out (`bench_col` /
    `bench_file`, the sector-level use: the regimes are then the sector's own rather than
    the market's, and `backtest_ret` decides whether the strategy is scored on the sector
    itself or on the sector against that benchmark) --
    engineer the EWM downside deviation and Sortino features (plus any custom variable),
    re-estimate the jump model every six months over a rolling window while inferring the
    regimes online in between, optionally run the rolling HMM benchmark, and backtest the
    0/1 strategy -- under the main trading delay and, for the robustness table, under
    several delays. `remove_series` takes whole families of columns back out of the feature
    matrix, `min_cash`/`max_cash` bound the share held in the risk-free asset,
    `buy_cost_bps`/`sell_cost_bps` charge the two legs of a trade separately, and
    `pin_features` names the features the sparse model must keep at every re-estimation.
    `cont` selects the continuous jump model, which is the default here: the `proba_*`
    columns of `regimes.csv` then hold genuine regime probabilities, spaced by `grid_size`,
    rather than the 0/1 one-hot rows of the discrete model of the article. `centroid_distance`
    adds the distance of every day to each regime centroid to `regimes.csv`, together with
    its percentile among the distances of the training window of the refit in force
    (`rolling.centroid_distances`), `performance.csv` stacks the whole-period table on top of
    one per calendar year (`backtest.performance_by_period`), and `excel` also writes every
    table into one workbook, `results.xlsx`, one sheet per csv.

    `select_penalty` selects the jump penalty at every refit instead of holding it at
    `jump_penalty`: the last `penalty_val_months` months of the training window are held
    out, every candidate of `penalty_grid` is fitted on the rest and scored by the Sharpe
    ratio of this backtest's 0/1 strategy over the held-out months, and the winner is
    refitted on the whole window (`rolling.select_jump_penalties`). The selection of every
    refit is written to `penalty_selection.csv`.

    Two descriptive analyses run on top of that. With the sparse model, `weight_group` splits
    the feature weights of every re-estimation across kinds of variable, so that a feature set
    of a few dozen columns still reads as an answer to "what is separating the regimes right
    now" (`weights`). And unless `episodes` is off, the bear episodes are cut out of the
    regime series, described, and searched for the past episode the current one most
    resembles, whose length and price path become a projection of when the current one ends
    (`regime_episodes`).

    Parameters
    ----------
    input_path : str
        Path of the csv/Excel file holding the date, close price and risk-free rate columns.

    outdir : str, optional (default="out")
        Folder the csv results and figures are written to.

    Other parameters mirror the command line options; see `build_parser`.

    Returns
    -------
    dict
        The intermediate objects: `data`, `X` (features), `result` (RollingJMResult),
        `strategy`, `performance` (the whole period), `performance_periods` (the whole period
        and every calendar year, as written to `performance.csv`), `summary`, optionally
        `hmm_result`, `hmm_strategy`, `robustness` and `penalty_selection`, and the list of
        written files.
    """
    os.makedirs(outdir, exist_ok=True)
    # fail fast on bad limits, and keep the resolved values for the log line and the plot title
    bull_weight, bear_weight = resolve_cash_limits(min_cash, max_cash)
    buy_bps, sell_bps = resolve_cost_bps(cost_bps, buy_cost_bps, sell_cost_bps)
    cost_kwargs = {"cost_bps": cost_bps, "buy_cost_bps": buy_cost_bps,
                   "sell_cost_bps": sell_cost_bps, "min_cash": min_cash, "max_cash": max_cash}

    # 1-2) raw file(s) -> returns and custom variables -> the feature matrix
    data, X, pinned = prepare_inputs(
        input_path, sheet=sheet, date_col=date_col, close_col=close_col, rf_col=rf_col,
        rf_unit=rf_unit, trading_days=trading_days, start_date=start_date, end_date=end_date,
        feature_set=feature_set, log_dd=log_dd, remove_series=remove_series,
        remove_horizons=remove_horizons, warmup=warmup,
        extra_features=extra_features, extra_file=extra_file, extra_sheet=extra_sheet,
        extra_date_col=extra_date_col, bench_col=bench_col, bench_file=bench_file,
        bench_sheet=bench_sheet, bench_date_col=bench_date_col,
        bench_close_col=bench_close_col, rel_method=rel_method, signal_ret=signal_ret,
        model=model, pin_features=pin_features,
        cont=cont, grid_size=grid_size, verbose=verbose)
    signal_col = resolve_signal_return(data, signal_ret)
    # resolved before the refits, not after: a basis the data cannot support is a typo, and a
    # typo should not cost the whole rolling fit before it is reported
    bt_ret, bt_rf, basis_name = resolve_backtest_basis(data, backtest_ret)

    # 3) semiannual refits on a rolling window + online inference in between; with
    #    `select_penalty` every refit first picks its jump penalty on the last months of its
    #    window, scored by the strategy this backtest runs
    penalty_kwargs = penalty_fit_kwargs(select_penalty, penalty_grid, penalty_val_months,
                                        penalty_jobs, bt_ret, bt_rf, trading_days=trading_days,
                                        strategy_kwargs=dict(delay=delay, **cost_kwargs))
    result = run_rolling_jm(X, data.signal_ret, jump_penalty=jump_penalty, window=window,
                            min_window=min_window, n_components=n_components, clip_mul=clip_mul,
                            n_init=n_init, random_state=random_state, start_date=refit_start,
                            model=model, max_feats=max_feats, pin_feats=pinned,
                            cont=cont, grid_size=grid_size, verbose=verbose, **penalty_kwargs)

    # 4) 0/1 strategy backtest on the online inferred signal, on whichever position the run
    #    is scoring: the asset itself, or the asset against the benchmark that was subtracted
    strategy = run_0_1_strategy(result.regimes.regime, bt_ret, bt_rf,
                                delay=delay, bull_state=0, **cost_kwargs)
    summary = regime_summary(result.regimes.regime, bear_state=n_components - 1)
    if verbose:
        if backtest_ret == "relative":
            print("백테스트 기준: 상대수익률 — 국면이 좋으면 자산 매수·벤치마크 매도, 나쁘면 벤치마크 대비 중립.")
            print("  · 성과표의 모든 숫자는 벤치마크 대비 초과성과이고, Sharpe 는 정보비율(IR)로 읽습니다.")
        elif signal_col == "rel_ret":
            print("백테스트 기준: 자산 자체 — 국면이 좋으면 자산, 나쁘면 현금. 국면만 벤치마크를 차감해 잡고 "
                  "성과는 자산의 절대수익률로 계산합니다.")
            print("  · 벤치마크 대비 초과성과로 보려면 --backtest-ret relative 를 쓰세요.")

    # 5) optional HMM benchmark over the same period
    hmm_result = hmm_strategy = hmm_summary = None
    model_label = (f"{result.model.upper()} 0/1" if backtest_ret == "asset"
                   else f"{result.model.upper()} 0/1 ({basis_name})")
    perf_main, perf_others = strategy, None
    if hmm:
        from hmm_benchmark import run_rolling_hmm
        # the benchmark model has to see the same series the jump model was fitted on, or the
        # two are not answering the same question
        hmm_input = data.rel_ret if signal_col == "rel_ret" else data.ret
        hmm_result = run_rolling_hmm(hmm_input, window=hmm_window or window, min_window=min_window,
                                     refit_every=hmm_refit_every, smooth_k=hmm_smooth_k,
                                     n_components=n_components, n_init=hmm_n_init,
                                     covariance_type=hmm_covariance_type,
                                     random_state=random_state, use_log=not hmm_simple_ret,
                                     start_date=result.regimes.index[0], verbose=verbose)
        hmm_summary = regime_summary(hmm_result.regimes.regime, bear_state=n_components - 1)
        # compare both models over the period they share
        common = result.regimes.index.intersection(hmm_result.regimes.index)
        hmm_strategy = run_0_1_strategy(hmm_result.regimes.regime.reindex(common), bt_ret,
                                        bt_rf, delay=delay, bull_state=0, **cost_kwargs)
        jm_aligned = strategy
        if len(common) < len(strategy):
            warnings.warn(
                f"{result.model.upper()}({strategy.index[0]}~)과 HMM({hmm_result.regimes.index[0]}~)의 추론 구간이 달라 "
                f"공통 구간 {common[0]} ~ {common[-1]}에서 성과를 비교합니다.")
            jm_aligned = run_0_1_strategy(result.regimes.regime.reindex(common), bt_ret, bt_rf,
                                          delay=delay, bull_state=0, **cost_kwargs)
        perf_main, perf_others = jm_aligned, {"HMM 0/1": hmm_strategy}
    performance = performance_table(perf_main, trading_days=trading_days, label=model_label,
                                    others=perf_others)
    # the whole period first, then every calendar year: the layout of `performance.csv`
    performance_periods = performance_by_period(perf_main, trading_days=trading_days,
                                                label=model_label, others=perf_others)

    # 6) trading delay robustness (Table 5 of the article)
    robustness_table, delay_list = None, parse_delays(delays)
    if robustness:
        regime_dict = {result.model.upper(): result.regimes.regime}
        if hmm_result is not None:
            regime_dict["HMM"] = hmm_result.regimes.regime
        robustness_table = delay_robustness_table(regime_dict, bt_ret, bt_rf,
                                                  delays=delay_list, trading_days=trading_days,
                                                  **cost_kwargs)

    # 7) descriptive analyses: how the weight splits across kinds of variable, and what the
    #    bear episodes look like next to each other
    weight_shares = None
    if result.feat_weights is not None:
        weight_shares = group_feature_weights(result.feat_weights, grouping=weight_group)

    episode_result = {}
    if episodes:
        episode_result = analyze_episodes(
            result, data, state=episode_state, horizon=episode_horizon,
            false_signal_return=false_signal_return, min_length=min_episode_len,
            drop_false_signal=drop_false_signal, target=similar_target,
            metrics=similar_metrics, include_later=similar_include_later,
            top=similar_top, path_horizon=path_horizon,
            max_lag=max_lag, align_by=align_by, trading_days=trading_days)

    # 8) write everything out
    written = []
    regimes_out = result.regimes
    if centroid_distance:
        regimes_out = regimes_out.join(centroid_distances(regimes_out, n_components,
                                                          train_losses=result.train_losses))
    regimes_out = regimes_out.join(data[market_columns(data)])
    regimes_out = regimes_out.join(strategy[["weight", "jm"]].rename(columns={"jm": "strategy_ret"}))
    outputs = [("regimes.csv", regimes_out),
               ("refit_params.csv", result.params.set_index("refit_date")),
               ("strategy.csv", strategy),
               ("performance.csv", performance_periods),
               ("insample_last_window.csv", result.insample_last)]
    if hmm_result is not None:
        outputs += [("hmm_regimes.csv", hmm_result.regimes),
                    ("hmm_refit_params.csv", hmm_result.params.set_index("refit_date")),
                    ("hmm_strategy.csv", hmm_strategy)]
    if result.penalty_selection is not None:
        outputs.append(("penalty_selection.csv", result.penalty_selection))
    if result.feat_weights is not None:
        outputs.append(("feat_weights.csv", result.feat_weights))
    if weight_shares is not None:
        outputs.append(("weight_groups.csv", weight_shares))
    if episode_result.get("episodes") is not None:
        outputs.append(("regime_episodes.csv", episode_result["episodes"]))
    if episode_result.get("similar") is not None:
        outputs.append(("similar_episodes.csv", episode_result["similar"]))
    if episode_result.get("scenarios") is not None:
        outputs.append(("episode_length_scenarios.csv", episode_result["scenarios"]))
    if episode_result.get("comparison") is not None:
        outputs.append(("similar_episode_paths.csv", episode_result["comparison"]["paths"]))
    if robustness_table is not None:
        outputs.append(("delay_robustness.csv", robustness_table))
    if save_features:
        outputs.append(("features.csv", X))
    for name, obj in outputs:
        path = os.path.join(outdir, name)
        obj.to_csv(path)
        written.append(path)
    if excel:
        written.append(write_excel(os.path.join(outdir, "results.xlsx"), outputs))

    if plot:
        from plotting import (plot_episode_lengths, plot_feat_weights, plot_penalty_selection,
                              plot_refit_params, plot_regimes_and_cumret,
                              plot_similar_episode_paths, plot_weight_groups, plot_weights,
                              setup_font)
        if plot_font:
            setup_font(plot_font)
        name = result.model.upper()
        # only spell the extras out when they differ from the plain 0/1 strategy of the article
        cost_text = (f"cost={buy_bps:g}bp" if buy_bps == sell_bps
                     else f"cost={buy_bps:g}/{sell_bps:g}bp buy/sell")
        weight_text = ("" if (bear_weight, bull_weight) == (0., 1.)
                       else f", weight {bear_weight:.0%}-{bull_weight:.0%}")
        lambda_text = (f"lambda={jump_penalty:g}" if result.penalty_selection is None
                       else f"lambda selected per refit from "
                            f"{'/'.join(f'{lam:g}' for lam in result.penalty_grid)}")
        title = (f"{name} 0/1 strategy ({lambda_text}, window={result.window}, "
                 f"delay={delay}, {cost_text}{weight_text})")
        extra_curves = {"HMM 0/1 strategy": hmm_strategy["jm"]} if hmm_strategy is not None else None
        written.append(plot_regimes_and_cumret(strategy, os.path.join(outdir, "regimes_cumret.png"),
                                               title=title, label=f"{name} 0/1 strategy",
                                               extra_returns=extra_curves))
        written.append(plot_refit_params(result.params, result.feature_names,
                                         os.path.join(outdir, "refit_params.png"),
                                         title=f"Estimated centroids by regime from the rolling {name} fit"))
        written.append(plot_weights(strategy, os.path.join(outdir, "weights.png")))
        if result.penalty_selection is not None:
            written.append(plot_penalty_selection(
                result.penalty_selection, os.path.join(outdir, "penalty_selection.png"),
                title=f"{name} jump penalty selected on the last {result.val_months} months "
                      f"of every training window"))
        if result.feat_weights is not None:
            written.append(plot_feat_weights(result.feat_weights,
                                             os.path.join(outdir, "feat_weights.png"),
                                             pinned=result.pinned_features))
        if weight_shares is not None:
            written.append(plot_weight_groups(
                weight_shares, os.path.join(outdir, "weight_groups.png"),
                title=f"Share of the {name} feature weight by variable {weight_group}"))
        if episode_result.get("episodes") is not None and not episode_result["episodes"].empty:
            written.append(plot_episode_lengths(
                episode_result["episodes"], os.path.join(outdir, "episode_lengths.png"),
                title=f"Length of every {name} bear episode, by what held it there"))
        if episode_result.get("comparison") is not None:
            written.append(plot_similar_episode_paths(
                episode_result["comparison"],
                os.path.join(outdir, "similar_episode_paths.png"),
                title=f"{name} bear episode from {episode_result['target']} "
                      f"against its closest past match"))

    if verbose:
        print("\n" + "=" * 72)
        print(f"온라인 레짐 구간: {summary['start']} ~ {summary['end']} ({summary['n_days']}거래일)")
        print(f"{result.model.upper():<3} bear 레짐 비중: {summary['bear_share']:.1%}, "
              f"레짐 전환 {summary['n_shifts']}회 (연 {summary['shifts_per_year']:.2f}회)")
        print(f"위험자산 비중: bull {bull_weight:.0%} / bear {bear_weight:.0%} "
              f"(현금 {min_cash:.0%}~{max_cash:.0%}), "
              f"거래비용: 매수 {buy_bps:g}bp / 매도 {sell_bps:g}bp")
        for line in describe_penalty_selection(result):
            print(line)
        if result.feat_weights is not None:
            mean_weights = result.feat_weights.mean().sort_values(ascending=False)
            kept = (result.feat_weights > 0).mean()
            pinned_set = set(result.pinned_features)
            note = " (*: 고정한 피처)" if pinned_set else ""
            print(f"피처 가중(재추정 평균) / 선택된 비율{note}:")
            for feat, weight in mean_weights.items():
                mark = "*" if feat in pinned_set else " "
                print(f" {mark}{feat:<24} {weight:.3f}   {kept[feat]:.0%}")
        if weight_shares is not None:
            group_summary = weight_group_summary(weight_shares, result.feat_weights,
                                                 grouping=weight_group)
            print(f"변수 {weight_group}별 가중 비중 (재추정 평균 / 최근):")
            for group, row in group_summary.iterrows():
                print(f"  {group:<18} {row['mean_share']:>6.1%} / {row['last_share']:>6.1%}"
                      f"   피처 {row['mean_kept']:.1f}/{row['n_features']:.0f}개 선택")
        if episode_result.get("episodes") is not None and not episode_result["episodes"].empty:
            table = episode_result["episodes"]
            target = episode_result["target"]
            n_false = int(table["false_signal"].sum())
            print("-" * 72)
            print(f"bear 국면 {len(table)}건 (오탐 표시 {n_false}건), "
                  f"길이 중앙값 {table['length'].median():.1f}일, "
                  f"거리 요인 평균 {table['distance_days'].mean():.1f}일 / "
                  f"페널티 요인 평균 {table['penalty_days'].mean():.1f}일")
            print(f"기준 국면 {target}: {int(table.loc[target, 'length'])}일 경과, "
                  f"구간수익 {table.loc[target, 'period_ret']:.1%}, "
                  f"MDD {table.loc[target, 'mdd']:.1%}"
                  f"{' (진행 중)' if bool(table.loc[target, 'ongoing']) else ''}")
            if episode_result.get("similar") is not None:
                print("유사 국면:")
                for start, row in episode_result["similar"].head(similar_top).iterrows():
                    print(f"  {int(row['rank'])}. {start} 거리 {row['distance']:.3f} "
                          f"(지표 {int(row['n_metrics'])}개), "
                          f"길이 {int(table.loc[start, 'length'])}일, "
                          f"구간수익 {table.loc[start, 'period_ret']:.1%}")
            if episode_result.get("comparison") is not None:
                comparison = episode_result["comparison"]
                print(f"경로 정렬: 시차 {comparison['lag']:+d}일 "
                      f"(rmse {comparison['rmse']:.3f}, 상관 {comparison['corr']:.2f}, "
                      f"겹치는 구간 {comparison['n_overlap']}일)")
            if episode_result.get("scenarios") is not None:
                print("국면 종료 시나리오:")
                for scenario, row in episode_result["scenarios"].iterrows():
                    print(f"  {scenario:<11} {row['length_days']:>6.1f}일 "
                          f"(잔여 {row['remaining_days']:>6.1f}일) → {row['projected_end']}"
                          f"   {row['basis']}")
        if hmm_summary is not None:
            print(f"HMM 고변동성 비중: {hmm_summary['bear_share']:.1%}, "
                  f"레짐 전환 {hmm_summary['n_shifts']}회 (연 {hmm_summary['shifts_per_year']:.2f}회)")
        print("-" * 72)
        print(format_performance_table(performance).to_string())
        print("-" * 72)
        print("연도별 수익률 (performance.csv 의 연도 블록 참고)")
        yearly_returns = performance_periods.xs("Return", level="metric").drop(index="all")
        print(yearly_returns.map(lambda x: f"{x * 100:.1f}%").to_string())
        if robustness_table is not None:
            print("-" * 72)
            print(f"거래 지연 로버스트니스 (지연 {', '.join(str(d) for d in delay_list)}일)")
            print(format_performance_table(robustness_table).to_string())
        print("=" * 72)
        print("저장된 파일:")
        for path in written:
            print(f"  {path}")

    return {"data": data, "X": X, "result": result, "strategy": strategy,
            "performance": performance, "performance_periods": performance_periods,
            "summary": summary, "hmm_result": hmm_result,
            "hmm_strategy": hmm_strategy, "hmm_summary": hmm_summary,
            "robustness": robustness_table, "weight_groups": weight_shares,
            "penalty_selection": result.penalty_selection,
            "episodes": episode_result, "written": written}


def run_feature_search(input_path: str,
                       outdir: str = "out",
                       sheet=None,
                       date_col=None,
                       close_col=None,
                       rf_col=None,
                       rf_unit: str = "annual_percent",
                       trading_days: int = TRADING_DAYS,
                       start_date=None,
                       end_date=None,
                       feature_set: str = "paper",
                       log_dd: bool = False,
                       remove_series=None,
                       remove_horizons=None,
                       warmup: int = 252,
                       extra_features=None,
                       extra_file: str = None,
                       extra_sheet=None,
                       extra_date_col: str = None,
                       bench_col: str = None,
                       bench_file: str = None,
                       bench_sheet=None,
                       bench_date_col: str = None,
                       bench_close_col: str = None,
                       rel_method: str = "diff",
                       signal_ret: str = "auto",
                       backtest_ret: str = "asset",
                       model: str = "jm",
                       max_feats: float = None,
                       pin_features=None,
                       jump_penalty: float = 50.,
                       window: int = 3000,
                       min_window: int = 500,
                       n_components: int = 2,
                       clip_mul: float = 3.,
                       n_init: int = 10,
                       random_state: int = 0,
                       refit_start=None,
                       cont: bool = True,
                       grid_size: float = DEFAULT_GRID_SIZE,
                       delay: int = 1,
                       cost_bps: float = DEFAULT_COST_BPS,
                       buy_cost_bps: float = None,
                       sell_cost_bps: float = None,
                       min_cash: float = DEFAULT_MIN_CASH,
                       max_cash: float = DEFAULT_MAX_CASH,
                       search_sets="paper,example,extra",
                       search_log_dd: str = "both",
                       search_removal: str = "auto",
                       search_unit: str = "series",
                       search_max_subsets: int = 64,
                       search_min_improve: float = 0.,
                       search_oos_start=None,
                       search_oos_frac: float = .3,
                       search_wf_folds: int = 3,
                       search_jobs: int = -1,
                       search_max_runs: int = 300,
                       search_top: int = 10,
                       plot: bool = True,
                       plot_font: str = None,
                       verbose: bool = True) -> dict:
    """
    Run every feature option through the backtest and report the one with the best Sharpe
    ratio, checked out of sample.

    The feature sets of `search_sets`, each with and without the log downside deviation
    (`search_log_dd`), are searched together with the removal of whole feature series
    (`search_removal`, see `feature_search.build_groups`); the custom variables are carried by
    every set and may be removed like any other series. Everything else -- the model, the
    window, the jump penalty, the trading delay, the costs and cash limits, the benchmark --
    is held at the values given, so that the feature options are the only thing that varies.

    The backtest period is split into a selection (IS) part and a hold-out (OOS) part. The
    configurations are ranked, and the forward selection or backward elimination is steered, by the IS Sharpe
    ratio alone; the OOS part then tells whether the winner keeps its edge over the
    baseline -- the configuration given on the command line (`feature_set`, `log_dd`,
    `remove_series`) -- on data the choice never saw. The winner is recommended only if it
    does. A walk-forward re-selection within the OOS part and the deflated Sharpe ratio
    complete the picture, see `feature_search`.

    `search_unit` decides what one removal takes out: a whole series (the statistic at every
    horizon), a whole horizon (every statistic measured over, say, 5 days), or either.
    `remove_series` and `remove_horizons` are removed from every candidate as well, and the
    series and horizons holding a feature pinned through `pin_features` (sparse model only)
    are never removed.

    Parameters
    ----------
    input_path : str
        Path of the csv/Excel file holding the date, close price and risk-free rate columns.

    outdir : str, optional (default="out")
        Folder the results are written to. Every file is prefixed `search_`.

    Other parameters mirror the command line options; see `build_parser`.

    Returns
    -------
    dict
        The output of `feature_search.run_search`, plus `data` and `written`.
    """
    from feature_search import Candidate, run_search

    os.makedirs(outdir, exist_ok=True)
    resolve_cash_limits(min_cash, max_cash)
    resolve_cost_bps(cost_bps, buy_cost_bps, sell_cost_bps)
    data, extra_df = load_signal_data(
        input_path, sheet=sheet, date_col=date_col, close_col=close_col, rf_col=rf_col,
        rf_unit=rf_unit, trading_days=trading_days, start_date=start_date, end_date=end_date,
        extra_features=extra_features, extra_file=extra_file, extra_sheet=extra_sheet,
        extra_date_col=extra_date_col, bench_col=bench_col, bench_file=bench_file,
        bench_sheet=bench_sheet, bench_date_col=bench_date_col,
        bench_close_col=bench_close_col, rel_method=rel_method, signal_ret=signal_ret,
        verbose=verbose)
    bt_ret, bt_rf, basis_name = resolve_backtest_basis(data, backtest_ret)

    fit_kwargs = dict(jump_penalty=jump_penalty, window=window, min_window=min_window,
                      n_components=n_components, clip_mul=clip_mul, n_init=n_init,
                      random_state=random_state, start_date=refit_start, model=model,
                      max_feats=max_feats, cont=cont, grid_size=grid_size)
    strategy_kwargs = dict(delay=delay, cost_bps=cost_bps, buy_cost_bps=buy_cost_bps,
                           sell_cost_bps=sell_cost_bps, min_cash=min_cash, max_cash=max_cash)
    baseline = Candidate(feature_set, log_dd, (), tuple(remove_series or ()), (),
                         tuple(remove_horizons or ()))

    # the pins are resolved per candidate, since a removal can change what a group name holds
    out = run_search(data.signal_ret, bt_ret, bt_rf, extra_df=extra_df, baseline=baseline,
                     feature_sets=search_sets, log_dd_mode=search_log_dd,
                     removal=search_removal, unit=search_unit, remove_series=remove_series,
                     remove_horizons=remove_horizons,
                     pin_features=pin_features, max_subsets=search_max_subsets,
                     min_improve=search_min_improve, oos_start=search_oos_start,
                     oos_frac=search_oos_frac, wf_folds=search_wf_folds, jobs=search_jobs,
                     max_runs=search_max_runs, warmup=warmup,
                     fit_kwargs=fit_kwargs,
                     strategy_kwargs=strategy_kwargs, trading_days=trading_days,
                     verbose=verbose)

    results, summary = out["results"], out["summary"]
    written = []
    outputs = [("search_results.csv", results),
               ("search_walkforward.csv", out["walkforward"]),
               ("search_returns.csv", out["returns"]),
               ("search_summary.csv", summary.to_frame())]
    for name, obj in outputs:
        path = os.path.join(outdir, name)
        obj.to_csv(path, encoding="utf-8-sig")
        written.append(path)

    if plot:
        from plotting import plot_search_cumret, plot_search_is_oos, setup_font
        if plot_font:
            setup_font(plot_font)
        written.append(plot_search_is_oos(results, summary, os.path.join(outdir, "search_is_oos.png")))
        written.append(plot_search_cumret(out["returns"], summary,
                                          os.path.join(outdir, "search_cumret.png")))

    if verbose:
        basis = "" if backtest_ret == "asset" else f" ({basis_name} 기준 — Sharpe는 정보비율로 읽습니다)"
        print("\n" + "=" * 72)
        print(f"변수 옵션 탐색 결과 — 기준: Sharpe ratio{basis}")
        print(f"선택(IS): {summary['is_start']} ~ {summary['oos_start']} 전일 ({summary['n_is']}거래일) / "
              f"검증(OOS): {summary['oos_start']} ~ {summary['end']} ({summary['n_oos']}거래일)")
        print(f"평가한 조합 {summary['n_configs']}개 (롤링 적합 {summary['n_runs']}회"
              f"{', 실패 ' + str(summary['n_failed']) + '개' if summary['n_failed'] else ''}"
              f"{', 실행 한도 도달' if summary['capped'] else ''})")
        print("-" * 72)
        top = results.head(search_top)
        print(f"IS Sharpe 상위 {len(top)}개 (OOS Sharpe는 참고용 — 순위에 쓰지 않음):")
        print(f"  {'순위':>4}  {'조합':<38} {'피처':>4} {'IS':>7} {'OOS':>7} {'전체':>7}")
        for rank, row in top.iterrows():
            mark = " *" if row["is_baseline"] else ""
            print(f"  {rank:>4}  {_clip(row['label']):<38} {int(row['n_features']):>4} "
                  f"{row['sharpe_is']:>7.3f} {row['sharpe_oos']:>7.3f} {row['sharpe_full']:>7.3f}{mark}")
        if not results.head(search_top)["is_baseline"].any():
            base = results.loc[results["is_baseline"]].iloc[0]
            print(f"  {base.name:>4}  {_clip(base['label']):<38} {int(base['n_features']):>4} "
                  f"{base['sharpe_is']:>7.3f} {base['sharpe_oos']:>7.3f} {base['sharpe_full']:>7.3f} *")
        print("  (* 기준 설정 = 명령줄로 준 피처 옵션, …는 잘린 이름 — 전체는 search_results.csv)")
        print("-" * 72)
        gap = summary["best_sharpe_oos"] - summary["baseline_sharpe_oos"]
        print(f"Buy & hold  : IS {summary['bh_sharpe_is']:6.3f} / OOS {summary['bh_sharpe_oos']:6.3f}")
        print(f"기준 설정   : IS {summary['baseline_sharpe_is']:6.3f} / OOS {summary['baseline_sharpe_oos']:6.3f}"
              f"  ({summary['baseline']})")
        print(f"IS 최고     : IS {summary['best_sharpe_is']:6.3f} / OOS {summary['best_sharpe_oos']:6.3f}"
              f"  ({summary['best']}) → OOS에서 기준 대비 {gap:+.3f}")
        print(f"워크포워드  :           OOS {summary['wf_sharpe']:6.3f}"
              f"  (OOS를 {summary['wf_folds']}구간으로 나눠 구간마다 직전까지의 Sharpe로 재선택: "
              + " → ".join(f"{row.selected}" for row in out["walkforward"].itertuples()) + ")")
        print(f"Deflated Sharpe ratio: {summary['dsr']:.2f} (시험한 조합 {summary['dsr_n_trials']}개 반영, "
              f"운으로 기대되는 최고 IS Sharpe {summary['dsr_sr0']:.3f}; 0.95 이상이면 유의)")
        print(f"IS–OOS Sharpe 순위 상관(Spearman): {summary['rank_corr_is_oos']:.2f} "
              f"(0에 가까우면 IS 순위가 OOS에서 유지되지 않음 = 과최적화 신호)")
        print("-" * 72)
        if summary["best"] == summary["baseline"]:
            print("판정: 기준 설정이 IS에서도 최고입니다 — 피처 옵션을 바꿀 근거가 없습니다.")
        elif summary["oos_passed"]:
            print("판정: OOS 통과 — IS 최고 조합이 검증 구간에서도 기준 설정보다 Sharpe가 높습니다.")
        else:
            print("판정: OOS 미통과 — IS 최고 조합이 검증 구간에서 기준 설정보다 못합니다(과최적화 가능성). "
                  "기준 설정을 유지합니다.")
        if summary["oos_passed"] and summary["best"] != summary["baseline"] and summary["dsr"] < .95:
            print("  · 다만 Deflated Sharpe가 0.95 미만이라, 조합 수를 감안하면 IS 우위가 우연일 가능성이 남아 있습니다.")
        print(f"권장 옵션: {summary['recommended_cli']}")
        print("=" * 72)
        print("저장된 파일:")
        for path in written:
            print(f"  {path}")

    out.update({"data": data, "written": written})
    return out


def _clip(text: str, width: int = 38) -> str:
    """Cut a label to `width` characters for the console table, marking the cut."""
    text = str(text)
    return text if len(text) <= width else text[:width - 1] + "…"


def main(argv=None) -> int:
    """Parse the command line arguments and run the pipeline, a single inference, or a search."""
    args = build_parser().parse_args(argv)
    if not args.quiet:
        warnings.simplefilter("always", UserWarning)
    if args.search and args.inference:
        raise SystemExit("--search 와 --inference 는 함께 쓸 수 없습니다.")
    if args.search:
        if args.select_penalty:
            warnings.warn("--select-penalty 는 --search 에서 쓰이지 않습니다. 탐색은 피처 옵션만 바꾸고 "
                          "λ는 --jump-penalty 로 고정합니다.")
        run_feature_search(input_path=args.input, outdir=args.outdir, sheet=args.sheet,
                           date_col=args.date_col, close_col=args.close_col, rf_col=args.rf_col,
                           rf_unit=args.rf_unit, trading_days=args.trading_days,
                           start_date=args.start_date, end_date=args.end_date,
                           feature_set=args.feature_set, log_dd=args.log_dd,
                           remove_series=args.remove_series,
                           remove_horizons=args.remove_horizon, warmup=args.warmup,
                           extra_features=args.extra_feature, extra_file=args.extra_file,
                           extra_sheet=args.extra_sheet, extra_date_col=args.extra_date_col,
                           bench_col=args.bench_col, bench_file=args.bench_file,
                           bench_sheet=args.bench_sheet, bench_date_col=args.bench_date_col,
                           bench_close_col=args.bench_close_col, rel_method=args.rel_method,
                           signal_ret=args.signal_ret, backtest_ret=args.backtest_ret,
                           model=args.model, max_feats=args.max_feats,
                           pin_features=args.pin_feature, jump_penalty=args.jump_penalty,
                           window=args.window, min_window=args.min_window,
                           n_components=args.n_components, clip_mul=args.clip_mul,
                           n_init=args.n_init, random_state=args.random_state,
                           refit_start=args.refit_start, cont=not args.no_cont,
                           grid_size=args.grid_size, delay=args.delay, cost_bps=args.cost_bps,
                           buy_cost_bps=args.buy_cost_bps, sell_cost_bps=args.sell_cost_bps,
                           min_cash=args.min_cash, max_cash=args.max_cash,
                           search_sets=args.search_sets, search_log_dd=args.search_log_dd,
                           search_removal=args.search_removal, search_unit=args.search_unit,
                           search_max_subsets=args.search_max_subsets,
                           search_min_improve=args.search_min_improve,
                           search_oos_start=args.search_oos_start,
                           search_oos_frac=args.search_oos_frac,
                           search_wf_folds=args.search_wf_folds, search_jobs=args.search_jobs,
                           search_max_runs=args.search_max_runs, search_top=args.search_top,
                           plot=not args.no_plot, plot_font=args.plot_font,
                           verbose=not args.quiet)
        return 0
    if args.inference:
        if args.hmm:
            warnings.warn("--hmm 은 백테스트 벤치마크라 --inference 모드에서는 무시합니다.")
        if args.backtest_ret != "asset" and not args.select_penalty:
            warnings.warn("--backtest-ret 은 백테스트 옵션이라 --inference 모드에서는 무시합니다. "
                          "국면 자체는 --signal-ret 이 정합니다(--select-penalty 를 주면 λ를 고르는 "
                          "검증 전략에 쓰입니다).")
        run_inference(input_path=args.input, outdir=args.outdir, sheet=args.sheet,
                      date_col=args.date_col, close_col=args.close_col, rf_col=args.rf_col,
                      rf_unit=args.rf_unit, trading_days=args.trading_days,
                      start_date=args.start_date, end_date=args.end_date,
                      feature_set=args.feature_set, log_dd=args.log_dd,
                      remove_series=args.remove_series,
                      remove_horizons=args.remove_horizon, warmup=args.warmup,
                      extra_features=args.extra_feature, extra_file=args.extra_file,
                      extra_sheet=args.extra_sheet, extra_date_col=args.extra_date_col,
                      bench_col=args.bench_col, bench_file=args.bench_file,
                      bench_sheet=args.bench_sheet, bench_date_col=args.bench_date_col,
                      bench_close_col=args.bench_close_col, rel_method=args.rel_method,
                      signal_ret=args.signal_ret,
                      model=args.model, max_feats=args.max_feats,
                      pin_features=args.pin_feature, jump_penalty=args.jump_penalty,
                      window=args.window, min_window=args.min_window,
                      n_components=args.n_components, clip_mul=args.clip_mul,
                      n_init=args.n_init, random_state=args.random_state,
                      cont=not args.no_cont, grid_size=args.grid_size,
                      select_penalty=args.select_penalty, penalty_grid=args.penalty_grid,
                      penalty_val_months=args.penalty_val_months,
                      penalty_jobs=args.penalty_jobs, backtest_ret=args.backtest_ret,
                      delay=args.delay, cost_bps=args.cost_bps,
                      buy_cost_bps=args.buy_cost_bps, sell_cost_bps=args.sell_cost_bps,
                      min_cash=args.min_cash, max_cash=args.max_cash,
                      weight_group=args.weight_group,
                      plot=not args.no_plot, plot_font=args.plot_font,
                      save_features=args.save_features,
                      centroid_distance=args.centroid_distance, excel=args.excel,
                      verbose=not args.quiet)
        return 0
    run_pipeline(input_path=args.input, outdir=args.outdir, sheet=args.sheet,
                 date_col=args.date_col, close_col=args.close_col, rf_col=args.rf_col,
                 rf_unit=args.rf_unit, trading_days=args.trading_days,
                 start_date=args.start_date, end_date=args.end_date,
                 feature_set=args.feature_set, log_dd=args.log_dd,
                 remove_series=args.remove_series,
                 remove_horizons=args.remove_horizon, warmup=args.warmup,
                 extra_features=args.extra_feature, extra_file=args.extra_file,
                 extra_sheet=args.extra_sheet, extra_date_col=args.extra_date_col,
                 bench_col=args.bench_col, bench_file=args.bench_file,
                 bench_sheet=args.bench_sheet, bench_date_col=args.bench_date_col,
                 bench_close_col=args.bench_close_col, rel_method=args.rel_method,
                 signal_ret=args.signal_ret, backtest_ret=args.backtest_ret,
                 model=args.model, max_feats=args.max_feats, pin_features=args.pin_feature,
                 jump_penalty=args.jump_penalty, window=args.window, min_window=args.min_window,
                 n_components=args.n_components, clip_mul=args.clip_mul, n_init=args.n_init,
                 cont=not args.no_cont, grid_size=args.grid_size,
                 random_state=args.random_state, refit_start=args.refit_start,
                 select_penalty=args.select_penalty, penalty_grid=args.penalty_grid,
                 penalty_val_months=args.penalty_val_months, penalty_jobs=args.penalty_jobs,
                 hmm=args.hmm, hmm_window=args.hmm_window, hmm_refit_every=args.hmm_refit_every,
                 hmm_smooth_k=args.hmm_smooth_k, hmm_n_init=args.hmm_n_init,
                 hmm_covariance_type=args.hmm_covariance_type, hmm_simple_ret=args.hmm_simple_ret,
                 delay=args.delay, cost_bps=args.cost_bps, buy_cost_bps=args.buy_cost_bps,
                 sell_cost_bps=args.sell_cost_bps, min_cash=args.min_cash, max_cash=args.max_cash,
                 delays=args.delays,
                 robustness=not args.no_robustness,
                 weight_group=args.weight_group,
                 episodes=not args.no_episodes, episode_state=args.episode_state,
                 episode_horizon=args.episode_horizon,
                 false_signal_return=args.false_signal_return,
                 min_episode_len=args.min_episode_len,
                 drop_false_signal=args.drop_false_signal,
                 similar_target=parse_episode_date(args.similar_target),
                 similar_metrics=args.similar_metric,
                 similar_include_later=args.similar_include_later,
                 similar_top=args.similar_top,
                 path_horizon=args.path_horizon, max_lag=args.max_lag,
                 align_by=args.align_by,
                 plot=not args.no_plot, plot_font=args.plot_font,
                 save_features=args.save_features,
                 centroid_distance=args.centroid_distance, excel=args.excel,
                 verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
