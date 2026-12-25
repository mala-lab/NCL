# -*- coding: utf-8 -*-
from ts_benchmark.evaluation.strategy.fixed_forecast import FixedForecast
from ts_benchmark.evaluation.strategy.anomaly_detect import FixedDetectScore, UnFixedDetectScore, \
    AllDetectScore
from ts_benchmark.evaluation.strategy.rolling_forecast import RollingForecast

STRATEGY = {
    "fixed_forecast": FixedForecast,
    "rolling_forecast": RollingForecast,
    "fixed_detect_score": FixedDetectScore,
    "unfixed_detect_score": UnFixedDetectScore,
    "all_detect_score": AllDetectScore,
}