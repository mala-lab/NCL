# -*- coding: utf-8 -*-
import base64
import pickle
import time
import traceback
from typing import List, Any

import numpy as np
import pandas as pd
import os

from ts_benchmark.data.data_pool import DataPool
from ts_benchmark.evaluation.evaluator import Evaluator
from ts_benchmark.evaluation.metrics import classification_metrics_score
from ts_benchmark.evaluation.strategy.constants import FieldNames
from ts_benchmark.evaluation.strategy.strategy import Strategy
from ts_benchmark.models import ModelFactory
from ts_benchmark.utils.data_processing import split_before
from ts_benchmark.utils.random_utils import fix_random_seed

METRIC_EXPAND = {
    'point_metrics': ['P', 'R', 'F1', 'AUC-ROC', 'AUC-PR'],
    'VUS_metrics': ['R-AUC-ROC', 'R-AUC-PR', 'VUS-ROC', 'VUS-PR'],
    'affiliation_metrics': ['Aff-P', 'Aff-R', 'Aff-F1'],
}

class AnomalyDetect(Strategy):

    def __init__(self, strategy_config: dict, evaluator: Evaluator):
        super().__init__(strategy_config, evaluator)
        self.model = None
        self.data_lens = None

    def anomaly_detect(self, series_name: str, model_factory: ModelFactory) -> Any:

        seed = self.strategy_config['seed']
        fix_random_seed(seed)

        model = model_factory()
        try:
            self.model = model
            train_data, train_label, test_data, test_label = self.split_data(
                series_name
            )
            start_fit_time = time.time()
            if hasattr(model, "detect_fit"):
                self.model.detect_fit(train_data, train_label)
            else:
                self.model.fit(train_data, train_label)

            end_fit_time = time.time()
            predict_scores = self.detect(test_data)

            actual_label = test_label.to_numpy().flatten()
            end_inference_time = time.time()

            remaining_length = len(actual_label) - len(predict_scores)
            print(remaining_length)
            # Pad the predict_label array with zeros at the end
            if remaining_length > 0:
                predict_scores = np.pad(
                    predict_scores,
                    (0, remaining_length),
                    mode="constant",
                    constant_values=0,
                )

            single_series_results, log_info = self.evaluator.evaluate_with_log(
                actual=actual_label.astype(float),
                predicted=predict_scores.astype(float)
            )
            print(single_series_results)

            single_series_results += [
                end_fit_time - start_fit_time,
                end_inference_time - end_fit_time,
                series_name,
            ]
        except Exception as e:
            print(f"The series failed: {e}")

        return single_series_results

    def get_sub_seqs_label(self, y, seq_len=100, stride=1):
        seq_starts = np.arange(0, y.shape[0] - seq_len + 1, stride)
        ys = np.array([y[i:i + seq_len] for i in seq_starts])
        y = np.max(ys, axis=1)
        return y

    def split_data(self, data: str):
        raise NotImplementedError

    def detect(self, test_data: pd.DataFrame):
        raise NotImplementedError

    def analyse_embed(self, test_data: pd.DataFrame):
        raise NotImplementedError

    @staticmethod
    def accepted_metrics():
        raise NotImplementedError

    @property
    def field_names(self) -> List[str]:
        expanded = []
        for name in self.evaluator.metric_names:
            expanded.extend(METRIC_EXPAND[name])
        return expanded + [
            FieldNames.FIT_TIME,
            FieldNames.INFERENCE_TIME,
            FieldNames.FILE_NAME,
        ]


class FixedDetectScore(AnomalyDetect):
    REQUIRED_FIELDS = ["train_test_split"]

    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        self.data_lens = len(data)
        train_length = int(self.strategy_config["train_test_split"] * self.data_lens)
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__

class UnFixedDetectScore(AnomalyDetect):
    def split_data(self, series_name: str):
        data = DataPool().get_pool().get_series(series_name)
        data = data.reset_index(drop=True)
        train_length = int(
            DataPool().get_pool().get_series_meta_info(series_name)["train_lens"].item()
        )
        train, test = split_before(data, train_length)
        train_data, train_label = (
            train.loc[:, train.columns != "label"],
            train.loc[:, ["label"]],
        )

        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, train_label, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__

class AllDetectScore(AnomalyDetect):
    def split_data(self, series_name):
        data = DataPool().get_pool().get_series(series_name)
        train = data
        test = data
        train_data, train_label = train.loc[:, train.columns != "label"], None
        test_data, test_label = (
            test.loc[:, train.columns != "label"],
            test.loc[:, ["label"]],
        )
        return train_data, None, test_data, test_label

    def detect(self, test_data):
        return self.model.detect_score(test_data)

    @staticmethod
    def accepted_metrics():
        return classification_metrics_score.__all__
