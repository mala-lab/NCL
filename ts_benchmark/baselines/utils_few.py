# -*- coding: utf-8 -*-
import datetime
import random
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Sampler
import math
from ts_benchmark.utils.data_processing import split_before


class SlidingWindowDataLoader:
    """
    SlidingWindDataLoader class.

    This class encapsulates a sliding window data loader for generating time series training samples.
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        batch_size: int = 1,
        history_length: int = 10,
        prediction_length: int = 2,
        shuffle: bool = True,
    ):
        """
        Initialize SlidingWindDataLoader.

        :param dataset: Pandas DataFrame containing time series data.
        :param batch_size: Batch size.
        :param history_length: The length of historical data.
        :param prediction_length: The length of the predicted data.
        :param shuffle: Whether to shuffle the dataset.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.history_length = history_length
        self.prediction_length = prediction_length
        self.shuffle = shuffle
        self.current_index = 0

    def __len__(self) -> int:
        """
        Returns the length of the data loader.

        :return: The length of the data loader.
        """
        return len(self.dataset) - self.history_length - self.prediction_length + 1

    def __iter__(self) -> "SlidingWindowDataLoader":
        """
        Create an iterator and return.

        :return: Data loader iterator.
        """
        if self.shuffle:
            self._shuffle_dataset()
        self.current_index = 0
        return self

    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate data for the next batch.

        :return: A tuple containing input data and target data.
        """
        if self.current_index >= len(self):
            raise StopIteration

        batch_inputs = []
        batch_targets = []
        for _ in range(self.batch_size):
            window_data = self.dataset.iloc[
                self.current_index : self.current_index
                + self.history_length
                + self.prediction_length,
                :,
            ]
            if len(window_data) < self.history_length + self.prediction_length:
                raise StopIteration  # Stop iteration when the dataset is less than one window size and prediction step size

            inputs = window_data.iloc[: self.history_length].values
            targets = window_data.iloc[
                self.history_length : self.history_length + self.prediction_length
            ].values

            batch_inputs.append(inputs)
            batch_targets.append(targets)
            self.current_index += 1

        # Convert NumPy array to PyTorch tensor
        batch_inputs = torch.tensor(batch_inputs, dtype=torch.float32)
        batch_targets = torch.tensor(batch_targets, dtype=torch.float32)

        return batch_inputs, batch_targets

    def _shuffle_dataset(self):
        """
        Shuffle the dataset.
        """
        self.dataset = self.dataset.sample(frac=1).reset_index(drop=True)


def train_val_split(train_data, ratio, seq_len):
    if ratio == 1:
        return train_data, None

    elif seq_len is not None:
        border = int((train_data.shape[0]) * ratio)

        train_data_value, valid_data_rest = split_before(train_data, border)
        train_data_rest, valid_data = split_before(train_data, border - seq_len)
        return train_data_value, valid_data
    else:
        border = int((train_data.shape[0]) * ratio)

        train_data_value, valid_data_rest = split_before(train_data, border)
        return train_data_value, valid_data_rest

class ReconstructLoader(object):
    def __init__(self, data, win_size, step, mode="train", sampling_rate=1):
        self.mode = mode
        self.sampling_rate = sampling_rate
        self.step = step
        self.win_size = win_size
        self.data = data
        self.test_labels = data

        self.internal = 1
        if self.mode == "train":
            self.internal = int(1 // self.sampling_rate)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.mode == "train":
            return int(((self.data.shape[0] - self.win_size) // self.step + 1) * self.sampling_rate)
        elif self.mode == "val":
            return (self.data.shape[0] - self.win_size) // self.step + 1
        elif self.mode == "test":
            return (self.data.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.data.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step * self.internal
        if self.mode == "train":
            return np.float32(self.data[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.data[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.data[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.data[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])

class ForecastLoader(object):
    def __init__(self, data, win_size, step, mode="train", sampling_rate=1, pred_len=1):
        self.mode = mode
        self.sampling_rate = sampling_rate
        self.step = step
        self.win_size = win_size
        self.data = data
        self.test_labels = data
        self.pred_len = pred_len

        self.internal = 1
        if self.mode == "train":
            self.internal = int(1 // self.sampling_rate)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.mode == "train":
            return int(((self.data.shape[0] - self.win_size - self.pred_len) // self.step + 1) * self.sampling_rate)
        elif self.mode == "val":
            return (self.data.shape[0] - self.win_size - self.pred_len) // self.step + 1
        elif self.mode == "test":
            return (self.data.shape[0] - self.win_size - self.pred_len) // self.step + 1
        else:
            return (self.data.shape[0] - self.win_size - self.pred_len) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step * self.internal
        if self.mode == "train":
            return np.float32(self.data[index:index + self.win_size]), np.float32(self.test_labels[index + self.win_size:index + self.win_size + self.pred_len])
        elif (self.mode == 'val'):
            return np.float32(self.data[index:index + self.win_size]), np.float32(self.test_labels[index + self.win_size:index + self.win_size + self.pred_len])
        elif (self.mode == 'test'):
            return np.float32(self.data[index:index + self.win_size]), np.float32(self.test_labels[index + self.win_size:index + self.win_size + self.pred_len])
        else:
            return np.float32(self.data[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size + self.win_size:index // self.step * self.win_size + self.win_size + self.pred_len])


def anomaly_detection_data_provider(data, batch_size, win_size=100, step=100, mode='train', sampling_rate=1, pred_len=1, paradigm="forecast"):
    if paradigm == "forecast":
        dataset = ForecastLoader(data, win_size, step, mode, sampling_rate, pred_len)
    elif paradigm == "reconstruct":
        dataset = ReconstructLoader(data, win_size, step, mode, sampling_rate)
    # dataset = ForecastLoader(data, win_size, step, mode, sampling_rate, pred_len)

    shuffle = False
    if mode == "train" or mode == "val":
        shuffle = True

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=shuffle,
                             num_workers=0,
                             drop_last=False)
    return data_loader