from typing import Type, Dict, Optional, Tuple
from tqdm import tqdm
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch import optim
from ts_benchmark.plugin.plugin import Plugin
from ts_benchmark.baselines.utils_few import (
    train_val_split,
    anomaly_detection_data_provider,
)
from ts_benchmark.models.model_base import ModelBase

DEFAULT_PreTrain_BASED_HYPER_PARAMS = {
    "freq": "h",
    "num_samples": 100,
    "quantiles_num": 20,
    "batch_size": 32,
    "test_batch_size": 1,
    "num_workers": 0,
    "ckpt_path": "",
    "dataset": "PSM",
    'target_dim': 1,
    'label_len': 96,
    "lr": 0.0001,
    "patience": 3,
    "loss": "MSE",
    "itr": 1,
    "num_epochs": 5,
    "few_shot": 5,
    "sampling_strategy": "uniform",
    "sampling_basis": "sample",
    "is_train": 0,
    "get_train": 0,
    "ending": 0,
    "lradj": "type1",
    "use_p": 1,
    "patch_size": 64,
    "mask_ratio": 0.3,
    "patch_len": 96,
    "horizon": 0,
    "anomaly_ratio": [0.1, 0.5, 1.0, 2, 3, 5.0, 10.0, 15, 20, 25],
    "step": 1,
    "n_embedding": 0,
    "stride": 96
}
RECONSTRUCTION_MODEL = ["UniTS", "Moment"]
FORECAST_MODEL = ["Chronos", "TimerFM", "TinyTimeMixer", "RoseModel", "TimeMoE", "Aurora"]
DEFAULT_PlUGIN_HYPER_PARAMS = {
    "backbone_lradj":"cosine",
    "plugin_lradj":"type1",
    "gama" :0.001,
    "K" : 3,
    "de" : 4,
    "thresold" : 0.3,
    "ablation": "all",
}

class PreTrainConfig:
    def __init__(self, **kwargs):
        for key, value in DEFAULT_PreTrain_BASED_HYPER_PARAMS.items():
            setattr(self, key, value)

        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def pred_len(self):
        return self.horizon

class PluginConfig:
    def __init__(self, **kwargs):
        for key, value in DEFAULT_PlUGIN_HYPER_PARAMS.items():
            setattr(self, key, value)

        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def pred_len(self):
        return self.horizon

class NormalityAdapter(ModelBase):
    def __init__(self, model_name, model_class, **kwargs):
        super(NormalityAdapter, self).__init__()
        self.config = PreTrainConfig(**kwargs)
        self.plugin_config = PluginConfig(**self.config.plugin)
        self.config.plugin = self.plugin_config
        self._model_name = model_name
        self.model_class = model_class
        self.scaler = StandardScaler()
        self.seq_len = self.config.seq_len
        self.win_size = self.config.seq_len

    @staticmethod
    def required_hyper_params() -> dict:
        """
        Return the hyperparameters required by model.

        :return: An empty dictionary indicating that model does not require additional hyperparameters.
        """
        return {}

    @property
    def model_name(self):
        """
        Returns the name of the model.
        """

        return self._model_name

    def detect_hyper_param_tune(self, train_data: pd.DataFrame):
        try:
            freq = pd.infer_freq(train_data.index)
        except Exception as ignore:
            freq = 'S'
        if freq == None:
            raise ValueError("Irregular time intervals")
        elif freq[0].lower() not in ["m", "w", "b", "d", "h", "t", "s"]:
            self.config.freq = "s"
        else:
            self.config.freq = freq[0].lower()

        column_num = train_data.shape[1]
        self.config.enc_in = column_num
        self.config.dec_in = column_num
        self.config.c_out = column_num
        self.config.label_len = 48

    def _padding_time_stamp_mark(
            self, time_stamps_list: np.ndarray, padding_len: int
    ) -> np.ndarray:
        return None

    def forecast(self, horizon: int, series: pd.DataFrame, **kwargs) -> np.ndarray:
        return super().forecast(horizon, series, **kwargs)

    def validate(self, valid_data_loader, criterion):
        return None

    def forecast_fit(
            self, train_valid_data: pd.DataFrame, train_ratio_in_tv: float
    ) -> "ModelBase":
        return None

    def _perform_rolling_predictions(
            self,
            horizon: int,
            input_np: np.ndarray,
            all_mark: np.ndarray,
            all_time_stamp: np.ndarray,
            device: torch.device,
    ) -> list:
        return None

    def _get_rolling_data(
            self,
            input_np: np.ndarray,
            output: Optional[np.ndarray],
            all_mark: np.ndarray,
            all_time_stamp: np.ndarray,
            rolling_time: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return None

    def detect_fit(self, train_data: pd.DataFrame, test_data: pd.DataFrame):
        """
        :param train_data
        """
        if self.model_name in RECONSTRUCTION_MODEL:
            self.paradigm = "reconstruct"
            self.step = self.config.seq_len
        else:
            self.paradigm = "forecast"
            self.step = self.config.pred_len
        self.detect_hyper_param_tune(train_data)
        setattr(self.config, "task_name", "anomaly_detection")
        self.model = self.model_class(self.config)

        config = self.config
        train_data_value, valid_data = train_val_split(train_data, 0.8, None)
        self.scaler.fit(train_data_value.values)

        train_data_value = pd.DataFrame(
            self.scaler.transform(train_data_value.values),
            columns=train_data_value.columns,
            index=train_data_value.index,
        )

        self.train_data_loader = anomaly_detection_data_provider(
            train_data_value,
            batch_size=config.batch_size,
            win_size=config.seq_len,
            step=config.step,
            mode="train",
            pred_len=config.pred_len,
            paradigm=self.paradigm,
        )

        if self.model_name == "Chronos":
            total_params = sum(p.numel() for p in self.model.pipeline.model.parameters())
            print(f"Total parameters: {total_params}")
        else:
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"Total parameters: {total_params}")

        self.model = Plugin(backbone=self.model, configs=self.config, model_name=self.model_name)
        print(
            "---------------------------------------------------------- Normality + ",
            self.model_name,
        )


        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config.is_train:
            # Define the loss function and optimizer
            criterion = nn.MSELoss()
            self.model.to(self.device)
            total_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            print(f"Total trainable parameters: {total_params}")
            optimizer = optim.Adam(self.model.parameters(), lr=config.lr)

            for epoch in range(config.num_epochs):
                t1 = time.time()
                self.model.train()
                for i, (input, target) in enumerate(self.train_data_loader):
                    optimizer.zero_grad()
                    input = input[:config.few_shot].float().to(self.device)
                    target = target[:config.few_shot].float().to(self.device)

                    output, loss_tc = self.model(input)
                    loss = criterion(output, target) + loss_tc

                    loss.requires_grad_(True)
                    with torch.autograd.detect_anomaly():
                        loss.backward(retain_graph=True)
                    optimizer.step()
                    break
                t = time.time() - t1
                print(f'epoch{epoch + 1:3d}, '
                      f'training loss: {loss.item():.6f}, '
                      f'time: {t:.1f}s')

    def detect_score(self, test: pd.DataFrame) -> np.ndarray:
        test = pd.DataFrame(
            self.scaler.transform(test.values), columns=test.columns, index=test.index
        )

        if self.model is None:
            raise ValueError("Model not trained. Call the fit() function first.")

        config = self.config

        self.test_loader = anomaly_detection_data_provider(
            test,
            batch_size=config.batch_size,
            win_size=config.seq_len,
            step=1,
            mode="test",
            pred_len=config.pred_len,
            paradigm=self.paradigm,
        )

        self.model.to(self.device)
        self.model.eval()
        self.anomaly_criterion = nn.MSELoss(reduce=False)

        attens_energy = []
        test_labels = []
        for i, (batch_x, batch_y) in enumerate(tqdm(self.test_loader, desc="Testing")):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)

            outputs, score_tc = self.model(batch_x)
            score = torch.mean(torch.mean(self.anomaly_criterion(batch_y, outputs), dim=-1), dim=-1)
            score_np = score.detach().cpu().numpy()
            score_tc_np = score_tc.detach().cpu().numpy()
            scale = score_np.mean() / (score_tc_np.mean() + 1e-8)
            score = score_np + scale * score_tc_np
            attens_energy.append(score)
            test_labels.append(batch_y)

        if attens_energy and all(arr.ndim > 0 for arr in attens_energy):
            attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)

        if self.paradigm == "reconstruct":
            test_energy = np.pad(attens_energy, (math.ceil((config.seq_len - 1) / 2), (config.seq_len - 1) // 2), mode='constant',
                            constant_values=(attens_energy[0], attens_energy[-1]))
        else:
            test_energy = np.pad(attens_energy, (config.seq_len, 0), mode='constant', constant_values=attens_energy[0])

        return test_energy

def generate_model_factory(
        model_name: str, model_class: type, required_args: dict
) -> Dict:
    """
    Generate model factory information for creating Transformer Adapters model adapters.

    :param model_name: Model name.
    :param model_class: Model class.
    :param required_args: The required parameters for model initialization.
    :return: A dictionary containing model factories and required parameters.
    """

    def model_factory(**kwargs) -> NormalityAdapter:
        """
        Model factory, used to create TransformerAdapter model adapter objects.

        :param kwargs: Model initialization parameters.
        :return:  Model adapter object.
        """
        return NormalityAdapter(model_name, model_class, **kwargs)

    return {
        "model_factory": model_factory,
        "required_hyper_params": required_args,
    }


def Normality_adapter(model_info: Type[object]) -> object:
    if not isinstance(model_info, type):
        raise ValueError("the model_info does not exist")

    return generate_model_factory(
        model_name=model_info.__name__,
        model_class=model_info,
        required_args={
            "seq_len": "input_chunk_length",
            "horizon": "output_chunk_length",
            "norm": "norm",
        },
    )