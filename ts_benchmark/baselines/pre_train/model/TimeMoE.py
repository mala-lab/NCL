import sys

sys.path.insert(0, 'ts_benchmark/baselines/pre_train/submodules/time_moe')
import torch
from torch import nn
import torch.nn.functional as F
# from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
from ..submodules.time_moe.models.modeling_time_moe import TimeMoeForPrediction
from einops import rearrange


class TimeMoE(nn.Module):

    def __init__(
            self,
            config,
            **kwargs,
    ):
        super().__init__()
        self.context_length = config.seq_len
        self.prediction_length = config.pred_len

        self.model = TimeMoeForPrediction.from_pretrained(
            "ts_benchmark/baselines/pre_train/checkpoints/TimeMoE-base"
        )

    def forward(self, inputs):
        n_vars = inputs.shape[-1]
        inputs = rearrange(inputs, "b l c -> (b c) l")
        pred, embed = self.model(input_ids=inputs, max_horizon_length=self.model.config.horizon_lengths[-1])
        pred = rearrange(pred, "(b c) l -> b l c", c=n_vars)

        embed = rearrange(embed, "(b c) p1 d -> b c p1 d", c=n_vars)

        forecast = pred[:, :self.prediction_length, :]

        return forecast, [embed]

    def detect_for_plugin(self, inputs):
        n_vars = inputs.shape[-1]
        inputs = rearrange(inputs, "b l c -> (b c) l")
        pred, embed = self.model(input_ids=inputs, max_horizon_length=self.model.config.horizon_lengths[-1])
        pred = rearrange(pred, "(b c) l -> b l c", c=n_vars)

        embed = rearrange(embed, "(b c) p1 d -> b c p1 d", c=n_vars)

        forecast = pred[:, :self.prediction_length, :]

        return forecast, [embed]

    def get_settings(self, ):
        return self.model.config.hidden_size, 1, 1, self.context_length, self.prediction_length