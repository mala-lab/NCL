import sys

import torch
sys.path.insert(0, 'ts_benchmark/baselines/pre_train/submodules/moment')

from einops import rearrange
from torch import nn

from ..submodules.moment.momentfm import MOMENTPipeline

class Moment(nn.Module):

    def __init__(
        self,
        config,
        **kwargs,
    ):
        super().__init__()
        self.context_length = config.seq_len
        self.prediction_length = config.pred_len
        self.target_dim = config.target_dim
        self.freq = config.freq
        self.dataset = config.dataset

        self.model = MOMENTPipeline.from_pretrained(
            "ts_benchmark/baselines/pre_train/checkpoints/Moment-base",
            model_kwargs={"task_name": "reconstruction"},
        )
        self.model.init()
        

    def forward(self, inputs):
        
        B, L, K = inputs.shape
        inputs = rearrange(inputs, 'b l k -> b k l')

        padding_size = 8 - (L % 8)
        padding_patch_layer = nn.ReplicationPad1d((0, padding_size))
        inputs = padding_patch_layer(inputs)
        point_forecast = self.model(x_enc=inputs)
        forecast = point_forecast.reconstruction[:, :, :self.context_length]
        output = rearrange(forecast, 'b k l -> b l k', b=B, k=K)
        embed = torch.stack(point_forecast.hidden_states, dim=0)
        embed = rearrange(embed, 'l (b k) p1 d -> l b k p1 d', b=B, k=K)
        return output, embed

    def detect_for_plugin(self, inputs):
        B, L, K = inputs.shape
        inputs = rearrange(inputs, 'b l k -> b k l')

        padding_size = 8 - (L % 8)
        padding_patch_layer = nn.ReplicationPad1d((0, padding_size))
        inputs = padding_patch_layer(inputs)
        point_forecast = self.model(x_enc=inputs)
        forecast = point_forecast.reconstruction[:, :, :self.context_length]
        output = rearrange(forecast, 'b k l -> b l k', b=B, k=K)
        embed = torch.stack(point_forecast.hidden_states, dim=0)
        embed = rearrange(embed, 'l (b k) p1 d -> l b k p1 d', b=B, k=K)
        return output, embed

    def get_settings(self,):
        return self.model.config.d_model, self.model.config.patch_len, self.model.config.patch_stride_len, self.context_length//self.model.config.patch_len + 1, self.context_length