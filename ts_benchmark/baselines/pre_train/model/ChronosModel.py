# ---------------------------------------------------------------------------------
# Portions of this file are derived from Chronos
# - Source: https://github.com/amazon-science/chronos-forecasting
# - Paper: Chronos: Learning the Language of Time Series
# - License: Apache License 2.0
#
# We thank the authors for their contributions.
# ---------------------------------------------------------------------------------
import sys
sys.path.insert(0, 'ts_benchmark/baselines/pre_train/submodules/chronos')
import torch
from ts_benchmark.baselines.pre_train.submodules.chronos import ChronosBoltPipeline
from einops import rearrange
from torch import nn

class Chronos(nn.Module):
    def __init__(
        self,
        config,
        model_size: str = 'base',
        **kwargs
    ):
        super().__init__(**kwargs)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.context_length = config.seq_len
        self.prediction_length = config.pred_len
        self.pred_len = self.prediction_length

        # Load Chronos
        self.pipeline = ChronosBoltPipeline.from_pretrained(
            "ts_benchmark/baselines/pre_train/checkpoints/chronos",
            device_map="cuda",
            torch_dtype=torch.bfloat16,
        )

    def forward(self, inputs):
        
        B, _, K = inputs.shape
        inputs = rearrange(inputs, 'b l k -> (b k) l').cpu()

        context = [inputs[i] for i in range(B*K)]

        inner_batch_size = 12

        forecast_samples = []
        embed = []

        for i in range(0, len(context), inner_batch_size):
            batch_context = context[i:i + inner_batch_size]
            batch_forecast_samples, batch_embed = self.pipeline.predict(
                batch_context,
                prediction_length=self.pred_len,
                limit_prediction_length=False
            )
            forecast_samples.append(batch_forecast_samples)
            embed.append(batch_embed)
        
        forecast_samples = torch.cat(forecast_samples, dim=0)
        prob_forecast = rearrange(forecast_samples, '(b k) s l -> b s l k', b=B, k=K)
        embed = torch.cat(embed, dim=1) # (layers, (batch * channels), patch_lens, dims)
        embed = rearrange(embed, 'l (b k) p1 d -> l b k p1 d', b=B, k=K)

        return prob_forecast[:, 5, :, :].to(self.device), embed

    def get_settings(self,):
        return self.pipeline.model.config.d_model, self.pipeline.model.chronos_config.input_patch_size, self.pipeline.model.chronos_config.input_patch_stride, self.context_length//self.pipeline.model.chronos_config.input_patch_size + 1, self.prediction_length

    def detect_for_plugin(self, inputs):
        B, _, K = inputs.shape
        inputs = rearrange(inputs, 'b l k -> (b k) l').cpu()

        context = [inputs[i] for i in range(B * K)]

        inner_batch_size = 12
        # inner_batch_size = 16

        forecast_samples = []
        embed = []

        for i in range(0, len(context), inner_batch_size):
            batch_context = context[i:i + inner_batch_size]
            batch_forecast_samples, batch_embed = self.pipeline.predict(
                batch_context,
                prediction_length=self.pred_len,
                limit_prediction_length=False
            )
            forecast_samples.append(batch_forecast_samples)
            embed.append(batch_embed)

        forecast_samples = torch.cat(forecast_samples, dim=0)
        prob_forecast = rearrange(forecast_samples, '(b k) s l -> b s l k', b=B, k=K)
        embed = torch.cat(embed, dim=1)  # (layers, (batch * channels), patch_lens, dims)
        embed = rearrange(embed, 'l (b k) p1 d -> l b k p1 d', b=B, k=K)

        return prob_forecast[:, 5, :, :].to(self.device), embed