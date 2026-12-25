import sys

sys.path.insert(0, 'ts_benchmark/baselines/pre_train/submodules/aurora')
from torch import nn
from ..submodules.aurora.modeling_aurora import AuroraForPrediction
from einops import rearrange

class Aurora(nn.Module):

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

        self.model = AuroraForPrediction.from_pretrained("ts_benchmark/baselines/pre_train/checkpoints/aurora")

    def forward(self, inputs):
        n_vars = inputs.shape[-1]
        inputs = rearrange(inputs, "b l c -> (b c) l")
        pred, embed = self.model(input_ids=inputs, max_output_length=self.model.config.token_len,
                                     inference_token_len=self.model.config.token_len)
        pred = rearrange(pred, "(b c) s l -> s b l c", c=n_vars)
        pred = pred.mean(0)

        embed = rearrange(embed, "(b c) p1 d -> b c p1 d", c=n_vars)

        forecast = pred[:, :self.prediction_length, :]

        return forecast, [embed]

    def detect_for_plugin(self, inputs):
        n_vars = inputs.shape[-1]
        inputs = rearrange(inputs, "b l c -> (b c) l")
        pred, embed = self.model(input_ids=inputs, max_output_length=self.model.config.token_len,
                                 inference_token_len=self.model.config.token_len)
        pred = rearrange(pred, "(b c) s l -> s b l c", c=n_vars)
        pred = pred.mean(0)

        embed = rearrange(embed, "(b c) p1 d -> b c p1 d", c=n_vars)

        forecast = pred[:, :self.prediction_length, :]

        return forecast, [embed]

    def get_settings(self, ):
        return self.model.config.hidden_size, self.model.config.token_len, self.model.config.token_len, self.context_length // self.model.config.token_len, self.prediction_length