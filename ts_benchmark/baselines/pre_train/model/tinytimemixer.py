import sys
sys.path.insert(0, 'ts_benchmark/baselines/pre_train/submodules/tsfm')
from torch import nn
from ..submodules.tsfm.tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

class TinyTimeMixer(nn.Module):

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

        self.model = TinyTimeMixerForPrediction.from_pretrained("ts_benchmark/baselines/pre_train/checkpoints/ttm")

    def forward(self, inputs): 
        point_forecast = self.model(inputs)
        forecast = point_forecast.prediction_outputs[:, :self.prediction_length,:]
        embed = [point_forecast.decoder_hidden_state]

        return forecast, embed

    def detect_for_plugin(self, inputs):
        point_forecast = self.model(inputs)
        forecast = point_forecast.prediction_outputs[:, :self.prediction_length, :]
        embed = [point_forecast.decoder_hidden_state]

        return forecast, embed

    def get_settings(self,):
        return self.model.config.decoder_d_model, self.model.config.patch_length, self.model.config.patch_stride, self.context_length//self.model.config.patch_length, self.prediction_length