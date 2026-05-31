import torch
import torch.nn as nn
import torch.nn.functional as F

import torchaudio
from torchvggish import vggish, vggish_input, vggish_params, mel_features

class RegressionHead(nn.Module):
    def __init__(self, input_dim=128, output_dim=2):
        super(RegressionHead, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm1d(64),
            nn.Linear(64, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


class SERWav2Vec(nn.Module):
    def __init__(self, input_dim=768):
        super(SERWav2Vec, self).__init__()

        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        layers = range(9,12)
        if input_dim == 1024:
            bundle = torchaudio.pipelines.WAV2VEC2_LARGE
            layers = range(21,24)
        self.model_wav2vec = bundle.get_model()

        for name, param in self.model_wav2vec.named_parameters():
            if any(str(num) in name for num in layers):
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.regression = RegressionHead(input_dim=input_dim, output_dim=2)
    
    def forward(self, x):
        x, _ = self.model_wav2vec(x)
        x = x.mean(dim=1)
        x = self.regression(x)
        return x

class SERVGGish(nn.Module):
    def __init__(self):
        super(SERVGGish, self).__init__()
        model_urls = {
            'vggish': 'https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth'
        }
        self.vggish_pre = vggish.VGGish(urls=model_urls, pretrained=True, preprocess=False, postprocess=False)

        for param in self.vggish_pre.parameters():
            param.requires_grad = False
        for name, param in self.vggish_pre.named_parameters():
            if name.startswith('embeddings') or any(str(i) in name for i in range(11, 15)):
                param.requires_grad = True

        self.regression = RegressionHead(input_dim=128, output_dim=2)

    def forward(self, x):
        features = self.vggish_pre(x)
        return self.regression(features)

class SERVGGishSep(nn.Module):
    def __init__(self):
        super(SERVGGishSep, self).__init__()
        model_urls = {
            'vggish': 'https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth'
        }
        self.vggish_pre = vggish.VGGish(urls=model_urls, pretrained=True, preprocess=False, postprocess=False)

        for param in self.vggish_pre.parameters():
            param.requires_grad = False
        for name, param in self.vggish_pre.named_parameters():
            if name.startswith('embeddings') or any(str(i) in name for i in range(11, 15)):
                param.requires_grad = True

        self.regression = RegressionHead(input_dim=128, output_dim=1)

    def forward(self, x):
        features = self.vggish_pre(x)
        return self.regression(features)