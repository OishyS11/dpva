import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchaudio
from torchaudio.datasets.utils import _load_waveform
from pathlib import Path
from torchvggish import vggish, vggish_input, vggish_params, mel_features

from torch.utils.data import Dataset, DataLoader

def _label_convert(labels):
    MIN=1
    MAX=5
    scaled_labels = -1 + 2 * (labels - MIN) / (MAX - MIN)

    return scaled_labels

_SAMPLE_RATE = 16000
def _get_wavs_paths(data_dir):
    wav_dir = data_dir / "sentences" / "wav"
    wav_paths = sorted(str(p) for p in wav_dir.glob("*/*.wav"))
    relative_paths = []
    for wav_path in wav_paths:
        start = wav_path.find("Session")
        wav_path = wav_path[start:]
        relative_paths.append(wav_path)
    return relative_paths

class IEMOCAPVAD(Dataset):
    # Refer to: https://pytorch.org/audio/2.5.0/_modules/torchaudio/datasets/iemocap.html#IEMOCAP
    def __init__(self,
        root ,
        sessions = (1, 2, 3, 4, 5),
        utterance_type = None,
        model_type = "wav2vec", # "vggish"
        ):
        assert model_type in ["vggish", "wav2vec", "wav2vec-l"], f"Invalid model_type: {model_type}"
        self.model_type = model_type

        root = Path(root)
        self._path = root / "IEMOCAP"
        self.sample_rate = 16000

        if not os.path.isdir(self._path):
            raise RuntimeError("Dataset not found.")

        if utterance_type not in ["scripted", "improvised", None]:
            raise ValueError("utterance_type must be one of ['scripted', 'improvised', or None]")

        all_data = []
        self.data = []
        self.mapping = {}

        for session in sessions:
            session_name = f"Session{session}"
            session_dir = self._path / session_name

            # get wav paths
            wav_paths = _get_wavs_paths(session_dir)
            for wav_path in wav_paths:
                wav_stem = str(Path(wav_path).stem)
                all_data.append(wav_stem)

            # add labels
            label_dir = session_dir / "dialog" / "EmoEvaluation"
            query = "*.txt"
            if utterance_type == "scripted":
                query = "*script*.txt"
            elif utterance_type == "improvised":
                query = "*impro*.txt"
            label_paths = label_dir.glob(query)

            for label_path in label_paths:
                with open(label_path, "r") as f:
                    for line in f:
                        if not line.startswith("["):
                            continue
                        line = re.split("[\t\n]", line)
                        wav_stem = line[1]
                        label = line[2]
                        vad_str = line[3]
                        if wav_stem not in all_data:
                            continue
                        #  
                        if label not in ["neu", "hap", "ang", "sad", "exc", "fru",]: 
                            continue
                        self.mapping[wav_stem] = {}
                        self.mapping[wav_stem]["label"] = label
                        self.mapping[wav_stem]["vad"] = eval(vad_str)                        

            for wav_path in wav_paths:
                wav_stem = str(Path(wav_path).stem)
                if wav_stem in self.mapping:
                    self.data.append(wav_stem)
                    self.mapping[wav_stem]["path"] = wav_path

    def get_metadata(self, n: int):
        wav_stem = self.data[n]
        wav_path = self.mapping[wav_stem]["path"]
        label = self.mapping[wav_stem]["label"]
        vad = self.mapping[wav_stem]["vad"] 
        speaker = wav_stem.split("_")[0]
        return (wav_path, _SAMPLE_RATE, wav_stem, label, vad, speaker)

    def __get_raw_item__(self, n: int):
        metadata = self.get_metadata(n)
        waveform = _load_waveform(self._path, metadata[0], metadata[1])
        return (waveform,) + metadata[1:]
        
    def __getitem__(self, index):
        audio, rate, file_name, label, vad, speaker  =  self.__get_raw_item__(index)

        audio = audio.mean(0, keepdim=True)
        c, n = audio.shape

        if rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=rate, new_freq=self.sample_rate)
            audio = resampler(audio)

        target_length = self.sample_rate*1
        if n > target_length:
            step = n // target_length
            audio = audio[:, ::step][:, :target_length]
        
        else:
            padding_needed = target_length - n
            audio = F.pad(audio, (0, padding_needed), mode='constant', value=0) 
        vad_uni = [_label_convert(v) for v in vad] 

        if self.model_type == "vggish":
            log_mel = mel_features.log_mel_spectrogram(
                audio.flatten().numpy(),
                audio_sample_rate=vggish_params.SAMPLE_RATE,
                log_offset=vggish_params.LOG_OFFSET,
                window_length_secs=vggish_params.STFT_WINDOW_LENGTH_SECONDS,
                hop_length_secs=vggish_params.STFT_HOP_LENGTH_SECONDS,
                num_mel_bins=vggish_params.NUM_MEL_BINS,
                lower_edge_hertz=vggish_params.MEL_MIN_HZ,
                upper_edge_hertz=vggish_params.MEL_MAX_HZ)
            features_sample_rate = 1.0 / vggish_params.STFT_HOP_LENGTH_SECONDS
            example_window_length = int(round(
                vggish_params.EXAMPLE_WINDOW_SECONDS * features_sample_rate))
            example_hop_length = int(round(
                vggish_params.EXAMPLE_HOP_SECONDS * features_sample_rate))
            log_mel_examples = mel_features.frame(
                log_mel,
                window_length=example_window_length,
                hop_length=example_hop_length)

            log_mel_examples = torch.tensor(
                    log_mel_examples, requires_grad=True)[:, None, :, :].float()

            return log_mel_examples.squeeze(1), torch.tensor(vad_uni[:2])
        else:
            return audio.squeeze(0), torch.tensor(vad_uni[:2]) 

    def __len__(self):
        return len(self.data)