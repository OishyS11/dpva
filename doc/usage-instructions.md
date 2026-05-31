# Dimensional Prediction of Valence and Arousal (DPVA) model

This repository contains code for training and evaluating Dimensional
Prediction of Valence and Arousal (DPVA) models using the IEMOCAP dataset. It
supports two pretrained models: `wav2vec` (in both `base` and `large` forms)
and `vggish`. Two training modes are available: **joint** prediction (valence
and arousal predicted together) and **separated** prediction (valence and
arousal predicted independently). **Separated prediction is only supported with
the `vggish` model.**

##  Directory Structure

```
├── doc/ # Documentation files
│ └── README.md 
├── src/ # Source code
│ ├── models.py # Model definitions 
│ ├── dataset.py # Dataset handling and preprocessing
│ ├── utils.py # Utility functions 
│ └── train.py # Training and evaluation logic
├── scripts/ 
  └── dpvarun
```

##  Requirements

Install dependencies:

```bash
 torch torchaudio numpy scikit-learn scipy
```

##  Dataset

This project uses the [IEMOCAP](https://sail.usc.edu/iemocap/) dataset.
Download and extract the dataset, then place it in the appropriate location.
Update the `--dataset_path` argument to point to the root of your extracted
dataset directory.

## VGGish 

This codebase requires the `torchvggish` repository for VGGish feature
extraction. Clone it into your working directory with:

```bash
git clone https://github.com/harritaylor/torchvggish.git
```

##  Usage

Run the training pipeline with customizable options:

### Example: Joint prediction using `wav2vec`

```bash
python ./src/train.py --model_type wav2vec --num_epochs 30
```

### Example: Separated prediction using `vggish`

```bash
python ./src/train.py --model_type vggish --mode sep --batch_size 64
```

### All arguments

| Argument           | Description                                                  |
|--------------------|--------------------------------------------------------------|
| `--dataset_path`   | Path to the root directory of the IEMOCAP dataset            |
| `--model_type`     | Model architecture: `wav2vec`, `wav2vec-l`, or `vggish`      |
| `--mode`           | Training mode: `joint` or `sep`                              |
| `--batch_size`     | Batch size used during training                              |
| `--learning_rate`  | Learning rate for the optimizer                              |
| `--num_epochs`     | Number of training epochs                                    |
| `--saved_path`     | Path to directory for saving model checkpoints and outputs   |


##  Models

- `SERWav2Vec`: Based on pretrained [Wav2Vec 2.0](https://arxiv.org/abs/2006.11477)
- `SERVGGish`: Based on pretrained [VGGish](https://arxiv.org/abs/1609.09430)
- `SERVGGishSep`: Variant of `SERVGGish` for **separate** valence and arousal prediction

##  Notes

- This implementation currently supports only the valence and arousal
  prediction task.
- For separated mode, two models are trained independently: one for valence and
  one for arousal.
