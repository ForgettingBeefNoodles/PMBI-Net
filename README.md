# PMBI-Net

PyTorch implementation of **Periodic Prior-Guided Multi-Granularity Bidirectional Interaction Network for Traffic Flow Forecasting**.

## Setup

```bash
python -m pip install -r requirements.txt
```

Download the benchmark files from the [TQNet data source](https://github.com/ACAT-SCUT/TQNet#data-preparation) and place `PEMS03.npz`, `PEMS04.npz`, `PEMS07.npz`, `PEMS08.npz`, or `Traffic.csv` directly in `dataset/`.

## Training and evaluation

Run from the repository root. The example uses PEMS04 with a 96-step forecast horizon.

```bash
python run.py --config configs/pmbi_hparams.py --exp_key PEMS04_96 --is_training 1
python run.py --config configs/pmbi_hparams.py --exp_key PEMS04_96 --is_training 0
```

Set `--exp_key` to `<dataset>_<horizon>`. PeMS supports 12, 24, 48, and 96 steps. Traffic supports 96, 192, 336, and 720 steps. Checkpoints and metrics are saved in `runs/`.

## License and acknowledgment

PMBI-Net builds on [TQNet](https://github.com/ACAT-SCUT/TQNet). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
