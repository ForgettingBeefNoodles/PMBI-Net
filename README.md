# PMBI-Net

PyTorch implementation of **Periodic Prior-Guided Multi-Granularity Bidirectional Interaction Network for Traffic Flow Forecasting**.

## Setup

```bash
python -m pip install -r requirements.txt
```

Download [`PMBI-Net-datasets-v1.zip`](https://github.com/ForgettingBeefNoodles/PMBI-Net/releases/download/pretrained-v1/PMBI-Net-datasets-v1.zip) and extract it in the repository root. It contains the exact five benchmark files used for the pretrained results. See [`dataset/README.md`](dataset/README.md) for sources and checksums.

## Training and evaluation

Run from the repository root. The example uses PEMS04 with a 96-step forecast horizon.

```bash
python run.py --config configs/pmbi_hparams.py --exp_key PEMS04_96 --is_training 1
python run.py --config configs/pmbi_hparams.py --exp_key PEMS04_96 --is_training 0
```

Set `--exp_key` to `<dataset>_<horizon>`. PeMS supports 12, 24, 48, and 96 steps. Traffic supports 96, 192, 336, and 720 steps. Checkpoints and metrics are saved in `runs/`.

## Pretrained checkpoints

Download `PMBI-Net-pretrained-v1.zip` from the [pretrained release](https://github.com/ForgettingBeefNoodles/PMBI-Net/releases/tag/pretrained-v1) and extract it in the repository root as well.

```bash
python TestPreTrain.py --exp_key PEMS04_96
python TestPreTrain.py --exp_key all --csv pretrained_results.csv
```

The archive covers all 20 PMBI-Net Full tasks for PeMS and Traffic (seed 2024). The script verifies the data and checkpoint hashes, checks the training scaler, and compares full-test MSE and MAE in standardized space against the reported run. Use `--device cpu` if needed. Minor floating-point differences across hardware are allowed.

## License and acknowledgment

PMBI-Net builds on [TQNet](https://github.com/ACAT-SCUT/TQNet). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
