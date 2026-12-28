"""Reproduce the reported test metrics from the published PMBI-Net weights."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from exp.exp_pmbi import PMBIExperiment, file_hash


def verified(root, name, digest):
    path = root / name
    if not path.is_file():
        raise ValueError(f'Missing file: {path}')
    if file_hash(path) != digest:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


def evaluate(entry, weights_dir, data_dir, use_cuda):
    cfg = entry['args']
    verified(data_dir, cfg['data_path'], entry['dataset_sha256'])
    weights = verified(weights_dir, entry['checkpoint'], entry['checkpoint_sha256'])
    scaler_file = verified(weights_dir, entry['scaler'], entry['scaler_sha256'])
    args = argparse.Namespace(**{**cfg, 'root_path': str(data_dir), 'use_gpu': use_cuda})
    exp = PMBIExperiment(args)
    exp.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    exp.model.eval()
    dataset, loader = exp._get_data('test')
    if loader.drop_last or not isinstance(loader.sampler, SequentialSampler):
        raise ValueError('Expected all test windows in order, including the last partial batch')
    with np.load(scaler_file, allow_pickle=False) as saved:
        for name in ('mean', 'scale', 'var'):
            np.testing.assert_allclose(getattr(dataset.scaler, name + '_'), saved[name],
                                       rtol=1e-9, atol=1e-12, err_msg=f'Training scaler {name}')

    squared = absolute = 0.0
    samples = elements = 0
    with torch.inference_mode():
        for batch in loader:
            output, target, _ = exp.batch(batch)
            diff = output.cpu().numpy().astype(np.float64) - target.cpu().numpy()
            squared += np.square(diff).sum()
            absolute += np.abs(diff).sum()
            samples += diff.shape[0]
            elements += diff.size
    expected = entry['expected']
    if (samples, elements) != (expected['test_samples'], expected['test_elements']):
        raise ValueError('Test coverage differs from the published run')
    mse, mae = float(squared / elements), float(absolute / elements)
    matched = all(math.isclose(actual, expected[key], rel_tol=1e-5, abs_tol=1e-7)
                  for key, actual in (('mse', mse), ('mae', mae)))
    params = sum(p.numel() for p in exp.model.parameters())
    if params != expected['params']:
        raise ValueError('Model parameter count differs from the published run')
    return dict(task=entry['task'], seed=cfg['random_seed'], samples=samples, params=params,
                device=str(exp.device), mse=mse, expected_mse=expected['mse'],
                mae=mae, expected_mae=expected['mae'], status='PASS' if matched else 'MISMATCH')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp_key', default='PEMS04_96', help='Dataset and horizon, or all')
    parser.add_argument('--weights_dir', type=Path, default=Path('pretrained'))
    parser.add_argument('--data_dir', type=Path, default=Path('dataset'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--csv', type=Path, help='Optional result CSV (must not already exist)')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    use_cuda = args.device != 'cpu' and torch.cuda.is_available()
    weights_dir = args.weights_dir.resolve()
    data_dir = args.data_dir.resolve()
    manifest_path = weights_dir / 'manifest.json'
    if not manifest_path.is_file():
        parser.error(f'Missing {manifest_path}. Extract the pretrained release archive first.')
    if args.csv and args.csv.exists():
        parser.error(f'Refusing to overwrite {args.csv}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('version') != 1:
        parser.error('Unsupported pretrained manifest version')
    entries = [entry for entry in manifest['runs'] if args.exp_key in ('all', entry['task'])]
    if not entries:
        parser.error('Unknown task. Available: ' + ', '.join(entry['task'] for entry in manifest['runs']))
    results = []
    for entry in entries:
        try:
            result = evaluate(entry, weights_dir, data_dir, use_cuda)
            print(f"{result['task']}: MSE {result['mse']:.9f} (ref {result['expected_mse']:.9f}), "
                  f"MAE {result['mae']:.9f} (ref {result['expected_mae']:.9f}), "
                  f"{result['samples']} windows [{result['status']}]")
        except (ValueError, AssertionError, OSError, RuntimeError) as exc:
            result = dict(task=entry['task'], status='ERROR', error=str(exc))
            print(f"{entry['task']}: {exc}")
        results.append(result)
    if args.csv:
        fields = list(dict.fromkeys(key for result in results for key in result))
        with args.csv.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
    return int(any(row['status'] != 'PASS' for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
