"""Trains every setup with every seed, saves the metrics, then rebuilds the web page's data."""
import argparse
import json
from pathlib import Path

import torch

from src.dataset import load_data
from src.export import export_site
from src.train import train_model

SETUPS = {
    'baseline': {'use_augmentation': False, 'dropout_rate': 0.0},
    'augmentation': {'use_augmentation': True, 'dropout_rate': 0.0},
    'augmentation_dropout': {'use_augmentation': True, 'dropout_rate': 0.5},
}
SEEDS = (0, 1)
SHARED = {'epochs': 20, 'batch_size': 64, 'learning_rate': 0.001}
THREADS = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data', help='folder for CIFAR-10 (170 MB) and the trained weights')
    parser.add_argument('--resume', action='store_true', help='carry on after an interruption')
    args = parser.parse_args()
    root = Path(args.data)
    torch.set_num_threads(THREADS)

    data = load_data(root)
    for seed in SEEDS:
        for name, setup in SETUPS.items():
            path = Path('experiments', name, f'seed-{seed}.json')
            weights = root / f'{name}-seed-{seed}.pt'
            if args.resume and path.exists() and weights.exists():
                continue
            checkpoint = root / f'{name}-seed-{seed}.checkpoint'
            if not args.resume:
                checkpoint.unlink(missing_ok=True)
            print(f"{name}, seed {seed}", flush=True)
            config = {'seed': seed, **SHARED, **setup}
            model, result = train_model(data, **config, checkpoint=checkpoint)
            config |= {'torch': torch.__version__, 'device': 'cpu', 'threads': THREADS}
            result = {'config': config, **result}

            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights)
            path.write_text(json.dumps(result, indent=1) + '\n')
            checkpoint.unlink()
            print(f"  test {result['test_acc']:.1f}%", flush=True)

    export_site(root, data['test'])


if __name__ == '__main__':
    main()
