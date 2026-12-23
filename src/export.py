"""Turns the saved metrics and weights into the small files the web page reads."""
import json
from pathlib import Path

import torch

from src.dataset import to_input
from src.model import SimpleCNN
from src.train import evaluate

SITE = Path('site')
SETUPS = ('baseline', 'augmentation', 'augmentation_dropout')
DEMO_SETUPS = ('baseline', 'augmentation_dropout')
LAYERS = ('conv1', 'conv2', 'conv3', 'fc1', 'fc2')
SAMPLES_PER_CLASS = 2


def spread(values):
    return {'mean': round(sum(values) / len(values), 2), 'min': min(values), 'max': max(values)}


def summarise(runs):
    """One setup's runs, one per seed, as averages with the lowest and highest seed."""
    final = [{key: values[-1] for key, values in run['history'].items()} for run in runs]
    return {
        'runs': len(runs),
        'epochs': runs[0]['config']['epochs'],
        'train_acc': spread([f['train_acc'] for f in final]),
        'train_acc_while_learning': spread([f['train_acc_while_learning'] for f in final]),
        'test_acc': spread([run['test_acc'] for run in runs]),
        'gap': spread([round(f['train_acc'] - run['test_acc'], 2) for f, run in zip(final, runs)]),
        'best_epochs': [run['best_epoch'] for run in runs],
        'best_epoch_test_acc': spread([run['best_epoch_test_acc'] for run in runs]),
        'curves': {
            key: [round(sum(epoch) / len(epoch), 4) for epoch in zip(*(run['history'][key] for run in runs))]
            for key in runs[0]['history']
        },
    }


def build_results(folder='experiments'):
    return {name: summarise([json.loads(path.read_text()) for path in sorted(Path(folder, name).glob('*.json'))])
            for name in SETUPS}


def shrink(weights):
    """Store each weight in one byte, so the page downloads about 1 MB per model, not 4.6 MB."""
    scale = (weights.abs().max() / 127).item()
    return (weights / scale).round().to(torch.int8), scale


def export_site(root, test):
    images, labels = test
    (SITE / 'results.json').write_text(json.dumps(build_results()) + '\n')

    # The first pictures of each class in file order, so none are picked for looking good
    chosen = torch.cat([(labels == c).nonzero().flatten()[:SAMPLES_PER_CLASS] for c in range(10)])
    (SITE / 'samples.bin').write_bytes(images[chosen].permute(0, 2, 3, 1).numpy().tobytes())

    models, expected = {}, {}
    for name in DEMO_SETUPS:
        state = torch.load(Path(root) / f'{name}-seed-0.pt')
        model = SimpleCNN()
        model.load_state_dict(state)
        full_acc = evaluate(model, images, labels)[1]

        layers, packed = [], []
        for layer in LAYERS:
            small, scale = shrink(state[f'{layer}.weight'])
            packed.append(small.numpy().tobytes())
            layers.append({'shape': list(small.shape), 'scale': scale, 'bias': state[f'{layer}.bias'].tolist()})
            state[f'{layer}.weight'] = small * scale
        (SITE / f'{name}.bin').write_bytes(b''.join(packed))

        model.load_state_dict(state)
        small_acc = evaluate(model, images, labels)[1]
        print(f'{name}: test {full_acc:.2f}% with full weights, {small_acc:.2f}% with the page weights')
        models[name] = {'layers': layers, 'test_acc': small_acc}
        with torch.no_grad():
            expected[name] = model(to_input(images[chosen])).tolist()

    (SITE / 'models.json').write_text(json.dumps(models) + '\n')
    Path('tests/expected_outputs.json').write_text(json.dumps(expected) + '\n')
