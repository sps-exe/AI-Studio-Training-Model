import json
import math

import pytest
import torch

from src import train
from src.dataset import augment, split_indices, to_input
from src.export import build_results, shrink, summarise
from src.model import SimpleCNN


def fake_pictures(count, seed=0):
    rng = torch.Generator().manual_seed(seed)
    images = torch.randint(0, 256, (count, 3, 32, 32), dtype=torch.uint8, generator=rng)
    return images, torch.arange(count) % 10


def test_model_gives_ten_scores_per_picture():
    assert SimpleCNN()(torch.zeros(4, 3, 32, 32)).shape == (4, 10)


def test_split_is_balanced_repeatable_and_has_no_overlap():
    labels = torch.arange(50_000) % 10
    training, validation = split_indices(labels)
    assert len(training) == 10_000 and len(validation) == 5_000
    assert labels[training].bincount().tolist() == [1000] * 10
    assert labels[validation].bincount().tolist() == [500] * 10
    assert len(set(training.tolist()) | set(validation.tolist())) == 15_000
    assert torch.equal(training, split_indices(labels)[0])


def test_pixels_are_scaled_to_minus_one_and_one():
    assert to_input(torch.tensor([0, 255], dtype=torch.uint8)).tolist() == [-1, 1]


def test_augmentation_keeps_shape_and_changes_each_picture_differently():
    torch.manual_seed(0)
    image = fake_pictures(1)[0]
    changed = augment(image.repeat(20, 1, 1, 1))
    assert changed.shape == (20, 3, 32, 32) and changed.dtype == torch.uint8
    assert len({picture.numpy().tobytes() for picture in changed}) > 10


@pytest.mark.parametrize('use_augmentation', [False, True])
def test_only_training_batches_are_augmented(monkeypatch, use_augmentation):
    seen = []
    monkeypatch.setattr(train, 'augment', lambda x: seen.append(len(x)) or x)
    data = {'train': fake_pictures(40), 'val': fake_pictures(20, 1), 'test': fake_pictures(30, 2)}
    train.train_model(data, seed=0, epochs=2, batch_size=20, learning_rate=0.001,
                      use_augmentation=use_augmentation, dropout_rate=0.5)
    assert seen == ([20] * 4 if use_augmentation else [])


def test_same_seed_gives_same_result():
    data = {'train': fake_pictures(40), 'val': fake_pictures(20, 1), 'test': fake_pictures(30, 2)}
    settings = dict(seed=3, epochs=2, batch_size=20, learning_rate=0.001, use_augmentation=True, dropout_rate=0.5)
    assert train.train_model(data, **settings)[1] == train.train_model(data, **settings)[1]


def test_interrupted_run_ends_the_same_as_an_unbroken_one(tmp_path, monkeypatch):
    data = {'train': fake_pictures(40), 'val': fake_pictures(20, 1), 'test': fake_pictures(30, 2)}
    settings = dict(seed=3, epochs=3, batch_size=20, learning_rate=0.001, use_augmentation=True, dropout_rate=0.5)
    unbroken = train.train_model(data, **settings)[1]

    calls, one_epoch = [], train.train_one_epoch
    def stop_in_third_epoch(*args):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return one_epoch(*args)
    monkeypatch.setattr(train, 'train_one_epoch', stop_in_third_epoch)
    checkpoint = tmp_path / 'run.checkpoint'
    with pytest.raises(KeyboardInterrupt):
        train.train_model(data, **settings, checkpoint=checkpoint)
    assert train.train_model(data, **settings, checkpoint=checkpoint)[1] == unbroken
    assert len(calls) == 4


def test_evaluate_turns_dropout_off_and_averages_uneven_batches():
    class AlwaysZero(torch.nn.Module):
        def forward(self, x):
            assert not self.training
            return torch.tensor([[1.0] + [0.0] * 9]).repeat(len(x), 1)

    images = fake_pictures(5)[0]
    loss, accuracy = train.evaluate(AlwaysZero(), images, torch.tensor([0, 0, 0, 1, 2]), batch_size=3)
    total = math.log(math.e + 9)
    assert accuracy == 60
    assert loss == pytest.approx(total - 3 / 5)


def test_summary_averages_seeds_and_measures_the_gap_on_test_pictures():
    def run(train_acc, test_acc):
        history = {'train_acc': [10, train_acc], 'train_acc_while_learning': [5, 50]}
        return {'config': {'epochs': 2}, 'history': history, 'test_acc': test_acc,
                'best_epoch': 1, 'best_epoch_test_acc': test_acc}

    summary = summarise([run(90, 60), run(80, 70)])
    assert summary['train_acc'] == {'mean': 85, 'min': 80, 'max': 90}
    assert summary['gap'] == {'mean': 20, 'min': 10, 'max': 30}
    assert summary['curves']['train_acc'] == [10, 85]


def test_shrunk_weights_stay_close():
    weights = torch.randn(100)
    small, scale = shrink(weights)
    assert (small * scale - weights).abs().max() <= scale / 2 + 1e-6


def test_page_results_match_the_saved_metrics():
    with open('site/results.json') as file:
        assert json.load(file) == build_results()
