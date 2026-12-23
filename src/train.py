import copy

import torch
import torch.nn.functional as F

from src.dataset import augment, to_input
from src.model import SimpleCNN


@torch.no_grad()
def evaluate(model, images, labels, batch_size=500):
    """Mean loss and accuracy (%) on unchanged pictures, with dropout switched off."""
    model.eval()
    loss = correct = 0
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        outputs = model(to_input(x))
        loss += F.cross_entropy(outputs, y, reduction='sum').item()
        correct += (outputs.argmax(1) == y).sum().item()
    return loss / len(labels), 100 * correct / len(labels)


def train_one_epoch(model, images, labels, optimizer, order, batch_size, use_augmentation):
    """Returns the accuracy seen while learning, which augmentation and dropout make look lower."""
    model.train()
    correct = 0
    for batch in order.split(batch_size):
        x, y = images[batch], labels[batch]
        if use_augmentation:
            x = augment(x)
        outputs = model(to_input(x))
        optimizer.zero_grad()
        F.cross_entropy(outputs, y).backward()
        optimizer.step()
        correct += (outputs.argmax(1) == y).sum().item()
    return 100 * correct / len(labels)


def train_model(data, seed, epochs, batch_size, learning_rate, use_augmentation, dropout_rate,
                checkpoint=None):
    """Give a checkpoint file to save after every epoch and to carry on from it if it exists."""
    torch.manual_seed(seed)
    # Its own generator, so every setup sees the pictures in the same order
    order_rng = torch.Generator().manual_seed(seed)
    model = SimpleCNN(dropout_rate=dropout_rate)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    images, labels = data['train']

    names = ('train_loss', 'train_acc', 'val_loss', 'val_acc', 'train_acc_while_learning')
    history = {name: [] for name in names}
    best_state = None
    if checkpoint and checkpoint.exists():
        saved = torch.load(checkpoint)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        order_rng.set_state(saved['order_rng'])
        history, best_state = saved['history'], saved['best_state']

    for epoch in range(len(history['val_acc']), epochs):
        order = torch.randperm(len(labels), generator=order_rng)
        learning_acc = train_one_epoch(model, images, labels, optimizer, order, batch_size, use_augmentation)
        row = (*evaluate(model, images, labels), *evaluate(model, *data['val']), learning_acc)
        for name, value in zip(names, row):
            history[name].append(round(value, 4))
        if best_state is None or history['val_acc'][-1] > max(history['val_acc'][:-1]):
            best_state = copy.deepcopy(model.state_dict())
        print(f"  epoch {epoch + 1}/{epochs}  train {row[1]:.1f}%  validation {row[3]:.1f}%", flush=True)
        if checkpoint:
            partial = checkpoint.with_suffix('.tmp')
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'rng': torch.get_rng_state(), 'order_rng': order_rng.get_state(),
                        'history': history, 'best_state': best_state}, partial)
            partial.replace(checkpoint)

    # The test pictures are used only here, after all training choices are made
    test_loss, test_acc = evaluate(model, *data['test'])
    best_model = SimpleCNN()
    best_model.load_state_dict(best_state)
    result = {
        'history': history,
        'test_loss': round(test_loss, 4),
        'test_acc': test_acc,
        'best_epoch': history['val_acc'].index(max(history['val_acc'])) + 1,
        'best_epoch_test_acc': evaluate(best_model, *data['test'])[1],
    }
    return model, result
