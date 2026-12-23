# Learning or memorising?

A small neural network can memorise the pictures it studies and still fail on new ones. This study trains the same network on 10,000 pictures in three ways and measures which way helps it with pictures it has never seen.

**Try it: https://sps-exe.github.io/AI-Studio-Training-Model/** (guess the picture, then see what two of the trained networks said)

![A 32 by 32 pixel picture filling the screen, with the visitor's guess and the guesses of two networks beside it](docs/page.webp)

## Result

| Way to study | Studied pictures right | New pictures right | Gap |
| --- | --- | --- | --- |
| Same pictures every time | 98.6% | 62.8% (62.4 to 63.1) | 35.9 points |
| Mirrored and shifted pictures (augmentation) | 84.9% | **71.2%** (70.3 to 72.0) | 13.7 points |
| Augmentation + dropout | 80.2% | **71.0%** (70.5 to 71.4) | 9.2 points |

Averages of two runs after 20 epochs, with the lowest and highest run in brackets. "New pictures" is the CIFAR-10 test set, which is used only after training.

**What it means**

- Augmentation did most of the work: about 8 points more on new pictures.
- Dropout made the gap smaller, but not by getting more new pictures right. It got fewer studied ones right.

**Why memorising fails**

Mirror a picture or move it by 4 pixels, and the network that always saw the same pictures often changes its answer: in 41 of 100 tries on the 20 pictures of the page, against 20 of 100 for the network with augmentation and dropout. The page runs this live, and shows what each layer reacts to.

![One picture of a deer, mirrored and moved. The first network changes its answer three times, the second one never](docs/nudge.webp)

**What it does not prove**

- Two runs cannot say whether dropout helps on top of augmentation. The two results overlap.
- It covers one small network, one set of 10,000 pictures and 20 epochs. Other sizes or longer training could change the answer.
- About 71% on tiny pictures is far from good enough for real use.

## Setup

- **Data:** CIFAR-10, colour pictures of 32 × 32 pixels in 10 classes. 1,000 per class for training and another 500 per class for validation, both from the official training file. The full 10,000 picture test set is for the final score.
- **Network:** three convolution layers and two fully connected layers, about 1.15 million weights.
- **Training:** Adam, learning rate 0.001, batches of 64, 20 epochs. With the same seed, all three setups start from the same weights and see the pictures in the same order. Only augmentation and dropout differ.
- **Measuring:** training accuracy is measured after each epoch on unchanged pictures with dropout off.
- **Hardware:** Intel Core i5-10300H, processor only, 4 threads. PyTorch 2.16.0. Seeds 0 and 1.

## What I corrected

My first version claimed that dropout left a "~0% gap". That was a measuring mistake: it scored the training pictures while dropout and augmentation were switched on, which makes them look harder. Measured that way, dropout's gap here would be 1.9 points. Measured properly it is 9.2. The first version also had one run without a fixed seed, and used the test set to follow progress.

## Run it

Needs Python 3.12. The first run downloads CIFAR-10 (170 MB).

```bash
git clone https://github.com/sps-exe/AI-Studio-Training-Model.git
cd AI-Studio-Training-Model
pip install -r requirements.txt
python experiment_runner.py
```

This trains all runs, saves every number in `experiments/` and rebuilds the data for the page. It took 5 to 7 minutes per run on the laptop above. If it is interrupted, `python experiment_runner.py --resume` carries on.

Tests need no download: `python -m pytest`, and `node --test` for the browser version of the network. To open the page, run `npx serve site`.

| File | Purpose |
| --- | --- |
| `experiment_runner.py` | The three setups, the seeds and the shared settings |
| `src/` | Data split, network, training and the export for the page |
| `experiments/` | Settings and results of every run |
| `site/` | The page. `model.js` runs the network in plain JavaScript |

## Limits of the page

- The page stores each weight in one byte to stay small. Accuracy on the test set moves by about 0.1 points.
- It shows the networks from seed 0, not the best ones.
- Your own photo is cut to a square and shrunk to 32 × 32 pixels on your device. It is never uploaded.

Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, 2009. The page includes 20 of its test pictures.
