// The same network as src/model.py, without PyTorch.
export const CLASSES = ['airplane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'];

/** Turns the one-byte weights in a .bin file back into numbers, layer by layer. */
export function readModel(layers, buffer) {
  let offset = 0;
  return layers.map(({ shape, scale, bias }) => {
    const size = shape.reduce((a, b) => a * b);
    const weights = Float32Array.from(new Int8Array(buffer, offset, size), value => value * scale);
    offset += size;
    return { shape, weights, bias };
  });
}

/** 3x3 convolution with a one pixel border of zeros, then ReLU. */
function convolve(input, size, { shape: [outputs, inputs], weights, bias }) {
  const area = size * size;
  const result = new Float32Array(outputs * area);
  for (let out = 0; out < outputs; out++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        let sum = bias[out];
        for (let channel = 0; channel < inputs; channel++) {
          const kernel = (out * inputs + channel) * 9;
          for (let ky = 0; ky < 3; ky++) {
            const row = y + ky - 1;
            if (row < 0 || row >= size) continue;
            for (let kx = 0; kx < 3; kx++) {
              const column = x + kx - 1;
              if (column < 0 || column >= size) continue;
              sum += weights[kernel + ky * 3 + kx] * input[channel * area + row * size + column];
            }
          }
        }
        result[out * area + y * size + x] = Math.max(0, sum);
      }
    }
  }
  return result;
}

/** Keeps the largest value of every 2x2 block. */
function pool(input, size) {
  const half = size / 2;
  const channels = input.length / (size * size);
  const result = new Float32Array(channels * half * half);
  let i = 0;
  for (let channel = 0; channel < channels; channel++) {
    for (let y = 0; y < size; y += 2) {
      for (let x = 0; x < size; x += 2) {
        const at = channel * size * size + y * size + x;
        result[i++] = Math.max(input[at], input[at + 1], input[at + size], input[at + size + 1]);
      }
    }
  }
  return result;
}

function connect(input, { shape: [outputs, inputs], weights, bias }) {
  return Float32Array.from({ length: outputs }, (_, out) => {
    let sum = bias[out];
    for (let i = 0; i < inputs; i++) sum += weights[out * inputs + i] * input[i];
    return sum;
  });
}

/** pixels: 32 x 32 x RGB, each 0 to 255. Returns ten raw scores. The maps after each convolution are added to `maps`. */
export function run(model, pixels, maps = []) {
  let values = new Float32Array(3 * 32 * 32);
  for (let i = 0; i < 1024; i++) {
    for (let c = 0; c < 3; c++) values[c * 1024 + i] = pixels[i * 3 + c] / 127.5 - 1;
  }
  let size = 32;
  for (const layer of model.slice(0, 3)) {
    values = pool(convolve(values, size, layer), size);
    size /= 2;
    maps.push({ size, values });
  }
  return connect(connect(values, model[3]).map(value => Math.max(0, value)), model[4]);
}

/** The same picture, changed a little. Moving repeats the squares at the edge. */
export const NUDGES = {
  Mirrored: { mirror: true },
  'Moved left': { right: -4 },
  'Moved right': { right: 4 },
  'Moved up': { down: -4 },
  'Moved down': { down: 4 },
};

export function nudge(pixels, { mirror = false, right = 0, down = 0 }) {
  const inside = value => Math.min(31, Math.max(0, value));
  return Uint8Array.from({ length: 3072 }, (_, i) => {
    const x = Math.floor(i / 3) % 32;
    const y = Math.floor(i / 96);
    const fromX = mirror ? 31 - x : inside(x - right);
    return pixels[(inside(y - down) * 32 + fromX) * 3 + i % 3];
  });
}

/** Softmax: turns raw scores into shares that add up to 1. */
export function toShares(scores) {
  const top = Math.max(...scores);
  const powers = Array.from(scores, score => Math.exp(score - top));
  const total = powers.reduce((a, b) => a + b);
  return powers.map(power => power / total);
}
