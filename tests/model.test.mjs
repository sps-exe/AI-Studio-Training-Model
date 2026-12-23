import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { NUDGES, nudge, readModel, run, toShares } from '../site/model.js';

const read = path => readFileSync(new URL(`../${path}`, import.meta.url));
const models = JSON.parse(read('site/models.json'));
const expected = JSON.parse(read('tests/expected_outputs.json'));
const samples = new Uint8Array(read('site/samples.bin'));

for (const name of Object.keys(models)) {
  test(`${name}: the browser model gives the same scores as PyTorch`, () => {
    const file = new Uint8Array(read(`site/${name}.bin`));
    const model = readModel(models[name].layers, file.buffer);
    assert.equal(expected[name].length, 20);
    expected[name].forEach((scores, i) => {
      run(model, samples.subarray(i * 3072, (i + 1) * 3072)).forEach((score, c) => {
        assert.ok(Math.abs(score - scores[c]) < 0.001, `picture ${i}, class ${c}: ${score} and ${scores[c]}`);
      });
    });
  });
}

test('shares add up to one and keep the order', () => {
  const shares = toShares([1000, 999, 0]);
  assert.ok(Math.abs(shares.reduce((a, b) => a + b) - 1) < 1e-9);
  assert.ok(shares[0] > shares[1] && shares[1] > shares[2]);
});

test('a nudge moves the picture and repeats its edge', () => {
  const picture = samples.subarray(0, 3072);
  const at = (pixels, x, y) => [...pixels.subarray((y * 32 + x) * 3, (y * 32 + x) * 3 + 3)];
  assert.deepEqual(nudge(picture, {}), picture);
  assert.deepEqual(at(nudge(picture, { mirror: true }), 0, 5), at(picture, 31, 5));
  assert.deepEqual(at(nudge(picture, { right: 4 }), 10, 5), at(picture, 6, 5));
  assert.deepEqual(at(nudge(picture, { down: 4 }), 10, 1), at(picture, 10, 0));
});

test('the page states how often each network really changes its answer', () => {
  const page = String(read('site/index.html'));
  for (const name of Object.keys(models)) {
    const model = readModel(models[name].layers, new Uint8Array(read(`site/${name}.bin`)).buffer);
    const answer = pixels => { const scores = run(model, pixels); return scores.indexOf(Math.max(...scores)); };
    let changed = 0;
    for (let i = 0; i < 20; i++) {
      const picture = samples.subarray(i * 3072, (i + 1) * 3072);
      const before = answer(picture);
      for (const change of Object.values(NUDGES)) changed += answer(nudge(picture, change)) !== before;
    }
    assert.ok(page.includes(`${changed} of 100`), `${name} changed ${changed} times`);
  }
});
