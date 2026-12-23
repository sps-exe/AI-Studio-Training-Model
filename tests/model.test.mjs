import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { readModel, run, toShares } from '../site/model.js';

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
