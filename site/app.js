import { CLASSES, readModel, run, toShares } from './model.js';

const NAMES = {
  baseline: 'No changes',
  augmentation: 'Shifted and flipped pictures',
  augmentation_dropout: 'Shifted, flipped, plus dropout',
};
const $ = id => document.getElementById(id);
const percent = value => `${value.toFixed(1)}%`;

async function load(path, type = 'json') {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response[type]();
}

function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

/* Results */

function showScores(results) {
  for (const [name, { train_acc: practice, test_acc: fresh, gap }] of Object.entries(results)) {
    const row = element('div', '', 'score');
    const track = element('div', '', 'track');
    track.setAttribute('role', 'img');
    track.setAttribute('aria-label', `${percent(practice.mean)} on practice pictures, ${percent(fresh.mean)} on new pictures`);
    const bridge = element('i', '', 'bridge');
    bridge.style.left = `${fresh.mean}%`;
    bridge.style.width = `${practice.mean - fresh.mean}%`;
    track.append(bridge);
    for (const [kind, value] of [['practice', practice.mean], ['new', fresh.mean]]) {
      const mark = element('i', '', `mark ${kind}`);
      const label = element('span', percent(value));
      mark.style.left = label.style.left = `${value}%`;
      track.append(mark, label);
    }
    row.append(element('h3', NAMES[name]), track);
    $('scores').append(row);

    const line = element('tr');
    const heading = element('th', NAMES[name]);
    heading.scope = 'row';
    line.append(heading);
    for (const [value, unit] of [[practice, '%'], [fresh, '%'], [gap, ' points']]) {
      const cell = element('td', value.mean.toFixed(1) + unit);
      cell.append(element('small', `(${value.min.toFixed(1)} to ${value.max.toFixed(1)})`));
      line.append(cell);
    }
    $('rows').append(line);
  }
  const scale = element('div', '', 'scale');
  scale.setAttribute('aria-hidden', 'true');
  scale.append(element('span', '0%'), element('span', '50%'), element('span', '100%'));
  $('scores').append(scale);
}

function showCurves(results) {
  const measure = document.querySelector('[name=measure]:checked').value;
  const isLoss = measure === 'loss';
  const all = Object.values(results).flatMap(({ curves }) => [...curves[`train_${measure}`], ...curves[`val_${measure}`]]);
  const top = isLoss ? Math.ceil(Math.max(...all)) : 100;
  const height = 240;
  $('curves').replaceChildren(...Object.entries(results).map(([name, { curves }]) => {
    const box = element('div');
    box.append(element('h3', NAMES[name]));
    $('curves').append(box);
    const width = box.clientWidth;
    const [left, right, base] = [isLoss ? 20 : 46, width - 8, height - 44];
    const count = curves.val_acc.length;
    const x = i => left + (right - left) * i / (count - 1);
    const y = value => base - (base - 12) * value / top;
    const path = values => values.map((value, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('');
    const practice = curves[`train_${measure}`];
    const fresh = curves[`val_${measure}`];
    const show = value => isLoss ? value.toFixed(2) : percent(value);
    // Labels sit outside the pair of lines, near the right end
    const at = Math.round(count * 0.8);
    const above = (practice[at] > fresh[at]) ? practice : fresh;
    const peak = Math.max(...above.slice(Math.round(count * 0.5)));
    const floor = Math.min(...(above === practice ? fresh : practice).slice(Math.round(count * 0.5)));
    const label = (values, text, kind) => {
      const level = values === above ? Math.max(12, y(peak) - 10) : Math.min(base - 8, y(floor) + 24);
      return `<text class="label" x="${right}" y="${level}" text-anchor="end" style="fill:var(--${kind})">${text}</text>`;
    };
    box.insertAdjacentHTML('beforeend', `
      <svg viewBox="0 0 ${width} ${height}" height="${height}" role="img" aria-label="${isLoss ? 'Loss' : 'Correct answers'}, first to last round. Practice pictures: ${show(practice[0])} to ${show(practice.at(-1))}. Checking pictures: ${show(fresh[0])} to ${show(fresh.at(-1))}.">
        ${[0, top / 2, top].map(value => `<line class="grid" x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}"/>
        <text x="${left - 6}" y="${y(value) + 5}" text-anchor="end">${value}${isLoss ? '' : '%'}</text>`).join('')}
        <text x="${left}" y="${base + 20}">1</text>
        <text x="${(left + right) / 2}" y="${base + 20}" text-anchor="middle">round</text>
        <text x="${right}" y="${base + 20}" text-anchor="end">${count}</text>
        <path d="${path(practice)}" stroke="var(--practice)" stroke-dasharray="7 4"/>
        <path d="${path(fresh)}" stroke="var(--new)"/>
        ${label(practice, 'Practice', 'practice')}${label(fresh, 'Checking', 'new')}
      </svg>`);
    return box;
  }));
}

/* Try it */

function draw(canvas, pixels) {
  const image = new ImageData(32, 32);
  for (let i = 0; i < 1024; i++) {
    image.data.set([pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2], 255], i * 4);
  }
  canvas.getContext('2d').putImageData(image, 0, 0);
}

/** Cuts the middle square out of a photo and shrinks it to 32 x 32. */
async function readPhoto(file) {
  const photo = await createImageBitmap(file);
  const side = Math.min(photo.width, photo.height);
  const canvas = element('canvas');
  // Halving step by step averages every pixel, one big jump would skip most of them
  let size = 32;
  while (size * 2 <= Math.min(side, 1024)) size *= 2;
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.fillStyle = '#fff';
  context.fillRect(0, 0, size, size);
  context.drawImage(photo, (photo.width - side) / 2, (photo.height - side) / 2, side, side, 0, 0, size, size);
  for (; size > 32; size /= 2) context.drawImage(canvas, 0, 0, size, size, 0, 0, size / 2, size / 2);
  return context.getImageData(0, 0, 32, 32).data.filter((_, i) => i % 4 !== 3);
}

function showAnswers(models, pixels, truth) {
  draw($('picture'), pixels);
  $('caption').textContent = truth === undefined ? 'Your picture, as the networks see it' : `This is: ${CLASSES[truth]}`;
  $('answers').replaceChildren(...Object.entries(models).map(([name, model]) => {
    const shares = toShares(run(model, pixels));
    const best = shares.map((share, c) => [share, c]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    const box = element('div');
    const verdict = element('p', `“${CLASSES[best[0][1]]}”`, 'verdict');
    if (truth !== undefined) verdict.append(element('small', best[0][1] === truth ? '✓ Right' : '✗ Wrong'));
    box.append(element('h3', NAMES[name]), verdict);
    for (const [share, c] of best) {
      const guess = element('div', '', 'guess');
      const track = element('div');
      const bar = element('b');
      bar.style.cssText = `display:block;width:${share * 100}%`;
      track.append(bar);
      guess.append(element('span', CLASSES[c]), track, element('span', `${Math.round(share * 100)}%`));
      box.append(guess);
    }
    return box;
  }));
}

async function startDemo() {
  const [info, buffer] = await Promise.all([load('models.json'), load('samples.bin', 'arrayBuffer')]);
  const names = Object.keys(info);
  const files = await Promise.all(names.map(name => load(`${name}.bin`, 'arrayBuffer')));
  const models = Object.fromEntries(names.map((name, i) => [name, readModel(info[name].layers, files[i])]));
  const samples = Array.from({ length: buffer.byteLength / 3072 }, (_, i) => new Uint8Array(buffer, i * 3072, 3072));
  const press = chosen => {
    for (const button of $('samples').children) button.setAttribute('aria-pressed', button === chosen);
  };

  samples.forEach((pixels, i) => {
    const truth = Math.floor(i / 2);
    const button = element('button');
    button.type = 'button';
    button.setAttribute('aria-label', `${CLASSES[truth]}, picture ${i % 2 + 1}`);
    const canvas = element('canvas');
    canvas.width = canvas.height = 32;
    draw(canvas, pixels);
    button.append(canvas);
    button.onclick = () => {
      press(button);
      showAnswers(models, pixels, truth);
    };
    $('samples').append(button);
  });
  $('samples').firstChild.click();

  $('file').onchange = async ({ target }) => {
    const [file] = target.files;
    if (!file) return;
    try {
      const pixels = await readPhoto(file);
      press(null);
      showAnswers(models, pixels);
    } catch {
      $('caption').textContent = 'That file could not be opened as a picture. Try a JPG or PNG.';
    }
    target.value = '';
  };
}

load('results.json').then(results => {
  showScores(results);
  showCurves(results);
  $('measure').onchange = () => showCurves(results);
  let width = innerWidth;
  addEventListener('resize', () => {
    if (width !== innerWidth) showCurves(results);
    width = innerWidth;
  });
}).catch(() => {
  $('finding').textContent = 'The results could not be loaded. Please reload the page.';
});

startDemo().catch(() => {
  $('caption').textContent = 'The networks could not be loaded. Please reload the page.';
});
