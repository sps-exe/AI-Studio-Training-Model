import { CLASSES, readModel, run, toShares } from './model.js';

const NAMES = {
  baseline: 'Same pictures',
  augmentation: 'Changed pictures',
  augmentation_dropout: 'Changed + dropout',
};
const PLAYERS = {
  baseline: 'Network that saw the same pictures each time',
  augmentation_dropout: 'Network that saw changed pictures each time',
};
const $ = id => document.getElementById(id);
const percent = value => `${value.toFixed(1)}%`;
const article = word => `${word === 'airplane' ? 'an' : 'a'} ${word}`;

function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

/** Every failure says what went wrong and what to do. */
async function load(path, type = 'json') {
  let response;
  try {
    response = await fetch(path);
  } catch {
    throw new Error('The connection dropped while loading. Check your internet, then reload the page.');
  }
  if (response.status === 404) throw new Error('This page was updated while it was open. Reload it to get the new version.');
  if (!response.ok) throw new Error(`The server answered with error ${response.status}. Try again in a few minutes.`);
  try {
    return await response[type]();
  } catch {
    throw new Error('A file arrived incomplete. Reload the page to download it again.');
  }
}

async function loadModels() {
  const info = await load('models.json');
  const names = Object.keys(info);
  const files = await Promise.all(names.map(name => load(`${name}.bin`, 'arrayBuffer')));
  return names.map((name, i) => ({ name, layers: readModel(info[name].layers, files[i]) }));
}

/** The ten kinds with their shares, most likely first. */
function rank(layers, pixels) {
  return toShares(run(layers, pixels))
    .map((share, i) => ({ share, kind: CLASSES[i] }))
    .sort((a, b) => b.share - a.share);
}

/** Paints one column range of the picture, using only every step-th pixel. */
function paint(canvas, pixels, step = 1, column = 0) {
  const { width } = canvas;
  const image = new ImageData(width, 32);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < width; x++) {
      const from = (Math.floor(y / step) * 32 + Math.floor((x + column) / step)) * step * 3;
      image.data.set([...pixels.subarray(from, from + 3), 255], (y * width + x) * 4);
    }
  }
  canvas.getContext('2d').putImageData(image, 0, 0);
}

/* The game */

let sharpening;

/** Starts with a few huge blocks and sharpens to the full 32 x 32. */
function showPicture(pixels) {
  clearTimeout(sharpening);
  const draw = step => {
    paint($('picture'), pixels, step);
    paint($('smear-left'), pixels, step);
    paint($('smear-right'), pixels, step, 31);
    if (step > 1) sharpening = setTimeout(draw, 170, step / 2);
  };
  draw(matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 16);
}

async function startGame(modelsReady) {
  const buffer = await load('samples.bin', 'arrayBuffer');
  const count = buffer.byteLength / 3072;
  const right = { you: 0, baseline: 0, augmentation_dropout: 0 };
  let turn = 0;

  // The file holds two of each kind in a row; steps of 7 visit all 20 in mixed order
  const current = () => {
    const i = (turn * 7 + 3) % count;
    return { pixels: new Uint8Array(buffer, i * 3072, 3072), truth: CLASSES[Math.floor(i / 2)] };
  };

  function ask() {
    showPicture(current().pixels);
    $('question').textContent = 'What is this?';
    $('choices').hidden = false;
    $('reveal').hidden = true;
  }

  function addGuess(id, who, guess, truth) {
    const correct = guess === truth;
    if (correct) right[id]++;
    const item = element('li');
    const tally = element('span', '', 'tally');
    tally.append(element('b', correct ? '✓ Right' : '✗ Wrong'), `${right[id]} of ${turn + 1}`);
    item.append(element('span', who, 'who'), element('strong', guess), tally);
    $('guesses').append(item);
  }

  async function answer(guess) {
    $('choices').hidden = true;
    $('question').textContent = 'Asking the networks';
    $('question').focus();
    const models = await modelsReady;
    const { pixels, truth } = current();
    $('guesses').replaceChildren();
    addGuess('you', 'You', guess, truth);
    for (const { name, layers } of models) {
      const [{ kind }] = rank(layers, pixels);
      addGuess(name, PLAYERS[name], kind, truth);
    }
    const last = turn === count - 1;
    $('question').textContent = `It is ${article(truth)}.${last ? ' That was the last one.' : ''}`;
    $('next').textContent = last ? 'Play again' : 'Next picture';
    $('reveal').hidden = false;
    $('next').focus({ preventScroll: true });
  }

  for (const kind of CLASSES) {
    const button = element('button', kind);
    button.type = 'button';
    button.onclick = () => answer(kind).catch(error => { $('question').textContent = error.message; });
    $('choices').append(button);
  }
  $('next').onclick = () => {
    turn = (turn + 1) % count;
    if (turn === 0) for (const id in right) right[id] = 0;
    ask();
    $('question').focus({ preventScroll: true });
  };
  ask();
}

/* Results */

function showScores(results) {
  for (const [name, { train_acc: studied, test_acc: unseen, gap }] of Object.entries(results)) {
    const row = element('div', '', 'score');
    const track = element('div', '', 'track');
    track.setAttribute('role', 'img');
    track.setAttribute('aria-label', `${percent(studied.mean)} right on studied pictures, ${percent(unseen.mean)} on unseen pictures`);
    const bridge = element('i', '', 'bridge');
    bridge.style.left = `${unseen.mean}%`;
    bridge.style.width = `${studied.mean - unseen.mean}%`;
    track.append(bridge);
    for (const [kind, { mean }] of [['studied', studied], ['unseen', unseen]]) {
      const mark = element('i', '', `mark ${kind}`);
      const label = element('span', `${Math.round(mean)}%`, kind === 'studied' ? 'right' : 'left');
      mark.style.left = label.style.left = `${mean}%`;
      track.append(mark, label);
    }
    row.append(element('h3', NAMES[name]), track);
    $('scores').append(row);

    const line = element('tr');
    const heading = element('th', NAMES[name]);
    heading.scope = 'row';
    line.append(heading);
    for (const [value, unit] of [[studied, '%'], [unseen, '%'], [gap, ' points']]) {
      const cell = element('td', value.mean.toFixed(1) + unit);
      cell.append(element('small', `${value.min.toFixed(1)} to ${value.max.toFixed(1)}`));
      line.append(cell);
    }
    $('rows').append(line);
  }

  const { baseline, augmentation: changed, augmentation_dropout: dropout } = results;
  const whole = ({ mean }) => Math.round(mean);
  $('finding').append(
    element('p', `With the same pictures every time, the network got ${whole(baseline.train_acc)}% of its studied pictures right but only ${whole(baseline.test_acc)}% of new ones. A gap that wide is the sign of memorising.`),
    element('p', `Changing the pictures lifted the score on new ones to ${whole(changed.test_acc)}%. That was the big win.`),
    element('p', `Dropout made the gap smaller, from ${whole(changed.gap)} to ${whole(dropout.gap)} points, but not by getting more new pictures right. It got fewer studied ones right.`),
  );
  $('runs').textContent = `Averages of ${baseline.runs} runs, with the lowest and highest run below each.`;
  $('runs-limit').textContent = `Each way was run only ${baseline.runs} times.`;
}

function showCurves(results) {
  const height = 260;
  const base = height - 44;
  $('curves').replaceChildren(...Object.entries(results).map(([name, { epochs, curves }]) => {
    const box = element('div');
    box.append(element('h3', NAMES[name]));
    $('curves').append(box);
    const width = box.clientWidth;
    const [left, right] = [48, width - 4];
    const x = i => left + (right - left) * i / (epochs - 1);
    const y = value => base - (base - 12) * value / 100;
    const path = values => values.map((value, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('');
    const { train_acc: studied, val_acc: unseen } = curves;
    const labels = [['Studied', 'studied', y(studied.at(-1)) + (studied.at(-1) > 90 ? 26 : -12)], ['Unseen', 'unseen', y(unseen.at(-1)) + 34]];
    box.insertAdjacentHTML('beforeend', `
      <svg viewBox="0 0 ${width} ${height}" height="${height}" role="img" aria-label="From round 1 to round ${epochs}, studied pictures go from ${percent(studied[0])} to ${percent(studied.at(-1))} and unseen pictures from ${percent(unseen[0])} to ${percent(unseen.at(-1))}.">
        ${[0, 50, 100].map(value => `<line class="grid" x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}"/>
        <text x="${left - 8}" y="${y(value) + 5}" text-anchor="end">${value}%</text>`).join('')}
        <text x="${left}" y="${base + 24}">round 1</text>
        <text x="${right}" y="${base + 24}" text-anchor="end">${epochs}</text>
        <path d="${path(studied)}" stroke="var(--studied)" stroke-dasharray="8 4"/>
        <path d="${path(unseen)}" stroke="var(--unseen)"/>
        ${labels.map(([text, colour, level]) => `<text class="label" x="${right}" y="${level}" text-anchor="end" style="fill:var(--${colour})">${text}</text>`).join('')}
      </svg>`);
    return box;
  }));
}

/* Your own picture */

/** Cuts the middle square out of a photo and shrinks it to 32 x 32. */
async function readPhoto(file) {
  const photo = await createImageBitmap(file);
  const side = Math.min(photo.width, photo.height);
  // Halving step by step averages every pixel, one big jump would skip most of them
  let size = 32;
  while (size * 2 <= Math.min(side, 1024)) size *= 2;
  const canvas = element('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.fillStyle = '#fff';
  context.fillRect(0, 0, size, size);
  context.drawImage(photo, (photo.width - side) / 2, (photo.height - side) / 2, side, side, 0, 0, size, size);
  for (; size > 32; size /= 2) context.drawImage(canvas, 0, 0, size, size, 0, 0, size / 2, size / 2);
  return context.getImageData(0, 0, 32, 32).data.filter((_, i) => i % 4 !== 3);
}

async function showOwn(file, modelsReady) {
  $('own-status').textContent = 'Looking at your picture';
  let pixels;
  try {
    pixels = await readPhoto(file);
  } catch {
    throw new Error('Your browser cannot open that file as a picture. Try a JPG or PNG.');
  }
  const models = await modelsReady;
  $('own').hidden = false;
  paint($('own-picture'), pixels);
  $('own-answers').replaceChildren(...models.map(({ name, layers }) => {
    const best = rank(layers, pixels).slice(0, 3);
    const box = element('div');
    box.append(element('h3', NAMES[name]), element('p', best[0].kind, 'verdict'));
    for (const { share, kind } of best) {
      const line = element('div', '', 'share');
      const space = element('div');
      const bar = element('b');
      bar.style.width = `${share * 100}%`;
      space.append(bar);
      line.append(element('span', kind), space, element('span', `${Math.round(share * 100)}%`));
      box.append(line);
    }
    return box;
  }));
  $('own-status').textContent = 'This is all they see. The percentages show how strongly each one leans, not how often it is right.';
}

const modelsReady = loadModels();
modelsReady.catch(() => {}); // shown where the networks are needed

startGame(modelsReady).catch(error => { $('question').textContent = error.message; });

$('file').onchange = ({ target }) => {
  const [file] = target.files;
  if (file) showOwn(file, modelsReady).catch(error => { $('own-status').textContent = error.message; });
  target.value = '';
};

load('results.json').then(results => {
  showScores(results);
  showCurves(results);
  let width = innerWidth;
  addEventListener('resize', () => {
    if (width !== innerWidth) showCurves(results);
    width = innerWidth;
  });
}).catch(error => { $('finding').textContent = error.message; });
