import { CLASSES, NUDGES, nudge, readModel, run, toShares } from './model.js';

const NAMES = {
  baseline: 'Same pictures',
  augmentation: 'Changed pictures',
  augmentation_dropout: 'Changed + dropout',
};
const PLAYERS = {
  baseline: 'Network that saw the same pictures each time',
  augmentation_dropout: 'Network that saw changed pictures each time',
};
const FIRST_SHOWN = 9;
const $ = id => document.getElementById(id);
const percent = value => `${value.toFixed(1)}%`;
const article = word => `${word === 'airplane' ? 'an' : 'a'} ${word}`;

function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

const SLOW = 'Loading took longer than a minute, so it was stopped. Your connection may be slow. Reload the page to try again.';

/** Every failure says what went wrong and what to do. */
async function load(path, type = 'json') {
  let response;
  try {
    response = await fetch(path, { signal: AbortSignal.timeout(60_000) });
  } catch (error) {
    throw new Error(error.name === 'TimeoutError' ? SLOW : 'The connection dropped while loading. Check your internet, then reload the page.');
  }
  if (response.status === 404) throw new Error('This page was updated while it was open. Reload it to get the new version.');
  if (!response.ok) throw new Error(`The server answered with error ${response.status}. Try again in a few minutes.`);
  try {
    return await response[type]();
  } catch (error) {
    throw new Error(error.name === 'TimeoutError' ? SLOW : 'A file arrived incomplete. Reload the page to download it again.');
  }
}

async function loadModels() {
  const info = await load('models.json');
  const names = Object.keys(info);
  const files = await Promise.all(names.map(name => load(`${name}.bin`, 'arrayBuffer')));
  try {
    return names.map((name, i) => ({ name, layers: readModel(info[name].layers, files[i]) }));
  } catch {
    throw new Error('A file arrived incomplete. Reload the page to try again.');
  }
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

/** The second half of a double-click would press whatever button appeared under the mouse. */
const isSecondClick = event => event.detail > 1;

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

/* Inside the networks */

const pause = () => new Promise(resolve => setTimeout(resolve));

function square(size, colour) {
  const canvas = element('canvas');
  canvas.width = canvas.height = size;
  const image = new ImageData(size, size);
  for (let i = 0; i < size * size; i++) image.data.set([...colour(i), 255], i * 4);
  canvas.getContext('2d').putImageData(image, 0, 0);
  return canvas;
}

/** The four maps with the strongest reaction. White is strong, black is none. */
function strongestMaps({ size, values }) {
  const area = size * size;
  const maps = Array.from({ length: values.length / area }, (_, i) => values.subarray(i * area, (i + 1) * area));
  const total = map => map.reduce((a, b) => a + b);
  const box = element('div', '', 'maps');
  box.append(...maps.sort((a, b) => total(b) - total(a)).slice(0, 4).map(map => {
    const top = Math.max(...map) || 1;
    return square(size, i => Array(3).fill(map[i] / top * 255));
  }));
  return box;
}

/** Nine squares from the middle, with the red, green and blue numbers the network gets. */
function numbers(pixels) {
  const box = element('div', '', 'numbers');
  for (let y = 15; y < 18; y++) {
    for (let x = 15; x < 18; x++) {
      const colour = pixels.subarray((y * 32 + x) * 3, (y * 32 + x) * 3 + 3);
      const cell = element('span', colour.join('\n'));
      const light = colour[0] * 0.3 + colour[1] * 0.59 + colour[2] * 0.11 > 128;
      cell.style.cssText = `background:rgb(${colour});color:${light ? '#000' : '#fff'}`;
      box.append(cell);
    }
  }
  return box;
}

function shareBars(best) {
  return best.slice(0, 3).map(({ share, kind }) => {
    const line = element('div', '', 'share');
    const space = element('div');
    const bar = element('b');
    bar.style.width = `${share * 100}%`;
    space.append(bar);
    line.append(element('span', kind), space, element('span', `${Math.round(share * 100)}%`));
    return line;
  });
}

function step(title, text, ...content) {
  const item = element('li');
  const show = element('div', '', 'show');
  show.append(...content);
  item.append(show, element('h3', title), element('p', text));
  return item;
}

let insideRun = 0;

/** Explains one picture whose answer is already known. */
async function lookInside(pixels, truth, models) {
  const mine = ++insideRun;
  const { layers } = models.find(({ name }) => name === 'augmentation_dropout');
  const maps = [];
  run(layers, pixels, maps);
  const best = rank(layers, pixels);
  $('inside-text').textContent = `Not ${article(truth)}, but 3,072 numbers. This is what happens to them in the network that saw changed pictures, worked out just now in your browser.`;
  const whole = square(32, i => pixels.subarray(i * 3, i * 3 + 3));
  whole.setAttribute('role', 'img');
  whole.setAttribute('aria-label', `The picture: ${article(truth)}`);
  $('inside').replaceChildren(
    step('The picture', '32 × 32 coloured squares.', whole),
    step('Only numbers', 'Nine squares from the middle: how much red, green and blue.', numbers(pixels)),
    step('First look', '32 small filters slide over the numbers. White is where one reacts. These 4 reacted most.', strongestMaps(maps[0])),
    step('Second look', '64 filters read the maps before, which are now smaller and coarser.', strongestMaps(maps[1])),
    step('Third look', '128 filters. Only 4 × 4 squares are left, so what counts is what was there, not every detail.', strongestMaps(maps[2])),
    step('The answer', `Everything is added up into one share for each kind. The highest wins: ${best[0].kind}.${best[0].kind === truth ? '' : ' That is wrong.'}`, ...shareBars(best)),
  );

  const cards = Object.entries({ 'As it was': {}, ...NUDGES }).map(([label, change]) => {
    const changed = nudge(pixels, change);
    const item = element('li');
    const canvas = square(32, i => changed.subarray(i * 3, i * 3 + 3));
    canvas.setAttribute('aria-hidden', 'true');
    item.append(canvas, element('h3', label));
    return { item, changed };
  });
  $('nudges').replaceChildren(...cards.map(({ item }) => item));
  const before = {};
  for (const { item, changed } of cards) {
    for (const { name, layers: weights } of models) {
      await pause(); // each answer takes about 50 ms, so the page can react in between
      if (mine !== insideRun) return;
      const [{ kind }] = rank(weights, changed);
      before[name] ??= kind;
      const line = element('p', `${NAMES[name]}: `);
      line.append(element('b', kind));
      if (kind !== before[name]) {
        line.className = 'flipped';
        line.append(', changed its mind');
      }
      item.append(line);
    }
  }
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
    lookInside(pixels, truth, models);
  }

  for (const kind of CLASSES) {
    const button = element('button', kind);
    button.type = 'button';
    button.onclick = event => isSecondClick(event) || answer(kind).catch(error => { $('question').textContent = error.message; });
    $('choices').append(button);
  }
  $('next').onclick = event => {
    if (isSecondClick(event)) return;
    turn = (turn + 1) % count;
    if (turn === 0) for (const id in right) right[id] = 0;
    ask();
    $('picture').scrollIntoView({ block: 'nearest' }); // on a phone, Next sits below the new picture
    $('question').focus({ preventScroll: true });
  };
  ask();

  // Until the first answer, explain a picture that comes near the end of the game
  modelsReady.then(models => {
    if (!insideRun) lookInside(new Uint8Array(buffer, FIRST_SHOWN * 3072, 3072), CLASSES[Math.floor(FIRST_SHOWN / 2)], models);
  }).catch(error => { $('inside-text').textContent = error.message; });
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

let chosen = 0; // only the newest chosen file may show its answers

async function showOwn(file, modelsReady) {
  const mine = ++chosen;
  $('own-status').textContent = 'Looking at your picture';
  let pixels;
  try {
    pixels = await readPhoto(file);
  } catch {
    if (mine !== chosen) return;
    $('own').hidden = true; // the answers on screen are about the previous file
    throw new Error('Your browser cannot open that file as a picture. Try a JPG or PNG.');
  }
  const models = await modelsReady;
  if (mine !== chosen) return;
  $('own').hidden = false;
  paint($('own-picture'), pixels);
  $('own-answers').replaceChildren(...models.map(({ name, layers }) => {
    const best = rank(layers, pixels);
    const box = element('div');
    box.append(element('h3', NAMES[name]), element('p', best[0].kind, 'verdict'));
    box.append(...shareBars(best));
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
