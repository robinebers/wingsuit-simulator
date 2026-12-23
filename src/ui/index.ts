import './ui.css';
import type { ExitPoint } from '../game/exits';
import type { GameState } from '../game/state';
import type { Device } from '../sim/input';
import { CONTROLS, CREDITS, GPU_LOST, HEAD, LABEL, NO_MOBILE_GPU, NO_WEBGPU, PAD_CONTROLS, PAD_PROMPT, PROMPT, SOUND, TOUCH, TOUCH_CONTROLS, WAIT, WEATHER } from './copy';
import { Combo, points, record } from './combo';
import { el, Figure, keyed, Line } from './dom';
import { Section } from './section';
import { speedUnit } from './speed-unit';
import { button, command, hold, screenGuard } from './touch';

export { GPU_LOST, NO_WEBGPU };

/** `y` is the exit height in metres above sea level. The list from public/world/exits.json fits as it is. */
export type Exit = Pick<ExitPoint, 'id' | 'name' | 'y'>;

export interface Weather {
  id: string;
  /** As it should read on the title screen, e.g. "Sunlit flurries" or "Auto". */
  label: string;
}

export interface UI {
  /** Call once per frame, after the sim and before `state.events` is cleared. */
  update(state: GameState): void;
  /** Real progress 0..1 and a short label such as "Terrain". */
  setLoading(progress: number, label: string): void;
  /** All exits and the selected one. Later changes are picked up from `state.exitId`. Left and right wrap around. */
  setExits(list: readonly Exit[], index: number): void;
  /** All kinds of weather and the selected one, switched with up and down. Only shown on the title screen. */
  setWeathers(list: readonly Weather[], index: number): void;
  /** Full screen message that stays. */
  showError(title: string, detail: string): void;
  showUnsupported(reason: string): void;
  dispose(): void;
}

/**
 * What is on screen. `blank` is the short gap after a landing in which the flight numbers turn into the final ones, `black`
 * the moment after an impact in which there is nothing at all.
 */
type Mode = 'loading' | 'title' | 'countdown' | 'flight' | 'canopy' | 'blank' | 'landed' | 'black' | 'died' | 'error';

/** Readouts change at most this often, seconds. Faster than this nobody can read. */
const SPEED_EVERY = 1 / 15;
const HEIGHT_EVERY = 1 / 12;
/** The height number gets a new place this often; the transition in ui.css is a little longer, so it never stops in between. */
const LIFT_EVERY = 0.1;
/** Height above ground at which the height number reaches the top line, metres. */
const HEIGHT_FULL = 1500;
/** The parachute hint stays at least this long, seconds, so that it can be read. */
const HINT_MIN = 1.6;
/** Seconds between the touchdown and the final numbers, and how long the flight numbers are gone before. */
const LANDED_AT = 1.7;
const BLANK = 0.3;
/** Seconds after an impact: black until the words come, and the words alone until the numbers and the way back come. */
const DIED_AT = 0.7;
const AFTER_A_BREATH = 2.4;

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (v: number) => v * v * (3 - 2 * v);

/** Whether the pilot stands in the right half of the picture. */
function pilotOnTheRight(s: GameState): boolean {
  const [x, y, z, w] = s.camera.quat, c = s.camera.pos;
  const dx = s.pos[0] - c[0], dy = s.pos[1] - c[1], dz = s.pos[2] - c[2];
  const right = dx * (1 - 2 * (y * y + z * z)) + dy * 2 * (x * y + w * z) + dz * 2 * (x * z - w * y);
  const ahead = -(dx * 2 * (x * z + w * y) + dy * 2 * (y * z - w * x) + dz * (1 - 2 * (x * x + y * y)));
  return right > 0.04 * Math.max(ahead, 0.5);
}

export function createUI(root: HTMLElement): UI {
  const mobile = matchMedia('(pointer: coarse)').matches;
  let device: Device = mobile ? 'touch' : 'keyboard';
  const guard = screenGuard();
  // ---------- elements ----------
  const name = el('name');
  const headPrompt = el('prompt');
  const head = el('head', name, headPrompt);

  const { label: speedLabel, perMs } = speedUnit(navigator.language);
  const speedFig = new Figure('wide');
  const speedSet = el('set', speedFig.el, el('unit', speedLabel));
  const speed = el('speed', speedSet, el('small label', LABEL.speed));

  const heightFig = new Figure('tall');
  const liftEl = el('lift', heightFig.el, el('unit', 'm'), el('small label', LABEL.drop));
  const height = el('height', liftEl);

  const airtime = new Line();
  const closest = new Line();
  const closestUnit = new Line();
  const distance = new Line();
  const stat = (cls: string, label: string, value: Line, unit?: Node | string) =>
    el(`stat ${cls}`, el('value', value.node), ...(unit ? [el('unit', unit)] : []), el('small label', label));
  // What a flight through the rings shows in place of the closest pass and the distance.
  const played = () => {
    const rings = new Line(), score = new Line(), best = new Line();
    const all = [stat('rings', LABEL.rings, rings), el('stat score', el('value', score.node), el('small label', best.node))];
    return { rings, score, best, all };
  };
  const landedGame = played(), diedGame = played();
  const closestStat = stat('closest', LABEL.closest, closest, closestUnit.node), distanceStat = stat('distance', LABEL.distance, distance, 'km');
  const landedStats = el('rest', stat('airtime', LABEL.airtime, airtime), closestStat, distanceStat, ...landedGame.all);

  const diedSpeed = new Line();
  const diedHeight = new Line();
  const diedClosest = new Line();
  const diedClosestStat = stat('closest', LABEL.closest, diedClosest, 'm');
  const diedHighStat = stat('high', LABEL.flown, diedHeight, 'm');
  const diedStats = el('died', stat('fast', LABEL.speed, diedSpeed, speedLabel), diedHighStat, diedClosestStat, ...diedGame.all);
  /** True when there was something to win in this flight. */
  function fillGame({ flow, course }: GameState, g: ReturnType<typeof played>, others: HTMLElement[]) {
    const game = course.got > 0 || flow.score > 0;
    for (const e of g.all) e.hidden = !game;
    for (const e of others) e.hidden = game;
    if (!game) return false;
    const { best, fresh } = record(flow.score);
    g.rings.set(`${course.got}/${course.rings.length}`);
    g.score.set(points(flow.score));
    g.best.set(fresh ? LABEL.record : `${LABEL.best} ${points(best)}`);
    return true;
  }
  const combo = new Combo();
  speed.append(combo.fuel);

  const previous = button(() => command({ exit: -1 }));
  const next = button(() => command({ exit: 1 }));
  previous.className = next.className = 'small';
  const exitsEl = el('exits', previous, next);

  const weatherText = new Line();
  const weatherWord = document.createElement('b');
  weatherWord.append(weatherText.node);
  const weatherArrow = el('');
  const weatherButton = button(() => command({ weather: 1 }), el('', WEATHER), weatherWord, weatherArrow);
  weatherButton.className = 'small';
  const weatherEl = el('weather', weatherButton);

  const controls = el('controls');
  const credits = el('credits', el('small', CREDITS));

  const counts = [3, 2, 1].map((n) => {
    const i = document.createElement('i');
    i.textContent = String(n);
    i.style.fontWeight = String({ 3: 430, 2: 560, 1: 700 }[n]);
    return i;
  });
  const count = el('count', ...counts);

  const hintText = el('prompt');
  const hint = el('hint', hintText);
  const noteText = new Line();
  const note = el('note', el('prompt', noteText.node));

  const section = new Section();
  const loadLabel = new Line();
  const loadingEl = el('loading', el('small', loadLabel.node));
  const veil = el('veil');

  const pause = el('pause', button(() => command({ pause: true }), TOUCH.pause));
  const fast = hold((on) => command({ tuck: on ? 1 : 0 }), TOUCH.fast);
  const slow = hold((on) => command({ spread: on ? 1 : 0 }), TOUCH.slow);
  const boost = hold((on) => command({ jet: on ? 1 : 0 }), TOUCH.boost);
  const deploy = new Line();
  const parachute = button(() => command({ chute: true }), deploy.node);
  const actions = el('actions', el('thumb', fast.el, slow.el), parachute, el('thumb', button(() => command({ trick: 1 }), TOUCH.roll), boost.el));
  const flare = el('flare', el('small', TOUCH.flare));
  const camera = new Line();
  const sound = new Line();
  const options = el('options', button(() => command({ camera: true }), TOUCH.camera, camera.node), button(() => command({ mute: true }), sound.node), el('small', TOUCH.distance));
  const stage = el('stage', veil, section.el, loadingEl, head, exitsEl, weatherEl, controls, credits, speed, height, landedStats, diedStats, count, combo.el, combo.arrow, hint, note, pause, actions, flare, options);
  const host = el('wsui', stage);
  for (const e of [speed, height]) e.setAttribute('aria-hidden', 'true');
  head.setAttribute('role', 'status');
  root.append(host);

  // ---------- layout, read once per resize ----------
  let width = 0;
  let tall = 0;
  let unit = 14;
  /** Pixels the height number can rise from the ground line to the top line. */
  let travel = 0;
  let clearance = 0;
  let heightLeft = 0;
  let heightRight = 0;
  let cellWidth = 0;

  let exits: readonly Exit[] = [{ id: 'jungfrau', name: 'Jungfrau', y: 4039.6 }];
  let exitIndex = 0;
  const exitElevation = () => exits[exitIndex].y;

  function layout() {
    const oldTravel = travel - clearance;
    width = stage.clientWidth;
    tall = stage.clientHeight;
    const style = getComputedStyle(stage);
    unit = parseFloat(style.getPropertyValue('--m')) || 14;
    clearance = parseFloat(style.getPropertyValue('--clearance')) || 0;
    travel = height.offsetTop - count.offsetTop;
    heightLeft = height.offsetLeft;
    heightRight = heightLeft + height.offsetWidth;
    cellWidth = heightFig.el.offsetWidth / 4;
    section.layout(
      {
        width,
        height: stage.clientHeight,
        left: head.offsetLeft,
        right: heightRight,
        ground: height.offsetTop + height.offsetHeight,
        // The pen ends right under the exit height; on the error screen below the message.
        top: head.offsetTop + height.offsetHeight + (mode === 'error' ? 14 : 1.5) * unit,
      },
      exitElevation(),
    );
    if (mode === 'loading') drawLoading();
    if (mode === 'error') section.draw(0);
    if (mode === 'title') placeHeight(0, travel);
    if (oldTravel > 0 && (mode === 'flight' || mode === 'canopy')) {
      const scale = (travel - clearance) / oldTravel;
      lift *= scale;
      liftVel *= scale;
      liftEl.classList.remove('glide');
      placeHeight(0, lift);
    }
  }

  let hx = 0;
  let hy = 0;
  function placeHeight(x: number, lift: number) {
    // Whole device pixels keep the figures crisp while they travel.
    const d = devicePixelRatio || 1;
    x = Math.round(x * d) / d;
    lift = Math.round(lift * d) / d;
    if (x === hx && lift === hy) return;
    hx = x;
    hy = lift;
    liftEl.style.transform = `translate3d(${x}px,${-lift}px,0)`;
  }

  const ink = document.createElement('canvas').getContext('2d')!;
  /** The headline: text, weight and its measure in --m, 0 for the whole width. */
  let headline: [string, number, number] = ['', 700, 0];
  type Prompt = 'title' | 'paused' | 'landed' | 'died';
  let waiting = false;
  function promptFor(key: Prompt) {
    if (key === 'title' && waiting) return keyed(WAIT);
    if (device !== 'touch') return keyed((device === 'gamepad' ? PAD_PROMPT : PROMPT)[key]);
    if (key === 'title') return [button(() => command({ start: true }), TOUCH.title)];
    const again = button(() => command({ restart: true }), key === 'paused' ? TOUCH.restart : TOUCH[key]);
    const change = button(() => command({ title: true }), TOUCH.change);
    return key === 'paused' ? [button(() => command({ resume: true }), TOUCH.paused), again, change] : [again, change];
  }
  function setHead(text: string, prompt: Prompt, weight = 700, measure = 45.4) {
    headline = [text, weight, measure];
    headPrompt.replaceChildren(...promptFor(prompt));
    fitHead();
  }
  /** Fits the headline to its measure by choosing the width of the letters, not their size. */
  function fitHead() {
    const [text, weight, max] = headline;
    const measure = max ? max * unit : width - 2 * head.offsetLeft;
    name.textContent = text;
    name.style.fontWeight = String(weight);
    let lo = 75;
    let hi = 125;
    name.style.fontStretch = '125%';
    if (name.offsetWidth > measure) {
      for (let i = 0; i < 6; i++) {
        const mid = (lo + hi) / 2;
        name.style.fontStretch = `${mid}%`;
        if (name.offsetWidth > measure) hi = mid;
        else lo = mid;
      }
      name.style.fontStretch = `${lo}%`;
    } else lo = 125;
    // Pull the first letter out by its own side bearing so that its ink stands on the margin.
    ink.font = `${weight} ${lo > 118 ? 'expanded ' : lo > 106 ? 'semi-expanded ' : lo > 93 ? '' : lo > 81 ? 'semi-condensed ' : 'condensed '}100px "Special Gothic UI"`;
    name.style.marginLeft = `${ink.measureText(text.charAt(0)).actualBoundingBoxLeft / 100}em`;
  }
  /** A short dip when a word on the title screen is swapped. */
  const swap = (e: HTMLElement) => mode === 'title' && e.animate({ opacity: [0, 1] }, { duration: 320, easing: 'ease-out' });

  // ---------- modes ----------
  let mode: Mode = 'loading';
  let paused = false;

  const parts: [HTMLElement, readonly Mode[]][] = [
    [section.el, ['loading', 'error']],
    [loadingEl, ['loading']],
    [head, ['title', 'landed', 'died', 'error']],
    [exitsEl, ['title']],
    [weatherEl, ['title']],
    [controls, ['title']],
    [credits, ['title']],
    [speed, ['flight', 'canopy', 'landed']],
    [height, ['loading', 'title', 'flight', 'canopy', 'landed']],
    [landedStats, ['landed']],
    [count, ['countdown']],
  ];

  function show() {
    stage.dataset.mode = mode;
    stage.toggleAttribute('data-paused', paused);
    for (const [e, modes] of parts) e.classList.toggle('on', paused ? e === head : modes.includes(mode));
    const flying = !paused && (mode === 'countdown' || mode === 'flight' || mode === 'canopy');
    const touch = device === 'touch';
    pause.classList.toggle('on', touch && flying);
    options.classList.toggle('on', touch && paused);
    if (!touch || !flying || mode !== 'flight') setActions(false);
    flare.classList.toggle('on', touch && flying && mode === 'canopy');
    guard.set((mobile || touch) && flying);
    const dark = mode === 'loading' || mode === 'error' || mode === 'black' ? 1 : mode === 'died' ? 0.55 : paused ? 0.5 : 0;
    if (dark) veil.style.setProperty('--dark', String(dark));
    veil.classList.toggle('on', dark > 0);
  }

  function setMode(next: Mode) {
    if (next === mode) return;
    const from = mode;
    mode = next;
    if (next === 'title') {
      setHead(exits[exitIndex].name, 'title');
      heightShown = exitElevation();
      heightFig.set(Math.round(heightShown));
      placeHeight(0, travel);
    } else if (next === 'loading') {
      finishing = false;
      startLoading();
    }
    if (next !== 'flight') setHint(false);
    if (next !== 'died') afterABreath(false);
    if (next !== 'flight' && next !== 'canopy') liftEl.classList.remove('glide');
    if (from === 'loading') cancelAnimationFrame(raf);
    show();
  }

  // ---------- loading ----------
  let loadTarget = 0;
  let loadShown = 0;
  let finishing = false;
  let raf = 0;
  let rafLast = 0;
  const still = matchMedia('(prefers-reduced-motion: reduce)');

  function drawLoading() {
    section.draw(loadShown);
    const digits = section.elevation >= 1000 ? 4 : 3;
    heightFig.set(loadShown < 1 ? Math.round(section.elevation / 10) * 10 : Math.round(section.elevation));
    if (still.matches) return placeHeight(0, travel);
    // The number stands above the pen and follows it to its place on the title screen.
    const visible = heightRight - heightLeft - (4 - digits) * cellWidth;
    const right = Math.max(head.offsetLeft + visible, section.x);
    placeHeight(right - heightRight, height.offsetTop + height.offsetHeight - (section.y - 1.5 * unit));
  }

  function loadingFrame(now: number) {
    if (mode !== 'loading') return;
    const dt = Math.min(0.05, (now - rafLast) / 1000);
    rafLast = now;
    const target = finishing ? 1 : loadTarget;
    const before = loadShown;
    // Eases towards the real value, never past it. Once everything is ready the pen runs home.
    loadShown = Math.min(target, loadShown + Math.max((target - loadShown) * (1 - Math.exp(-dt * 4)), (finishing ? 0.9 : 0.02) * dt));
    if (loadShown !== before) drawLoading();
    if (finishing && loadShown >= 1) return setMode('title');
    raf = requestAnimationFrame(loadingFrame);
  }
  function startLoading() {
    cancelAnimationFrame(raf);
    rafLast = performance.now();
    raf = requestAnimationFrame(loadingFrame);
  }

  // ---------- flight ----------
  let speedShown = 0;
  let speedAt = 0;
  let heightShown = 0;
  let heightAt = 0;
  let lift = 0;
  let liftVel = 0;
  let liftAt = 0;

  /** Cells in use. Grows at once, shrinks only where the caller allows it, so it cannot flip back and forth. */
  let digits = 0;
  function showSpeed(value: number, weight: number, shrink: boolean) {
    const need = Math.max(shrink ? 1 : digits, String(value).length);
    if (need !== digits) {
      speedSet.classList.toggle('glide', need < digits);
      speedSet.style.setProperty('--blank', String(3 - (digits = need)));
    }
    speedFig.set(value);
    speedFig.setWeight(weight);
  }

  /**
   * Speed, height and the place of the height number. Everything is calculated every frame, but at most one thing is
   * written to the page per frame; the others wait for the next one. Returns false when there was nothing to write.
   */
  function flight(s: GameState, dt: number): boolean {
    const h = Math.max(0, s.agl);
    // The number floats at the pilot's height: a critically damped spring, more sensitive close to the ground.
    const goal = still.matches ? 0 : (travel - clearance) * Math.sqrt(clamp01(h / HEIGHT_FULL));
    const w = 5;
    liftVel += ((goal - lift) * w * w - 2 * w * liftVel) * dt;
    lift = Math.max(0, lift + liftVel * dt);

    const v = s.airspeed * perMs;
    if (s.time >= speedAt && Math.abs(v - speedShown) > 0.6) {
      speedShown = Math.round(v);
      speedAt = s.time + SPEED_EVERY;
      const shrink = s.phase === 'canopy' ? speedShown < 97 && speedShown > 12 : s.phase === 'landed';
      // Weight follows the real speed, 11 to 70 m/s, in either unit.
      showSpeed(speedShown, 430 + 10 * Math.round(27 * smooth(clamp01((s.airspeed - 11) / 58))), shrink);
      return true;
    }
    // Coarser steps high up keep the last digits calm.
    const step = h > 300 ? 10 : h > 100 ? 5 : 1;
    if (s.time >= heightAt && Math.abs(h - heightShown) > 0.6 * step) {
      heightShown = Math.round(h / step) * step;
      heightAt = s.time + HEIGHT_EVERY;
      heightFig.set(Math.min(9999, heightShown));
      return true;
    }
    if (s.time >= liftAt) {
      liftAt = s.time + LIFT_EVERY;
      liftEl.classList.add('glide');
      // Aim at where the number will be when the next update comes.
      placeHeight(0, Math.max(0, lift + liftVel * LIFT_EVERY));
      return true;
    }
    return false;
  }

  // ---------- parachute hint ----------
  let hintOn = false;
  let hintUntil = 0;
  let actionsOn = false;
  function setActions(on: boolean) {
    if (actionsOn === on) return;
    actions.classList.toggle('on', (actionsOn = on));
    if (!on) for (const b of [fast, slow, boost]) b.release();
  }
  /** Who has opened the parachute once needs no hint any more. */
  let learned = false;
  function setHint(on: boolean) {
    if (on !== hintOn) hint.classList.toggle('on', (hintOn = on));
  }
  function parachuteHint(s: GameState) {
    if (s.phase === 'deploy') learned = true;
    if (device === 'touch') {
      setActions(!s.paused && (s.phase === 'flight' || (s.phase === 'exit' && s.phaseTime > 1.5)));
      deploy.set(s.hint === 'deploy' ? TOUCH.deploy : TOUCH.parachute);
      return;
    }
    const want = s.hint === 'deploy' && !learned;
    if (want && !hintOn) hintUntil = s.time + HINT_MIN;
    setHint(want || (s.time < hintUntil && !learned));
  }

  // ---------- the end ----------
  let closestPass = Infinity;
  const metres = (d: number) => (d < 10 ? d.toFixed(1) : String(Math.round(d)));

  function fillLanded(s: GameState) {
    const t = s.stats;
    showSpeed(Math.round(t.maxSpeed * perMs), 700, true);
    const drop = Math.round(t.verticalDrop);
    heightFig.set(drop);
    height.style.setProperty('--empty', String(4 - String(drop).length));
    lift = liftVel = 0;
    placeHeight(0, 0);
    const sec = Math.floor(t.airtime);
    airtime.set(`${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`);
    const c = Math.min(closestPass, t.minProximity);
    closest.set(c >= 250 ? '–' : metres(c));
    closestUnit.set(c >= 250 ? '' : 'm');
    distance.set((t.distance / 1000).toFixed(1));
    fillGame(s, landedGame, [closestStat, distanceStat]);
    setHead(HEAD.landed, 'landed');
  }

  function fillDied(s: GameState) {
    const t = s.stats;
    diedSpeed.set(String(Math.round(t.maxSpeed * perMs)));
    diedHeight.set(String(Math.round(t.verticalDrop)));
    // The impact drives the raw minimum to zero; what counts is the closest pass before it, if there was one.
    if (!fillGame(s, diedGame, [diedHighStat, diedClosestStat])) diedClosestStat.hidden = closestPass === Infinity;
    if (closestPass < Infinity) diedClosest.set(metres(closestPass));
    setHead(HEAD.died, 'died', 430, 0);
  }
  let breathed = false;
  function afterABreath(on: boolean) {
    if (on === breathed) return;
    breathed = on;
    stage.toggleAttribute('data-breathed', on);
    diedStats.classList.toggle('on', on);
  }

  // ---------- public ----------
  let muted = false;
  let noteTimer = 0;
  function setMuted(next: boolean) {
    muted = next;
    if (device === 'touch' && paused) return;
    noteText.set(muted ? SOUND.off : SOUND.on);
    note.classList.add('on');
    clearTimeout(noteTimer);
    noteTimer = window.setTimeout(() => note.classList.remove('on'), 1300);
  }

  function setExits(list: readonly Exit[], index: number) {
    if (!list.length) return;
    const changed = list !== exits;
    exits = list;
    exitIndex = Math.max(0, Math.min(list.length - 1, index));
    const neighbour = (step: number) => list[(exitIndex + step + list.length) % list.length];
    previous.replaceChildren(...(list.length > 1 ? [el('', '←'), neighbour(-1).name] : []));
    next.replaceChildren(...(list.length > 1 ? [neighbour(1).name, el('', '→')] : []));
    if (mode === 'title' && name.textContent !== list[exitIndex].name) {
      setHead(list[exitIndex].name, 'title');
      swap(name);
      swap(exitsEl);
    }
    if (changed) layout();
  }

  function setWeathers(list: readonly Weather[], index: number) {
    weatherText.set(list[Math.max(0, Math.min(list.length - 1, index))]?.label ?? '');
    swap(weatherWord);
    weatherEl.hidden = list.length === 0;
  }

  function showError(title: string, detail: string) {
    mode = 'error';
    paused = false;
    setHint(false);
    note.classList.remove('on');
    show();
    layout();
    headline = [title, 700, 0];
    headPrompt.replaceChildren(...keyed(detail));
    fitHead();
  }

  function showUnsupported(reason: string) {
    if (!mobile) return showError(NO_WEBGPU.title, NO_WEBGPU.detail);
    const missing = reason.split('lacks: ')[1];
    showError(NO_MOBILE_GPU.title, missing ? `${NO_MOBILE_GPU.features} ${missing}` : NO_MOBILE_GPU.browser);
  }

  function update(s: GameState) {
    if (mode === 'error') return;
    const p = s.phase;
    if (mode === 'loading') {
      if (p === 'loading') return;
      finishing = true;
      if (p === 'title') return;
    }
    const dt = Math.min(0.05, s.dt);

    const inFlight = p === 'exit' || p === 'flight' || p === 'deploy';
    if (p === 'loading') setMode('loading');
    else if (p === 'title') setMode('title');
    else if (p === 'countdown') {
      let value = 0;
      for (const e of s.events) if (e.type === 'countdown') value = e.value;
      if (mode !== 'countdown' && !value) value = 3;
      if (value) for (let i = 0; i < 3; i++) counts[i].classList.toggle('now', i === 3 - value);
      // The camera cuts once per second, on the same frame or the one after. The number stands where the pilot is not.
      if (value || s.camera.cut) count.classList.toggle('left', pilotOnTheRight(s));
      setMode('countdown');
    } else if (inFlight || p === 'canopy') {
      if (mode !== 'flight' && mode !== 'canopy') {
        // First frame after the jump: start from what is true now instead of easing in from the last flight.
        closestPass = Infinity;
        speedAt = heightAt = 0;
        speedShown = heightShown = -100;
        digits = 0;
        lift = still.matches ? 0 : (travel - clearance) * Math.sqrt(clamp01(Math.max(0, s.agl) / HEIGHT_FULL));
        liftVel = 0;
        // Everything is in place on the very first frame; gliding starts with the next one.
        liftAt = s.time + LIFT_EVERY;
        placeHeight(0, lift);
        while (flight(s, 0));
      }
      setMode(p === 'canopy' ? 'canopy' : 'flight');
      flight(s, dt);
      parachuteHint(s);
      if (!s.paused) combo.update(s, width, tall);
      for (const e of s.events) if (e.type === 'nearMiss') closestPass = Math.min(closestPass, e.value);
    } else if (p === 'crashed') {
      if (s.phaseTime < DIED_AT) setMode('black');
      else if (mode !== 'died') {
        fillDied(s);
        setMode('died');
      }
      if (s.phaseTime >= AFTER_A_BREATH) afterABreath(true);
    } else if (s.phaseTime < LANDED_AT - BLANK) flight(s, dt);
    else if (s.phaseTime < LANDED_AT) setMode('blank');
    else if (mode !== 'landed') {
      fillLanded(s);
      setMode('landed');
    }

    if (mode === 'title') {
      if (waiting !== (s.hint === 'wait')) {
        waiting = !waiting;
        headPrompt.replaceChildren(...promptFor('title'));
        swap(headPrompt);
      }
      if (exits[exitIndex].id !== s.exitId) {
        const i = exits.findIndex((e) => e.id === s.exitId);
        if (i >= 0) setExits(exits, i);
      }
      const goal = exitElevation();
      if (heightShown !== goal) {
        // Switching exits spins the altimeter to the new height.
        heightShown += (goal - heightShown) * (1 - Math.exp(-dt * 11));
        if (Math.abs(goal - heightShown) < 3) heightShown = goal;
        heightFig.set(heightShown === goal ? Math.round(goal) : Math.round(heightShown / 10) * 10);
      }
    }

    if (s.muted !== muted) setMuted(s.muted);
    const pause = s.paused && (mode === 'flight' || mode === 'canopy' || mode === 'countdown');
    if (pause !== paused) {
      paused = pause;
      if (paused) setHead(HEAD.paused, 'paused');
      show();
    }
    if (paused && device === 'touch') {
      camera.set(TOUCH.cameras[s.camera.mode]);
      sound.set(muted ? SOUND.off : SOUND.on);
    }
  }

  const refit = () => {
    layout();
    fitHead();
  };
  const setDevice = () => {
    host.classList.toggle('glass', mobile || device === 'touch');
    stage.dataset.device = device;
    const help = device === 'touch' ? TOUCH_CONTROLS : device === 'gamepad' ? PAD_CONTROLS : CONTROLS;
    weatherArrow.textContent = device === 'touch' ? '→' : '↑↓';
    controls.replaceChildren(...help.map((text) => el('small', ...keyed(text))));
    hintText.replaceChildren(...keyed((device === 'gamepad' ? PAD_PROMPT : PROMPT).parachute));
    setHint(false);
    if (paused) headPrompt.replaceChildren(...promptFor('paused'));
    else if (mode === 'title' || mode === 'died' || mode === 'landed') headPrompt.replaceChildren(...promptFor(mode));
    for (const b of [previous, next, weatherButton]) b.disabled = device !== 'touch';
    show();
  };
  const deviceChanged = (e: Event) => {
    const next = (e as CustomEvent<Device>).detail;
    if (device === next) return;
    device = next;
    setDevice();
    refit();
  };
  window.addEventListener('wing-device', deviceChanged);
  const observer = new ResizeObserver(refit);
  observer.observe(host);
  if (mobile) observer.observe(count);
  setWeathers([], 0);
  setDevice();
  layout();
  startLoading();
  if (!('gpu' in navigator)) showUnsupported('');
  void document.fonts.load('700 40px "Special Gothic UI"').then(refit);

  return {
    update,
    setLoading(progress, label) {
      loadTarget = clamp01(progress);
      loadLabel.set(label);
    },
    setExits,
    setWeathers,
    showError,
    showUnsupported,
    dispose() {
      cancelAnimationFrame(raf);
      clearTimeout(noteTimer);
      observer.disconnect();
      guard.dispose();
      window.removeEventListener('wing-device', deviceChanged);
      host.remove();
    },
  };
}
