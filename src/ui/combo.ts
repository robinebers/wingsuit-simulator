import type { GameEvent, GameState, TrickName, Vec3 } from '../game/state';
import { ringAt } from '../sim/course';
import { COMBO } from './copy';
import { el, Line } from './dom';

/** Points on the display change at most this often, seconds. */
const EVERY = 1 / 12;

const spot: Vec3 = [0, 0, 0];
const number = new Intl.NumberFormat('en-US');
export const points = (v: number) => number.format(Math.round(v));

/** Rings, score and the running combo at the top, the fuel over the speed, and the arrow to a ring that is out of the picture. */
export class Combo {
  readonly fuel = el('fuel', el('tank'));
  readonly arrow = el('arrow');
  private readonly rings = new Line();
  private readonly score = new Line();
  private readonly run = new Line();
  private readonly mult = new Line();
  private readonly times = el('times', this.mult.node);
  private readonly running = el('running', el('value', this.run.node), this.times);
  private readonly time = el('time', el('left'));
  private readonly words = [0, 1, 2].map(() => {
    const line = new Line();
    return { line, el: el('word', line.node) };
  });
  readonly el = el('combo', el('small', el('', this.rings.node), el('', this.score.node)), this.running, this.time, el('words', ...this.words.map((w) => w.el)));
  private at = 0;
  private word = 0;
  private hot = false;
  private low = false;
  private pointing = false;

  update(s: GameState, width: number, height: number): void {
    const { flow, course } = s;
    this.el.classList.toggle('on', flow.on);
    this.fuel.classList.toggle('on', flow.on);
    for (const e of s.events) this.on(e, flow.mult);
    this.point(s, width, height);
    if (!flow.on || s.time < this.at) return;
    this.at = s.time + EVERY;
    this.rings.set(course.rings.length ? `${COMBO.rings} ${course.got}/${course.rings.length}` : '');
    this.score.set(flow.score ? `${COMBO.score} ${points(flow.score)}` : '');
    const hot = flow.run >= 1;
    if (hot !== this.hot) this.running.classList.toggle('on', (this.hot = hot));
    this.time.classList.toggle('on', hot);
    if (hot) {
      this.run.set(points(flow.run));
      this.mult.set(`×${flow.mult}`);
      (this.time.firstChild as HTMLElement).style.transform = `scaleX(${flow.left.toFixed(3)})`;
    }
    (this.fuel.firstChild as HTMLElement).style.transform = `scaleX(${flow.fuel.toFixed(3)})`;
    const low = flow.fuel < 0.2;
    if (low !== this.low) this.fuel.classList.toggle('low', (this.low = low));
  }

  hide(): void {
    this.arrow.classList.toggle('on', (this.pointing = false));
  }

  private on(e: GameEvent, mult: number): void {
    if (e.type === 'ring') this.say(`${e.kind === 'gold' ? COMBO.gold : e.kind === 'turbo' ? COMBO.turbo : e.middle ? COMBO.middle : COMBO.ring} +${points(e.value)}`, e.middle || e.kind === 'gold' ? 'gold' : 'good');
    else if (e.type === 'ringMissed') this.say(COMBO.missed, 'bad');
    else if (e.type === 'trick') this.say(`${COMBO.tricks[e.name as TrickName]} +${points(e.value)}`, '');
    else if (e.type === 'scrape') this.say(COMBO.scrape, 'bad');
    else if (e.type === 'courseDone') this.say(`${COMBO.done} ${e.value}`, 'gold');
    else if (e.type === 'combo') {
      this.times.style.setProperty('--hot', String((mult - 1) / 9));
      this.times.animate({ transform: ['scale(1.7)', 'none'] }, { duration: 260, easing: 'cubic-bezier(0.2, 0.8, 0.3, 1)' });
    }
  }

  private say(text: string, tone: string): void {
    const w = this.words[this.word++ % this.words.length];
    w.line.set(text);
    w.el.className = `word ${tone}`;
    w.el.parentElement!.append(w.el);
    w.el.getAnimations().forEach((a) => a.cancel());
    w.el.animate(
      [{ opacity: 0, transform: 'scale(1.5)' }, { opacity: 1, transform: 'none', offset: 0.14 }, { opacity: 1, transform: 'none', offset: 0.7 }, { opacity: 0, transform: 'translateY(0.6em)' }],
      { duration: 1100, easing: 'ease-out' },
    );
  }

  private point(s: GameState, width: number, height: number): void {
    const r = s.course.rings[s.course.next];
    if (!r || !s.flow.on) return this.pointing ? this.hide() : undefined;
    const { pos, quat: [x, y, z, w], fovY } = s.camera, at = ringAt(r, s.course.clock, spot), a = at[0] - pos[0], b = at[1] - pos[1], c = at[2] - pos[2];
    const right = a * (1 - 2 * (y * y + z * z)) + b * 2 * (x * y + w * z) + c * 2 * (x * z - w * y);
    const up = a * 2 * (x * y - w * z) + b * (1 - 2 * (x * x + z * z)) + c * 2 * (y * z + w * x);
    const ahead = -(a * 2 * (x * z + w * y) + b * 2 * (y * z - w * x) + c * (1 - 2 * (x * x + y * y)));
    const half = Math.tan(fovY / 2), flat = Math.max(ahead, 1);
    const out = ahead < 1 || Math.abs(right / flat) > half * (width / height) * 0.96 || Math.abs(up / flat) > half * 0.96;
    if (out !== this.pointing) this.arrow.classList.toggle('on', (this.pointing = out));
    if (!out) return;
    const turn = Math.atan2(-up, right), reach = 0.33 * Math.min(width, height);
    this.arrow.style.transform = `translate(${(Math.cos(turn) * reach).toFixed(1)}px, ${(Math.sin(turn) * reach).toFixed(1)}px) rotate(${turn.toFixed(3)}rad)`;
  }
}

/** The best score on this device. Returns true for a new one. */
export function record(score: number): { best: number; fresh: boolean } {
  let before = 0;
  try {
    before = Number(localStorage.getItem('wing-best')) || 0;
    if (score > before) localStorage.setItem('wing-best', String(Math.round(score)));
  } catch {
    // Private windows may keep nothing.
  }
  return { best: Math.max(before, score), fresh: score > before };
}
