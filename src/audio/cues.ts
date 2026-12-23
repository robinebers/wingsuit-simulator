import { clamp, smoothstep, v3 } from '../engine/math';
import type { GameEvent, GameState, Vec3 } from '../game/state';
import type { SoundName } from './bank/sounds';
import { SPEED_OF_SOUND } from './dsp/util';
import type { Graph, PlayOptions, Playing } from './graph';
import type { Senses } from './sense';

const pick = (lo: number, hi: number): number => lo + (hi - lo) * Math.random();
const between = <T>(list: readonly T[]): T => list[Math.floor(Math.random() * list.length)];

/** False for an event with a broken number in it. One NaN in a filter would silence the game for good. */
function sane(e: GameEvent): boolean {
  const numbers = Object.values(e).flat().filter((v) => typeof v !== 'string');
  return numbers.every((v) => Number.isFinite(v));
}

/** Answers to things that happen: which one-shots play, what ducks, what the body does. */
export class Cues {
  private later: { at: number; run: () => void }[] = [];
  private clock = 0;
  private lastGasp = -10;
  private nextFidget = 3;
  private lastLoad = 1;
  private nextCreak = 0;
  private nextJet = 0;
  /** Parachute one-shots still to come. If it opens early they are cut. */
  private opening: Playing[] = [];
  constructor(
    private readonly graph: Graph,
    private readonly senses: Senses,
  ) {}

  /**
   * A sound the pilot or the gear makes. On board it is all around the head. A camera that stands somewhere else hears
   * it from there: later, softer, duller, and with more echo.
   */
  private act(name: SoundName, s: GameState, o: PlayOptions): Playing {
    const to = v3.sub(s.pos, s.camera.pos);
    const range = v3.length(to);
    if (s.camera.mode !== 'cinematic' || range < 8) return this.graph.play(name, o);
    return this.graph.play(name, {
      ...o,
      gain: (o.gain ?? 1) * (14 / (6 + range)),
      delay: (o.delay ?? 0) + range / SPEED_OF_SOUND,
      dir: this.senses.head(v3.scale(to, 1 / range)),
      cut: clamp(21000 / (1 + range / 95), 500, 16000),
      room: (o.room ?? 0) * 1.6 + 0.1,
    });
  }

  private in(seconds: number, run: () => void): void {
    this.later.push({ at: this.clock + seconds, run });
  }

  update(s: GameState, dt: number): void {
    this.clock += dt;
    const due = this.later.filter((l) => l.at <= this.clock);
    if (due.length) {
      this.later = this.later.filter((l) => l.at > this.clock);
      for (const l of due) l.run();
    }
    for (const e of s.events) if (sane(e)) this.on(e, s);
    this.jet(s);
    this.fidget(s);
    this.harness(s);
  }

  private jet(s: GameState): void {
    if (s.paused || s.flow.burn < 0.3 || this.clock < this.nextJet) return;
    this.nextJet = this.clock + 0.42;
    this.graph.play('jet', { gain: 0.5 * s.flow.burn, rate: pick(0.94, 1.08), room: 0.1, bus: 'body' });
  }

  private on(e: GameEvent, s: GameState): void {
    const { graph, senses } = this;
    switch (e.type) {
      case 'countdown':
        // The camera sits on top of the helmet, so its beeper is above and a little in front.
        graph.play('beep', { gain: 0.115, dir: [0.15, 0.75, 0.62], cut: 9000, room: 0.12, steady: true });
        if (e.value === 1) this.in(0.34, () => graph.send({ type: 'exhale', strength: 3.6 }));
        if (e.value === 2) graph.play('rustle0', { gain: 0.05, delay: 0.3, bus: 'body' });
        break;
      case 'jump':
        graph.play('beepGo', { gain: 0.095, dir: [0.15, 0.75, 0.62], cut: 9000, steady: true });
        this.act('push', s, { gain: 0.34, room: 0.4 });
        graph.play('rustle1', { gain: 0.11, delay: 0.05, bus: 'body' });
        break;
      case 'pressurized':
        graph.send({ type: 'inflate' });
        this.act('inflate', s, { gain: 0.62, room: 0.12 });
        graph.toMaster({ type: 'duck', depth: 3, hold: 0.04, release: 0.4 });
        break;
      case 'nearMiss': {
        const [x, y, f] = senses.head(e.dir);
        graph.send({ type: 'nearMiss', distance: e.value, x, y, f, speed: s.airspeed });
        const scare = clamp(1.15 - e.value / 16, 0, 1);
        senses.startle(0.4 * scare);
        if (scare > 0.45 && this.clock - this.lastGasp > 5) {
          this.lastGasp = this.clock;
          this.in(0.12, () => graph.send({ type: 'gasp' }));
        }
        graph.toMaster({ type: 'duck', depth: 2.2 * scare, hold: 0.05, release: 0.5 });
        break;
      }
      case 'trick':
        if (e.name === 'roll') {
          graph.send({ type: 'nearMiss', distance: 5, x: s.flow.spin < 0 ? -0.6 : 0.6, y: 0.2, f: 0.5, speed: s.airspeed });
          graph.play('rustle1', { gain: 0.3, rate: 1.5, bus: 'body' });
        } else graph.play('chime', { gain: 0.1, rate: 1.9, room: 0.2, steady: true });
        break;
      case 'ring': {
        // Up a pentatonic scale with every ring in a row.
        const n = Math.min(e.streak - 1, 12), up = [0, 2, 4, 7, 9][n % 5] + 12 * Math.floor(n / 5);
        graph.play('chime', { gain: 0.3, rate: 0.8 * 2 ** (up / 12), room: 0.25, steady: true });
        if (e.middle || e.kind === 'gold') graph.play('chime', { gain: 0.24, rate: 0.8 * 2 ** ((up + 7) / 12), delay: 0.08, room: 0.35, steady: true });
        graph.play('popper', { gain: e.kind === 'turbo' ? 0.5 : 0.32, room: 0.3 });
        graph.send({ type: 'nearMiss', distance: 4, x: 0, y: 0, f: 1, speed: s.airspeed });
        break;
      }
      case 'jet':
        this.act(e.value ? 'ignite' : 'flameout', s, { gain: 0.6, room: 0.15, bus: 'body' });
        break;
      case 'ringMissed':
        graph.play('chime', { gain: 0.26, rate: 0.42, cut: 1600, steady: true });
        break;
      case 'courseDone':
        for (const [i, up] of [0, 4, 7, 12].entries()) graph.play('chime', { gain: 0.26, rate: 1.1 * 2 ** (up / 12), delay: 0.13 * i, room: 0.4, steady: true });
        break;
      case 'combo':
        graph.play('chime', { gain: 0.07, rate: 1.6 * 2 ** (e.value / 12), room: 0.2, steady: true });
        break;
      case 'bank':
        if (e.value >= 1000) for (const [i, up] of [0, 4, 7, 12].entries()) graph.play('chime', { gain: 0.09, rate: 1.3 * 2 ** (up / 12), delay: 0.065 * i, room: 0.35, steady: true });
        break;
      case 'scrape':
        this.act('crash', s, { gain: 0.22 + 0.012 * Math.min(e.value, 20), cut: 1800, room: 0.2 });
        graph.play('rustle0', { gain: 0.35, rate: 1.2, bus: 'body' });
        graph.toMaster({ type: 'duck', depth: 4, hold: 0.06, release: 0.5 });
        senses.startle(0.5);
        break;
      case 'cloudEnter':
        graph.play('cloud', { gain: 0.17 });
        break;
      case 'cloudExit':
        graph.play('cloud', { gain: 0.1, rate: 1.4 });
        break;
      case 'deploy':
        this.opening = [
          this.act('pilotChute', s, { gain: 0.3 }),
          this.act('lines', s, { gain: 0.26, delay: 0.47 }),
          this.act('stretch', s, { gain: 0.55, delay: 1.14 }),
        ];
        break;
      case 'canopyOpen': {
        for (const o of this.opening) o.stop();
        this.opening = [];
        const hard = clamp(0.75 + s.canopyDamage * 0.6 + smoothstep(25, 60, s.airspeed) * 0.25, 0.6, 1.2);
        this.act(between(['crack0', 'crack1'] as const), s, { gain: 0.92 * hard, room: 0.62, rate: pick(0.96, 1.03) });
        this.act('stretch', s, { gain: 0.35 * hard, delay: 0.05, rate: 0.9 });
        this.act('jingle', s, { gain: 0.05, delay: 0.16 });
        graph.toMaster({ type: 'duck', depth: 5, hold: 0.12, release: 0.9 });
        senses.startle(0.15);
        break;
      }
      case 'land':
        this.touchdown(e.value, s);
        break;
      case 'impact':
        this.crash(e.value, s);
        break;
      case 'lightning':
        this.lightning(e.pos, e.energy, s);
        break;
      case 'cameraMode':
        graph.play('click', { gain: 0.035, cut: 8000, steady: true });
        break;
    }
  }

  /** The landing itself, the steps that run the speed out, and the nylon that follows. */
  private touchdown(speed: number, s: GameState): void {
    const { graph } = this;
    const weight = clamp(0.35 + speed / 11, 0.4, 1.15);
    const ground = this.senses.surfaceAt?.(s.pos[0], s.pos[2]) ?? 4;
    const wet = s.weather.wetness > 0.25 && ground !== 2 && ground !== 3;
    const firm = ground === 2 || ground === 3 || ground <= 1 || ground === 6 || ground === 7;
    this.act('land', s, { gain: 0.6 * weight, room: 0.22 });
    if (firm) this.act('step0', s, { gain: 0.3 * weight, dir: [0, -0.9, 0.3] });
    const steps = Math.round(clamp(speed * 0.9, 1, 9));
    let at = 0.3;
    for (let i = 0; i < steps; i++) {
      const fade = 1 - i / (steps + 2);
      const name = firm ? between(['step0', 'step1', 'step2'] as const) : between(['swish0', 'swish1', 'swish2'] as const);
      this.act(name, s, { gain: 0.24 * fade * weight, delay: at, dir: [i % 2 ? 0.35 : -0.35, -0.85, 0.35], rate: pick(0.93, 1.07), room: 0.08 });
      at += 0.27 + 0.045 * i;
    }
    if (wet) this.act('splash', s, { gain: 0.3 * weight * Math.min(1.4 * s.weather.wetness, 1), room: 0.08 });
    this.act('jingle', s, { gain: 0.075 * weight, delay: 0.03 });
    this.act('jingle', s, { gain: 0.04, delay: at, rate: 1.1 });
    this.act('collapse', s, { gain: 0.15, delay: 0.55, dir: [0.1, 0.45, -0.88], room: 0.1 });
    // It is over. Everything the lungs held for four minutes leaves at once.
    this.in(at + 0.7, () => graph.send({ type: 'exhale', strength: 3 }));
  }

  /** The flash is now. The sound sets out now as well and arrives when it arrives. */
  private lightning(at: Vec3, energy: number, s: GameState): void {
    const ear = s.camera.pos;
    const { cloudBase } = s.weather;
    // At or below the cloud base it is a strike: the channel runs from up in the cloud to the ground.
    const strikes = at[1] <= cloudBase + 1;
    const ground = this.senses.groundAt?.(at[0], at[2]) ?? clamp(cloudBase - 1300, 700, 3200);
    const foot = strikes ? Math.min(ground, cloudBase - 150) : at[1];
    const strike = {
      east: at[0] - ear[0],
      up: foot - ear[1],
      south: at[2] - ear[2],
      height: strikes ? cloudBase + 600 - foot : 0,
      energy,
      valley: this.senses.spaces.valley,
      seed: 1 + Math.floor(Math.random() * 1e6),
    };
    if (Math.hypot(strike.east, strike.up, strike.south) > 24000) return;
    this.graph.thunder(strike, this.senses.hush, (nearest) => {
      const scare = 1 - smoothstep(150, 1800, nearest);
      this.senses.startle(0.55 * scare);
      if (scare > 0.35) this.graph.send({ type: 'gasp' });
      this.graph.toMaster({ type: 'duck', depth: 7 * scare, hold: 0.25, release: 1.6 });
    });
  }

  private crash(speed: number, s: GameState): void {
    const { graph } = this;
    graph.stopAll();
    this.later = [];
    this.opening = [];
    const force = clamp(0.55 + speed / 90, 0.6, 1.1);
    if (s.camera.mode === 'cinematic' && v3.length(v3.sub(s.pos, s.camera.pos)) > 30) {
      // Somebody else's ears: no blackout, only a dull blow somewhere over there.
      this.act('crash', s, { gain: 1.3 * force, room: 0.4 });
      return;
    }
    // The world is gone in a few milliseconds and comes back through cotton wool.
    graph.toMaster({ type: 'blackout', hold: 1.5, recover: 7 });
    graph.play('crash', { gain: 0.78 * force });
    graph.play('ringing', { gain: 0.022 * force, delay: 0.12 });
  }

  /** Clears everything for a new flight. */
  reset(): void {
    const { graph } = this;
    graph.stopAll();
    this.later = [];
    this.opening = [];
    graph.send({ type: 'reset' });
    graph.toMaster({ type: 'reset' });
    this.nextFidget = this.clock + 2;
  }

  /** Waiting on the edge nobody stands still. */
  private fidget(s: GameState): void {
    if (s.phase !== 'title' && s.phase !== 'countdown' && s.phase !== 'landed') return;
    if (this.clock < this.nextFidget || s.paused) return;
    this.nextFidget = this.clock + pick(3.5, 9.5);
    const { graph } = this;
    const roll = Math.random();
    const grass = s.phase === 'landed';
    if (roll < 0.45) graph.play(between(['rustle0', 'rustle1']), { gain: pick(0.018, 0.045), rate: pick(0.9, 1.1), bus: 'body' });
    else if (roll < 0.8) {
      const name = grass ? between(['swish0', 'swish1'] as const) : between(['step0', 'step1', 'step2'] as const);
      graph.play(name, { gain: pick(0.03, 0.075), dir: [pick(-0.4, 0.4), -0.88, 0.3], rate: pick(0.92, 1.1), room: 0.12 });
    } else graph.play(between(['creak0', 'creak2']), { gain: pick(0.012, 0.028), rate: pick(0.9, 1.15), bus: 'body' });
  }

  /** Under the canopy every change of load works in the webbing. */
  private harness(s: GameState): void {
    if (s.phase !== 'canopy' && s.phase !== 'deploy') return;
    const change = Math.abs(s.gLoad - this.lastLoad);
    this.lastLoad += (s.gLoad - this.lastLoad) * 0.05;
    const work = change + 0.5 * Math.abs(s.controls.roll) + 0.4 * v3.length(s.angVel);
    if (this.clock < this.nextCreak || s.canopy < 0.6) return;
    this.nextCreak = this.clock + pick(0.7, 5) / (0.6 + 2 * work);
    this.graph.play(between(['creak0', 'creak1', 'creak2', 'creak3']), {
      gain: clamp(0.012 + 0.05 * work, 0, 0.07) * pick(0.5, 1),
      dir: [pick(-0.7, 0.7), 0.6, 0.1],
      rate: pick(0.82, 1.2),
    });
  }
}
