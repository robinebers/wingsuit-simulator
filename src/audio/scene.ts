import { clamp, smoothstep, v3 } from '../engine/math';
import type { GameState, Vec3 } from '../game/state';
import type { SoundName } from './bank/sounds';
import { SPEED_OF_SOUND, windLevel } from './dsp/util';
import type { Graph, Spot } from './graph';
import { P, RIDGE_VOICES, WATER_FIELDS, WATER_VOICES } from './params';
import { CABLEWAYS, CHURCHES, FALLS, GLACIERS, HERDS, RIVERS, nearestOnLine, type Fall, type ListenerWorld } from './places';
import type { HeadDir, Senses } from './sense';

const FALL_VOICES = WATER_VOICES - 1;
const pick = (lo: number, hi: number): number => lo + (hi - lo) * Math.random();
const oneOf = <T>(list: readonly T[]): T => list[Math.floor(Math.random() * list.length)];


/** A cow: grazes for a few bites, lifts its head, walks on. Every move of the head swings the bell. */
interface Cow {
  spot: Spot;
  offset: Vec3;
  bell: SoundName;
  rate: number;
  next: number;
  bites: number;
}

/** Everything that sounds in the landscape, each at its real place. */
export class Scene {
  private falls: Fall[] = FALLS;
  private rivers = RIVERS;
  private churches = CHURCHES;
  private herds = HERDS;
  /** Which fall each water voice plays, and since when it may change again. */
  private readonly voice: (Fall | null)[] = Array(FALL_VOICES).fill(null);
  private readonly voiceFree: number[] = Array(FALL_VOICES).fill(0);
  private readonly cows: Cow[] = [];
  private readonly church: Spot;
  private readonly peal = [
    { bell: 'church0', every: 2.36, next: 0, gain: 1 },
    { bell: 'church1', every: 1.98, next: 0, gain: 0.8 },
    { bell: 'church2', every: 1.72, next: 0, gain: 0.7 },
  ] as const satisfies { bell: SoundName; every: number; next: number; gain: number }[];
  private readonly pealNext = [0, 0, 0];
  private pealUntil = 0;
  private pealAgain = 0;
  private readonly cabin: Spot;
  private cabinOn = false;
  private cabinSound: AudioBufferSourceNode | null = null;
  private riverHeard = -10;
  private nextBird = 0;
  private nextIce = 0;
  private clock = 0;

  constructor(
    private readonly graph: Graph,
    private readonly senses: Senses,
  ) {
    for (let i = 0; i < 6; i++) {
      this.cows.push({
        spot: graph.spot(),
        offset: [Math.cos(i * 2.4) * (9 + 7 * i), 0, Math.sin(i * 2.4) * (9 + 7 * i)],
        bell: `cow${i}` as SoundName,
        rate: pick(0.97, 1.03),
        next: pick(0, 3),
        bites: 0,
      });
    }
    this.church = graph.spot();
    this.cabin = graph.spot();
    this.reset();
  }

  setWorld(w: ListenerWorld): void {
    if (w.falls?.length) this.falls = w.falls;
    if (w.rivers?.length) this.rivers = w.rivers;
    if (w.churches?.length) this.churches = w.churches;
    if (w.herds?.length) this.herds = w.herds;
  }

  /** Starts fresh with a new flight. */
  reset(): void {
    this.nextBird = this.clock + 1.2;
    this.nextIce = this.clock + pick(5, 11);
    this.pealUntil = 0;
    this.pealAgain = 0;
  }

  update(s: GameState, dt: number): void {
    this.clock += dt;
    const ear = s.camera.pos;
    this.water(ear);
    this.ridge(s);
    this.cattle(ear, s);
    this.bells(ear, s);
    this.cableway(ear, s);
    this.birds(ear, s);
    this.ice(ear, s);
  }

  /** Air eats treble, fog and falling snow eat much more: what is left after `d` metres, as a low-pass in Hz. */
  private cut(d: number): number {
    const { hush } = this.senses;
    return clamp((21000 * (1 - 0.35 * hush)) / (1 + (d * (1 + 2.4 * hush)) / 95), 260, 18000);
  }

  /** How much quieter the weather makes a place `d` metres away. */
  private dim(d: number): number {
    return 1 - 0.6 * this.senses.hush * smoothstep(20, 500, d);
  }

  /** Direction in the head frame and distance to a place. */
  private bearing(ear: Vec3, at: Vec3): { dir: HeadDir; d: number } {
    const to = v3.sub(at, ear);
    const d = Math.max(v3.length(to), 1);
    return { dir: this.senses.head(v3.scale(to, 1 / d)), d };
  }

  // ---- Water -------------------------------------------------------------------------------------------------------

  /** A tall fall is a line of sound: close by, only the nearest part counts, far away all of it. */
  private fallLevel(f: Fall, ear: Vec3): { level: number; d: number } {
    const line: Vec3 = [0, 0, 0];
    const d = nearestOnLine([f.lip as Vec3, f.foot as Vec3], ear, line);
    // Survey flows miss snow melt. A named fall that everybody hears in reality must not be a trickle here.
    const flow = Math.max(f.flow, f.name ? 0.03 + f.drop / 1500 : 0);
    const power = Math.sqrt(flow * f.drop);
    return { level: power / Math.sqrt((18 + d) * (18 + d + (d * d) / (60 + f.drop))), d };
  }

  private water(ear: Vec3): void {
    const { voice, voiceFree, graph, clock } = this;
    const v = this.senses.values;
    // At full speed nobody hears a river. What the wind covers does not need to be computed.
    const covered = 0.05 * windLevel(v[P.speed]);
    // The strongest falls get the voices. A voice only changes hands in silence.
    const heard: { f: Fall; level: number }[] = [];
    for (const f of this.falls) {
      if (Math.abs(f.foot[0] - ear[0]) > 1700 || Math.abs(f.foot[2] - ear[2]) > 1700) continue;
      const { level } = this.fallLevel(f, ear);
      if (level > Math.max(0.0035, 10 * covered)) heard.push({ f, level });
    }
    heard.sort((a, b) => b.level - a.level);
    const top = heard.slice(0, FALL_VOICES).map((h) => h.f);
    for (let i = 0; i < FALL_VOICES; i++) {
      const current = voice[i];
      if (current && !top.includes(current) && clock > voiceFree[i]) {
        const own = heard.find((h) => h.f === current)?.level ?? 0;
        const weakest = heard[Math.min(FALL_VOICES, heard.length) - 1]?.level ?? 0;
        if (own < 0.8 * weakest || own === 0) {
          voice[i] = null;
          voiceFree[i] = clock + 1.2;
        }
      }
      if (!voice[i] && clock > voiceFree[i]) {
        const next = top.find((f) => !voice.includes(f));
        if (next) {
          voice[i] = next;
          voiceFree[i] = clock + 2.5;
        }
      }
      const at = P.water + i * WATER_FIELDS;
      const f = voice[i];
      const spot = graph.water[i];
      if (!f) {
        v[at] = v[at + 1] = v[at + 2] = 0;
        // Its last echo has faded before the voice can be given away.
        if (clock > voiceFree[i] - 0.4) spot.active(false);
        continue;
      }
      spot.active(true);
      const { level, d } = this.fallLevel(f, ear);
      const foot = this.bearing(ear, f.foot as Vec3);
      const loud = clamp(level * 0.105, 0, 0.3) * this.dim(d);
      // The impact pool rumbles, the veil hisses. Height adds weight, distance leaves only the weight.
      v[at] = loud * (0.45 + 0.9 * smoothstep(30, 280, f.drop)) * (0.6 + 0.4 * clamp(120 / foot.d, 0, 1));
      v[at + 1] = loud * 0.9;
      v[at + 2] = loud * (0.5 + 0.8 * clamp(90 / d, 0, 1));
      v[at + 3] = this.cut(d);
      const near: Vec3 = [0, 0, 0];
      nearestOnLine([f.lip as Vec3, f.foot as Vec3], ear, near);
      const mix = this.bearing(ear, v3.lerp(near, f.foot as Vec3, 0.35));
      spot.aim(mix.dir, 1, 18000, 0.16);
    }

    // The river: always the nearest stretch of it.
    const at = P.water + FALL_VOICES * WATER_FIELDS;
    const spot = graph.water[FALL_VOICES];
    let best = Infinity;
    const place: Vec3 = [0, 0, 0];
    const here: Vec3 = [0, 0, 0];
    for (const line of this.rivers) {
      const d = nearestOnLine(line, ear, here);
      if (d < best) {
        best = d;
        place[0] = here[0];
        place[1] = here[1];
        place[2] = here[2];
      }
    }
    const loud = (0.6 / (14 + best) ** 0.92) * this.dim(best);
    const on = best < 1300 && loud > covered;
    if (on) this.riverHeard = clock;
    spot.active(clock - this.riverHeard < 1);
    v[at] = on ? loud * 0.7 : 0;
    v[at + 1] = on ? loud * 1.25 : 0;
    v[at + 2] = on ? loud * (0.35 + 0.5 * clamp(60 / best, 0, 1)) : 0;
    v[at + 3] = this.cut(best);
    if (on) spot.aim(this.bearing(ear, place).dir, 1, 18000, 0.1);
  }

  /** Air pouring over the edges left and right of the exit point. */
  private ridge(s: GameState): void {
    const { senses, graph } = this;
    const { exit, values } = senses;
    const away = v3.length(v3.sub(s.camera.pos, exit));
    const level = s.phase === 'title' || s.phase === 'countdown' || s.phase === 'exit' ? 1 - smoothstep(12, 130, away) : 0;
    for (let i = 0; i < RIDGE_VOICES; i++) {
      values[P.ridge + i] = level;
      graph.ridge[i].active(level > 0);
      if (level > 0) {
        const at: Vec3 = [exit[0] + (i ? 16 : -13), exit[1] + (i ? 4 : 1), exit[2] + (i ? 7 : -9)];
        graph.ridge[i].aim(this.bearing(s.camera.pos, at).dir, 1, 14000, 0.12);
      }
    }
  }

  // ---- Animals -----------------------------------------------------------------------------------------------------

  private cattle(ear: Vec3, s: GameState): void {
    let near = Infinity;
    let herd: Vec3 | null = null;
    for (const h of this.herds) {
      const d = v3.length(v3.sub(h, ear));
      if (d < near) {
        near = d;
        herd = h;
      }
    }
    if (!herd || near > 950 || s.airspeed > 30) return;
    for (const cow of this.cows) {
      const at = v3.add(herd, cow.offset);
      const { dir, d } = this.bearing(ear, at);
      cow.spot.aim(dir, clamp(3.4 / (8 + d), 0, 0.22) * this.dim(d), this.cut(d), 0.35);
      if (this.clock < cow.next) continue;
      if (cow.bites <= 0) {
        cow.bites = Math.floor(pick(2, 9));
        cow.next = this.clock + pick(0.8, 5.5);
        continue;
      }
      cow.bites--;
      cow.next = this.clock + pick(0.24, 0.85);
      this.graph.strike(cow.spot, cow.bell, pick(0.25, 1) ** 1.5, cow.rate * pick(0.997, 1.003));
    }
  }

  /** The bells ring in the morning, and whoever comes home by parachute hears them first. */
  private bells(ear: Vec3, s: GameState): void {
    let tower: Vec3 | null = null;
    let near = 4200;
    for (const c of this.churches) {
      const d = v3.length(v3.sub(c, ear));
      if (d < near) {
        near = d;
        tower = c;
      }
    }
    const listening = s.phase === 'canopy' || s.phase === 'landed';
    if (!tower || !listening) {
      this.pealUntil = 0;
      return;
    }
    const { clock, pealNext } = this;
    if (this.pealUntil === 0 && clock > this.pealAgain) {
      this.pealUntil = clock + 95;
      this.pealAgain = this.pealUntil + 70;
      pealNext[0] = clock + 5;
      pealNext[1] = clock + 11;
      pealNext[2] = clock + 16;
    }
    const { dir, d } = this.bearing(ear, tower);
    this.church.aim(dir, clamp(62 / (120 + d), 0, 0.3) * this.dim(d), this.cut(d * 0.62), 0.7);
    this.peal.forEach((b, i) => {
      if (clock < pealNext[i] || pealNext[i] > this.pealUntil - (2 - i) * 4) return;
      pealNext[i] = clock + b.every * pick(0.985, 1.015);
      // Swinging bells hit a little differently every time. Flying past shifts their pitch.
      const closing = v3.dot(s.camera.vel, v3.scale(v3.sub(tower, ear), 1 / d));
      this.graph.strike(this.church, b.bell, b.gain * pick(0.72, 1), 1 + closing / SPEED_OF_SOUND);
    });
    if (clock > this.pealUntil) this.pealUntil = 0;
  }

  private birds(ear: Vec3, s: GameState): void {
    if (this.clock < this.nextBird) return;
    const high = s.pos[1] > 2300;
    const still = s.phase === 'title' || s.phase === 'countdown' || s.phase === 'canopy' || s.phase === 'landed';
    this.nextBird = this.clock + (high ? pick(2.2, 8.5) : pick(1.8, 6.5));
    // Nobody sings in the rain, and nobody plays in a gale.
    const mood = (1 - 1.6 * s.weather.precipHere) * (1 - 0.8 * s.weather.storm) * (1 - smoothstep(11, 19, v3.length(s.wind)));
    if (!still || Math.random() > mood) return;
    const angle = pick(0, 2 * Math.PI);
    if (high) {
      // Choughs play in the updraught around the summit.
      const d = pick(14, 75);
      const at = v3.add(ear, [Math.cos(angle) * d, pick(-14, 22), Math.sin(angle) * d]);
      const { dir } = this.bearing(ear, at);
      const calls = Math.random() < 0.35 ? 2 : 1;
      for (let i = 0; i < calls; i++) {
        this.graph.play(oneOf(['chough0', 'chough1', 'chough2', 'chough3']), {
          bus: 'world',
          dir,
          delay: i * pick(0.32, 0.6),
          gain: 1.1 / (14 + d),
          rate: pick(0.94, 1.06),
          cut: this.cut(d),
          room: 0.5,
        });
      }
    } else if (s.agl < 420 && s.pos[1] < 1900) {
      const d = pick(45, 190) + s.agl * 0.6;
      const at = v3.add(ear, [Math.cos(angle) * d, 12 - s.agl, Math.sin(angle) * d]);
      const { dir, d: range } = this.bearing(ear, at);
      this.graph.play(oneOf(['song0', 'song1', 'song2']), {
        bus: 'world',
        dir,
        gain: 1.3 / (22 + range),
        rate: pick(0.95, 1.05),
        cut: this.cut(range),
        room: 0.45,
      });
    }
  }

  // ---- Mountain ----------------------------------------------------------------------------------------------------

  private ice(ear: Vec3, s: GameState): void {
    if (this.clock < this.nextIce) return;
    // New snow has not settled yet.
    this.nextIce = this.clock + pick(13, 34) / (1 + 0.8 * s.weather.freshSnow);
    if (s.pos[1] < 1500 || s.phase === 'loading' || s.phase === 'crashed') return;
    const near = GLACIERS.map((g) => ({ g, d: v3.length(v3.sub(g, ear)) })).sort((a, b) => a.d - b.d);
    const { g, d } = oneOf(near.slice(0, 3));
    if (d > 6000) return;
    const { dir } = this.bearing(ear, g);
    const big = Math.random() < 0.3 + 0.35 * s.weather.freshSnow;
    this.graph.play(big ? 'avalanche' : oneOf(['ice0', 'ice1']), {
      bus: 'world',
      dir,
      // Sound needs its time to get here, like thunder.
      delay: Math.min(d / SPEED_OF_SOUND, 4),
      gain: (big ? 75 : 95) / (400 + d),
      rate: pick(0.88, 1.08),
      cut: this.cut(d * 0.8),
      room: 0.9,
    });
  }

  /** The nearest cabin on its way: motor hum in the rope and the clatter of the pylons. */
  private cableway(ear: Vec3, s: GameState): void {
    let near = 700;
    let cabin: Vec3 | null = null;
    for (const [a, b] of CABLEWAYS) {
      const length = v3.length(v3.sub(b, a));
      // Up and down again at 9 m/s, with the clock everybody shares.
      const along = Math.abs((((s.time * 9) / length + 0.3) % 2) - 1);
      const at = v3.lerp(a, b, along);
      const d = v3.length(v3.sub(at, ear));
      if (d < near) {
        near = d;
        cabin = at;
      }
    }
    if (!!cabin !== this.cabinOn) {
      this.cabinOn = !!cabin;
      if (cabin) this.cabinSound = this.graph.loop(this.cabin, 'cabin');
      else {
        this.cabinSound?.stop(this.graph.ctx.currentTime + 0.5);
        this.cabinSound = null;
      }
    }
    if (cabin) {
      const { dir, d } = this.bearing(ear, cabin);
      this.cabin.aim(dir, clamp(2.6 / (14 + d), 0, 0.16) * (1 - smoothstep(450, 700, d)), this.cut(d), 0.2);
    } else this.cabin.aim([0, 0, 1], 0, 4000, 0);
  }
}
