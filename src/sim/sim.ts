import type { ExitFile, ExitPoint, ExitView, LandingZone } from '../game/exits';
import { createGameState, sunDirection, type GameEvent, type GameState, type Phase, type Quat, type TrickName, type Vec3 } from '../game/state';
import { Air, G, type Place, type WindField } from './air';
import { Arcade } from './arcade';
import { Autopilot, type FlightLine } from './autopilot';
import { CameraRig, type Subject } from './camera';
import { canopyAxes, createCanopy, stepCanopy, type CanopyState } from './canopy';
import { clamp, damp, DEG, lerp, qbasis, qcopy, qeuler, qmul, qrot, qrotInv, qslerp, rng, saturate, smoothstep, vcopy, vdot, vlen, vlerp, vset } from './math';
import { idleInput, Pilot, type InputFrame } from './pilot';
import { createSuit, resetSuit, stepSuit, type ExitHelp, type SuitState } from './wingsuit';
import { followCourse, joinCourse, MIDDLE, resetCourse } from './course';
import { createHit, SURFACE, type HitKind, type SimWorld } from './world';

/** Length of a physics step. Everything that matters happens in these steps, frames only blend between them. */
export const STEP = 1 / 240;
/** Pelvis (the pilot's root) above the soles. */
const HIPS = 0.98;
/** Push off the rock: outwards and up, m/s. */
const PUSH = 3.2, HOP = 1.1;
/** Closer than this, metres, a surface that rushes past counts as a near miss. */
const NEAR = 16;
/** Exits above this have no tree or house within a kilometre or so, and their title can do without. */
const BARE = 2400;
/** Body half-extents for contact: across the arms, belly to back, head to feet. */
const REACH: Vec3 = [0.85, 0.2, 0.95];

export interface InputSource {
  poll(dt: number): InputFrame;
  dispose?(): void;
}
export interface SimOptions {
  exits?: ExitFile;
  lines?: readonly FlightLine[];
  /** The shared wind on the engine's rasters. Without it the same field runs on the sim's own terrain. */
  wind?: WindField;
  /** Trees and houses that `world` still gets, and whatever else a flight needs. Until then the title is there, but nobody jumps. */
  obstacles?: Promise<unknown>;
  /** People fly with the wings of arcade.ts. Scripted flights never do. */
  arcade?: boolean;
}

/** Blended between two steps for every frame. */
interface Snapshot {
  pos: Vec3;
  quat: Quat;
  vel: Vec3;
  omega: Vec3;
  airspeed: number;
}
const snapshot = (): Snapshot => ({ pos: [0, 0, 0], quat: [0, 0, 0, 1], vel: [0, 0, 0], omega: [0, 0, 0], airspeed: 0 });

const from: Vec3 = [0, 0, 0], v1: Vec3 = [0, 0, 0], v2: Vec3 = [0, 0, 0], v3: Vec3 = [0, 0, 0];

export class Sim {
  readonly state: GameState;
  readonly exits: (ExitPoint & { elevation: number })[];
  readonly landings: readonly LandingZone[];
  readonly rig: CameraRig;
  readonly pilot = new Pilot();
  readonly suit: SuitState = createSuit();
  canopy: CanopyState = createCanopy();
  readonly air: Air;
  readonly world: SimWorld;
  /** See SimOptions. */
  readonly obstacles?: Promise<unknown>;
  /** Up / down on the title. */
  onWeather?: (step: -1 | 1) => void;
  /** M. Without a handler the sim flips state.muted itself. */
  onMute?: () => void;

  private arcade: Arcade | null = null;
  private input: InputSource;
  private frame: InputFrame = idleInput();
  private auto: Autopilot | null = null;
  private lines: readonly FlightLine[];
  private exit: ExitPoint;
  private now = snapshot();
  private last = snapshot();
  /** Simulated time carried over to the next step, and the slow-motion factor of the step in progress. */
  private carry = 0;
  private slow = 1;
  /** Real seconds since the push-off, for the slow-motion moment. */
  private sinceJump = 99;
  private clock = 0;
  private steps = 0;
  private help: ExitHelp = { time: -1 };
  private place: { agl: number; near: number; dir: Vec3; cloud: number } = { agl: 0, near: 250, dir: [0, -1, 0], cloud: 0 };
  private hit = createHit();
  /** Metres the pilot can still move before anything could be touched. */
  private clear = 0;
  private acc: Vec3 = [0, 0, 0];
  private oldVel: Vec3 = [0, 0, 0];
  private subject: Subject;
  private prone = 0;
  private turn = 0;
  private pass = { min: 99, dir: [0, -1, 0] as Vec3, rest: 0 };
  private pressurized = false;
  private wasInCloud = false;
  private still = 0;
  private slideStart = 0;
  /** What ended the flight, for tests and messages. */
  touched: HitKind = 'none';
  private seed = 1;
  /** `obstacles` are there, and what the player asked for before that. */
  private complete: boolean;
  private wishes: (() => void)[] = [];
  private chosen = '';

  constructor(world: SimWorld, input: InputSource, options: SimOptions = {}) {
    this.world = world;
    this.input = input;
    this.state = createGameState();
    this.lines = options.lines ?? [];
    const file = options.exits ?? fallbackExits(world);
    this.exits = file.exits.map((e) => ({ ...e, elevation: Math.round(world.stand(e.x, e.z)) }));
    this.landings = file.landings;
    this.exit = file.exits.find((e) => e.id === file.start) ?? file.exits[0];
    this.air = new Air(world);
    if (options.wind) this.air.field = options.wind;
    this.rig = new CameraRig(world);
    this.subject = {
      phase: 'title', phaseTime: 0, pos: this.suit.pos, vel: this.suit.vel, quat: this.suit.quat, acc: this.acc, heading: 0, gamma: 0, bank: 0,
      turn: 0, airspeed: 0, q: 0, stall: 0, turbulence: 0, near: 250, canopy: 0, prone: 0, rush: 0, lookYaw: 0, lookPitch: 0, exitHeading: 0, views: VIEWS,
      ahead: (t, out) => this.ahead(t, out),
    };
    if (options.arcade) this.arcade = new Arcade((e) => this.emit(e));
    this.reset();
    this.obstacles = options.obstacles;
    this.complete = !this.obstacles;
    void this.obstacles?.finally(() => (this.complete = true));
  }

  // Outside controls ----------------------------------------------------------------------------------------------------
  get exitIndex(): number {
    return this.exits.findIndex((e) => e.id === (this.chosen || this.exit.id));
  }
  set exitIndex(i: number) {
    const n = this.exits.length;
    const e = this.exits[((i % n) + n) % n];
    this.cancel();
    this.chosen = e.id;
    if (e.y > BARE) this.reset(e.id);
    else this.whenComplete(() => this.reset(e.id));
  }
  get muted(): boolean {
    return this.state.muted;
  }
  set muted(v: boolean) {
    this.state.muted = v;
  }
  get autopilots(): readonly { name: string; title: string; exit: string }[] {
    return this.lines;
  }

  /** At once, or in the first frame in which `obstacles` are there. */
  private whenComplete(wish: () => void): void {
    if (this.complete) wish();
    else this.wishes.push(wish);
  }

  private cancel(): void {
    this.wishes.length = 0;
    this.chosen = '';
  }

  /** Back to the ledge, on the title. */
  reset(exitId?: string): void {
    this.toLedge(exitId);
    this.setPhase('title');
  }
  /** Back to the ledge and straight into the countdown. */
  restart(exitId?: string): void {
    this.whenComplete(() => {
      this.toLedge(exitId);
      this.setPhase('countdown');
    });
  }
  start(): void {
    this.whenComplete(() => {
      if (this.state.phase === 'title' || this.state.phase === 'loading') this.setPhase('countdown');
    });
  }
  /** Flies a scripted line by name with the real physics, from its own exit. '' gives the controls back. */
  playAutopilot(name: string): boolean {
    if (!name) {
      this.cancel();
      if (this.auto && this.state.phase === 'flight') joinCourse(this.state.course, this.suit.pos);
      this.auto = null;
      this.state.autopilot = '';
      return true;
    }
    const line = this.lines.find((l) => l.name === name || l.alias?.includes(name));
    if (!line) return false;
    this.whenComplete(() => {
      this.toLedge(line.exit);
      this.auto = new Autopilot(line, this.world, this.landings);
      this.state.autopilot = line.name;
      this.setPhase('countdown');
    });
    return true;
  }
  /** Puts the pilot into flight anywhere: for tests, tools and practice. Speed in m/s, angles in degrees. */
  spawn(at: { x: number; y: number; z: number; heading?: number; speed?: number; dive?: number }): void {
    const s = this.suit, h = (at.heading ?? 0) * DEG, g = -(at.dive ?? 18) * DEG, v = at.speed ?? 52;
    this.toLedge();
    vset(s.pos, at.x, at.y, at.z);
    vset(s.vel, Math.sin(h) * Math.cos(g) * v, Math.sin(g) * v, -Math.cos(h) * Math.cos(g) * v);
    qeuler(s.quat, h, g + 6 * DEG, 0);
    s.heading = h;
    s.gamma = s.gammaSlow = g;
    s.airspeed = v;
    s.pressure = 1;
    this.prone = 1;
    this.pressurized = true;
    this.keep();
    this.keep();
    this.look();
    this.setPhase('flight');
    this.rig.cut();
  }
  throwCanopy(): void {
    const p = this.state.phase;
    if (p !== 'flight' && !(p === 'exit' && this.state.phaseTime > 1.5)) return;
    if (this.arcade && !this.auto) {
      this.arcade.bank();
      // No opening from arcade speeds: nobody's arms or lines would take it.
      const v = vlen(this.suit.vel);
      if (v > CALM) for (let i = 0; i < 3; i++) this.suit.vel[i] *= CALM / v;
    }
    const c = (this.canopy = createCanopy());
    qrot(c.up, this.suit.quat, vset(v1, 0, 1, 0));
    c.heading = this.suit.heading;
    c.bank = this.suit.bank * 0.5;
    // Throwing in a turn or with one shoulder low opens off heading.
    const r = rng(this.seed + this.steps)();
    c.side = r < 0.5 ? -1 : 1;
    c.turn = this.turn * 0.6 + (r - 0.5) * 0.5;
    this.pilot.reset();
    this.setPhase('deploy');
    this.emit({ type: 'deploy' });
  }
  /** Fast-forwards without anybody watching: for tools that want to look at minute two. */
  skip(seconds: number): void {
    for (let t = 0; t < seconds; t += 1 / 60) {
      this.update(1 / 60);
      this.state.events.length = 0;
    }
    this.state.camera.cut = true;
  }
  dispose(): void {
    this.input.dispose?.();
  }

  private emit(e: GameEvent): void {
    this.state.events.push(e);
  }
  private setPhase(p: Phase): void {
    this.state.phase = p;
    this.state.phaseTime = 0;
    this.still = 0;
    if (p === 'title' || p === 'countdown') this.rig.cut();
  }

  private toLedge(exitId?: string): void {
    const e = (this.exit = this.exits.find((x) => x.id === exitId) ?? this.exit), s = this.suit, st = this.state;
    this.cancel();
    resetSuit(s);
    vset(s.pos, e.x, this.world.stand(e.x, e.z) + HIPS, e.z);
    s.heading = e.heading * DEG;
    qeuler(s.quat, s.heading, 0, 0);
    this.canopy = createCanopy();
    this.pilot.reset();
    this.arcade?.reset();
    resetCourse(this.state.course, this.arcade ? this.exit.id : '');
    this.auto = null;
    this.help.time = -1;
    this.carry = 0;
    this.slow = 1;
    this.sinceJump = 99;
    this.seed++;
    this.prone = this.turn = 0;
    this.pressurized = false;
    this.pass.min = 99;
    this.urgent = 0;
    this.place.near = this.clear = 0;
    vset(this.oldVel, 0, 0, 0);
    vset(this.acc, 0, 0, 0);
    Object.assign(st, { pressure: 0, canopy: 0, canopyDamage: 0, stall: 0, sliding: false, autopilot: '', exitId: e.id, paused: false, timeScale: 1 });
    Object.assign(st.stats, { airtime: 0, distance: 0, verticalDrop: 0, maxSpeed: 0, minProximity: 250 });
    this.subject.exitHeading = s.heading;
    this.subject.views = e.views?.length ? e.views : VIEWS;
    this.keep();
    this.keep();
    this.look();
    this.rig.cut();
    this.emit({ type: 'reset' });
  }

  // Frame ---------------------------------------------------------------------------------------------------------------
  /** Advances by `realDt` seconds of real time. Events and camera.cut are cleared by the caller after each frame. */
  update(realDt: number): void {
    const st = this.state, dt = clamp(realDt, 0, 0.1);
    const f = (this.frame = this.input.poll(dt));
    if (this.complete) for (const wish of this.wishes.splice(0)) wish();
    this.buttons(f);
    st.dt = dt;
    st.time += dt;
    if (!st.paused) {
      this.pilot.look(f, this.course());
      vset(this.air.sun as Vec3, 0, 0, 0);
      vcopy(this.air.sun as Vec3, sunDirection(st.sunAzimuth, st.sunElevation));
      this.place.cloud += (st.inCloud - this.place.cloud) * damp(4, dt);
      // Fixed steps. Each step takes STEP simulated seconds and STEP / slow real ones.
      let left = dt;
      for (let i = 0; i < 64; i++) {
        const need = (STEP - this.carry) / this.slow;
        if (need > left) {
          this.carry += left * this.slow;
          break;
        }
        left -= need;
        this.carry = 0;
        this.step();
        this.sinceJump += STEP / this.slow;
        this.slow = pushOffTime(this.sinceJump);
      }
      this.clouds();
    }
    this.write();
  }

  private buttons(f: Readonly<InputFrame>): void {
    const st = this.state, p = st.phase;
    if (f.mute) {
      if (this.onMute) this.onMute();
      else st.muted = !st.muted;
    }
    if (f.zoom) this.rig.zoomBy(f.zoom);
    if (f.title && (st.paused || p === 'landed' || (p === 'crashed' && st.phaseTime >= 0.8))) return this.reset();
    if (f.pause && p !== 'title' && p !== 'crashed') st.paused = !st.paused;
    else if (f.resume) st.paused = false;
    if (f.camera && p !== 'title' && p !== 'crashed') {
      const m = this.rig.mode;
      this.rig.mode = m === 'chase' ? 'helmet' : m === 'helmet' ? 'cinematic' : 'chase';
      this.rig.cut();
      this.emit({ type: 'cameraMode', value: this.rig.mode });
    }
    if (p === 'crashed') {
      if (st.phaseTime >= 0.8 && (f.restart || f.start)) this.restart();
      return;
    }
    if (f.restart && p !== 'title' && p !== 'loading') return this.restart();
    if (p === 'title') {
      if (f.exit) this.exitIndex = this.exitIndex + f.exit;
      if (f.weather) this.onWeather?.(f.weather > 0 ? 1 : -1);
    }
    if (f.start) {
      if (st.paused) st.paused = false;
      else if (p === 'title') this.start();
      else if (!this.arcade) this.throwCanopy();
    }
    if (f.chute && !st.paused) this.throwCanopy();
    if (f.trick && this.arcade && !this.auto && !st.paused && p === 'flight' && this.arcade.flow.on && this.arcade.roll(f.trick)) this.arcade.trick('roll', 150 + 350 * saturate(1 - this.place.near / 30), 0.4);
    // Any clear input takes the controls back from a scripted flight.
    if (this.auto && p === 'flight' && Math.abs(f.pitch) + Math.abs(f.roll) + f.tuck + f.spread + f.jet > 0.4) this.playAutopilot('');
  }

  // Step ----------------------------------------------------------------------------------------------------------------
  private keep(): void {
    const a = this.last, b = this.now, s = this.suit;
    vcopy(a.pos, b.pos);
    qcopy(a.quat, b.quat);
    vcopy(a.vel, b.vel);
    vcopy(a.omega, b.omega);
    a.airspeed = b.airspeed;
    vcopy(b.pos, s.pos);
    qcopy(b.quat, s.quat);
    vcopy(b.vel, s.vel);
    vcopy(b.omega, s.omega);
    b.airspeed = s.airspeed;
  }

  private step(): void {
    const st = this.state, s = this.suit, dt = STEP;
    this.clock += dt;
    st.course.clock += dt;
    st.phaseTime += dt;
    if (this.steps % 4 === 0) this.look();
    if (this.steps++ % 16 === 0 && st.phase === 'flight') this.judge();
    vcopy(this.oldVel, s.vel);

    switch (st.phase) {
      case 'title':
      case 'loading':
        break;
      case 'countdown': {
        const t = st.phaseTime, n = Math.floor(t / 1 + 1e-6), before = Math.floor((t - dt) / 1 + 1e-6);
        if (t <= dt * 1.5) this.emit({ type: 'countdown', value: 3 });
        else if (n !== before && n < 3) this.emit({ type: 'countdown', value: (3 - n) as 2 | 1 });
        if (t >= 3) this.jump();
        break;
      }
      case 'exit':
      case 'flight':
        this.fly(dt);
        break;
      case 'deploy':
      case 'canopy':
        this.hang(dt);
        break;
      case 'landed':
        this.runOut(dt);
        break;
      case 'crashed':
        break;
    }

    // Shared measurements.
    const a = this.acc, k = damp(30, dt);
    for (let i = 0; i < 3; i++) a[i] += ((s.vel[i] - this.oldVel[i]) / dt - a[i]) * k;
    const p = st.phase, upright = p === 'title' || p === 'countdown' || p === 'canopy' || p === 'deploy' || (p === 'landed' && st.canopy > 0);
    this.prone += ((upright ? 0 : 1) - this.prone) * damp(p === 'exit' ? 2.6 : 3, dt);
    const h2 = Math.max(s.vel[0] * s.vel[0] + s.vel[2] * s.vel[2], 9);
    this.turn += (clamp((a[2] * s.vel[0] - a[0] * s.vel[2]) / h2, -1.5, 1.5) - this.turn) * damp(6, dt);
    const c = this.subject;
    c.phase = p;
    c.phaseTime = st.phaseTime;
    c.heading = s.heading;
    c.gamma = p === 'title' || p === 'countdown' ? 0 : s.gamma;
    c.bank = s.bank;
    c.turn = this.turn;
    c.airspeed = s.airspeed;
    c.q = s.q;
    c.stall = s.stall;
    c.turbulence = st.turbulence;
    c.near = this.clear;
    c.canopy = st.canopy;
    c.prone = this.prone;
    c.lookYaw = st.controls.lookYaw;
    c.lookPitch = st.controls.lookPitch;
    c.rush = st.flow.rush;
    this.rig.step(c, dt);
    this.keep();
  }

  /** Ground, closest surface, air. 60 times a second: enough for feel and sound, and the same for every frame rate. */
  private look(): void {
    const s = this.suit, w = this.world, st = this.state, p = s.pos, h = this.hit, at = this.place;
    at.agl = p[1] - w.ground(p[0], p[2], p[1]);
    w.nearest(p[0], p[1], p[2], 250, h);
    at.near = this.clear = h.dist;
    if (h.dist > 1e-3 && h.kind !== 'none') vset(at.dir, (h.x - p[0]) / h.dist, (h.y - p[1]) / h.dist, (h.z - p[2]) / h.dist);
    st.proximityKind = h.kind;
    if (st.phase !== 'flight') return;
    if (!this.auto) this.arcade?.score(h.dist, vlen(s.vel), this.pilot.stick.tuck, STEP * 4);
    st.stats.minProximity = Math.min(st.stats.minProximity, h.dist);
    this.watch();

    // Near miss: the closest moment of a pass, raised when the surface starts to move away again.
    const n = this.pass;
    n.rest -= STEP * 4;
    const speed = vlen(s.vel);
    if (h.dist < NEAR && speed > 25) {
      if (h.dist < n.min) {
        n.min = h.dist;
        vcopy(n.dir, at.dir);
      }
    }
    if (n.min < NEAR && (h.dist > n.min * 1.18 + 0.7 || h.dist >= NEAR)) {
      if (n.rest <= 0 && speed > 25) {
        this.emit({ type: 'nearMiss', value: n.min, dir: [n.dir[0], n.dir[1], n.dir[2]] });
        if (!this.auto) this.arcade?.trick(passName(n.min, h.kind), Math.round((60 + 540 * Math.pow(1 - n.min / NEAR, 2)) / 10) * 10, 0.25 + 0.6 * (1 - n.min / NEAR));
        this.rig.kick(0.42 * Math.pow(1 - n.min / NEAR, 1.5) * smoothstep(25, 60, speed), n.dir);
        n.rest = 0.45;
      }
      // Wait for the surface to come closer again before the next one counts.
      n.min = h.dist < NEAR ? h.dist : 99;
    }
  }

  /** 0 .. 1.2 how long it has been a good idea to throw the parachute, seconds. */
  private urgent = 0;
  /**
   * Time to throw? Yes low over the valley floor, or when the flight ends within about nine seconds, straight on
   * or with half a turn. Not when the ground merely comes close, and not when it is too late anyway.
   */
  private judge(): void {
    const s = this.suit, p = s.pos, agl = this.place.agl, w = this.world;
    let now = false;
    if (agl > 60 && agl < 420) {
      const v = Math.hypot(s.vel[0], s.vel[2]), sink = clamp(-s.vel[1], v / 3, v / 2.45), h = this.course();
      let most = 0, room = 0;
      for (let k = -1; k <= 1; k++) {
        const c = Math.cos(h + k * 0.6), q = Math.sin(h + k * 0.6);
        let ends = 13;
        for (let t = 1.5; t < 12.5; t += 1.5) {
          const gap = p[1] - sink * (t + Math.abs(k) * 0.5) - w.ground(p[0] + q * v * t, p[2] - c * v * t, p[1]);
          room = Math.max(room, gap);
          if (gap < 15) {
            ends = t;
            break;
          }
        }
        most = Math.max(most, ends);
      }
      now = most < 9.1 || (agl < 240 && p[1] < 1300 && room < 260);
    }
    this.urgent = clamp(this.urgent + (now ? 1 : -1.5) * STEP * 16, 0, 1.2);
  }

  /** Looks two and a half seconds ahead along the path: how much more pull would just clear what is there? */
  private watch(): void {
    const s = this.suit, p = s.pos, v = s.vel, a = this.acc, w = this.world;
    let need = 0;
    if (this.place.near < vlen(v) * 2.6 + 10)
      for (let t = 0.35; t < 2.6; t += 0.32) {
        const h = 0.5 * t * t, x = p[0] + v[0] * t + a[0] * h, z = p[2] + v[2] * t + a[2] * h;
        const gap = p[1] + v[1] * t + a[1] * h - w.tops(x, z, p[1] + v[1] * t + a[1] * h + 3) - 1.6;
        if (gap < 0) need = Math.max(need, -gap / h / G);
      }
    this.pilot.danger = need;
  }

  private breathe(): void {
    const s = this.suit, st = this.state;
    // Nobody jumps into a gust: the start is a lull that fades while the pilot gets away from the wall.
    const t = st.stats.airtime;
    this.air.strength = lerp(0.2, 0.65, smoothstep(2, 9, t)) + 0.35 * smoothstep(9, 24, t);
    this.air.update(s.pos[0], s.pos[1], s.pos[2], this.place as Place, st.weather);
  }

  /** Heading over the ground, or of the body while there is hardly any motion. */
  private course(): number {
    const s = this.suit, v = s.vel, p = this.state.phase;
    if (p === 'canopy' || p === 'deploy') return this.canopy.heading;
    return Math.hypot(v[0], v[2]) > 9 ? Math.atan2(v[0], -v[2]) : s.heading;
  }

  private jump(): void {
    const s = this.suit;
    vset(s.vel, Math.sin(s.heading) * PUSH, HOP, -Math.cos(s.heading) * PUSH);
    s.gammaSlow = -0.6;
    this.help.time = 0;
    this.sinceJump = 0;
    this.pilot.reset();
    this.setPhase('exit');
    if (this.rig.mode !== 'helmet') this.rig.cut();
    this.emit({ type: 'jump' });
  }

  private fly(dt: number): void {
    const s = this.suit, st = this.state, help = this.help;
    if (help.time >= 0) {
      help.time += dt;
      if (help.time > 15) help.time = -1;
    }
    this.breathe();
    let cmd = this.pilot.fly(this.auto ? AUTO : this.frame, s, help, this.course(), this.turn, dt);
    if (this.auto) cmd = this.auto.fly(s, cmd, this.pilot.stick, help.time, this.clock, dt);
    const wings = this.auto || st.phase !== 'flight' || st.sliding ? null : this.arcade;
    if (wings) {
      cmd = wings.fly(s, this.pilot.stick, this.frame.spread, this.frame.jet, this.pilot.danger, dt, cmd);
      vcopy(from, s.pos);
    }
    stepSuit(s, cmd, this.air.wind, this.air.roll * (wings ? 0.35 : 1), this.place.agl, help, dt);
    wings?.steer(s, from, this.oldVel, dt);
    if (wings?.lit) {
      this.emit({ type: 'jet', value: wings.lit > 0 ? 1 : 0 });
      this.rig.kick(wings.lit > 0 ? 0.4 : 0.22, [0, 0, -1]);
    }
    if (wings) this.rings(from);
    st.pressure = s.pressure;

    const stats = st.stats, moved = vlen(s.vel) * dt;
    stats.airtime += dt;
    stats.distance += moved;
    stats.maxSpeed = Math.max(stats.maxSpeed, s.airspeed);
    stats.verticalDrop = Math.max(0, this.exit.y + HIPS - s.pos[1]);
    if (st.phase === 'exit') {
      if (!this.pressurized && s.pressure > 0.9) {
        this.pressurized = true;
        this.emit({ type: 'pressurized' });
      }
      if (st.phaseTime > 4 && this.pressurized) this.setPhase('flight');
    }
    this.clear -= moved;
    if (st.sliding) this.slide(dt);
    else if (this.clear < 1.05 && !(st.phase === 'exit' && st.phaseTime < 0.9)) this.touch();
    if (this.auto?.wantsCanopy(s, this.place.agl)) this.throwCanopy();
  }

  /** Something is within reach of the body: decide whether it touches, and what that means. */
  private touch(): void {
    const s = this.suit, w = this.world, h = this.hit, p = s.pos, st = this.state;
    w.nearest(p[0], p[1], p[2], 12, h);
    this.clear = h.dist;
    const d = Math.max(h.dist, 1e-4);
    vset(v1, (h.x - p[0]) / d, (h.y - p[1]) / d, (h.z - p[2]) / d);
    qrotInv(v2, s.quat, v1);
    const upright = this.prone < 0.5;
    const reach = upright
      ? Math.sqrt((0.35 * v2[0]) ** 2 + (HIPS * v2[1]) ** 2 + (0.35 * v2[2]) ** 2)
      : Math.sqrt((REACH[0] * v2[0]) ** 2 + (REACH[1] * v2[1]) ** 2 + (REACH[2] * v2[2]) ** 2);
    if (h.dist > reach) return;
    this.touched = h.kind;
    const speed = vlen(s.vel);
    if (h.kind === 'tree') {
      // Twigs whip past, the trunk side of the crown does not.
      if (w.crown(p[0], p[1], p[2]) <= 0) {
        this.rig.kick(0.5, v1);
        return;
      }
      if (st.canopy > 0.5 && speed < 17) return this.land(speed);
      return this.crash(speed);
    }
    if (h.kind === 'building' || h.kind === 'cable') return speed < (st.canopy > 0.5 ? 9 : 6) ? this.land(speed) : this.crash(speed);

    if (this.arcade?.flow.on && !upright && !this.auto && h.kind === 'terrain' && this.bounce(speed)) return;
    const c = w.surface(p[0], p[2], p[1]), soft = c === SURFACE.snow || c === SURFACE.ice, grass = c === SURFACE.grass;
    // Snow gives way: small bumps are ploughed, what counts is the slope under the whole body and a bit ahead.
    const n = w.normal(p[0], p[2], soft ? 5 : 1.5, v3, p[1]), into = -vdot(s.vel, n);
    if (upright) {
      if (into > 8.2 || speed > 21) this.crash(speed);
      else this.land(speed);
      return;
    }
    const ok = soft ? into < 5.5 && speed < 62 : grass ? into < 2.6 && speed < 30 : into < 1.5 && speed < 13;
    if (!ok) return this.crash(speed);
    st.sliding = true;
    this.slideStart = speed;
    this.rig.kick(saturate(0.15 + into / 8), v1);
  }

  private rings(from: Readonly<Vec3>): void {
    const st = this.state, c = st.course, wings = this.arcade!;
    if (c.next >= c.rings.length) return;
    c.time = st.stats.airtime;
    followCourse(c, from, this.suit.pos, (off, { kind }) => {
      const middle = off < MIDDLE;
      this.emit({ type: 'ring', value: wings.ring(kind, middle, ++c.streak), kind, middle, streak: c.streak });
    }, (count) => {
      c.streak = 0;
      wings.missed();
      this.emit({ type: 'ringMissed', value: count });
    });
    if (c.next < c.rings.length) return;
    if (c.got === c.rings.length) wings.flow.run += 5000;
    wings.bank();
    this.emit({ type: 'courseDone', value: c.got });
  }

  /** A graze throws the pilot off the ground again and costs the multiplier. A real hit does not forgive. */
  private bounce(speed: number): boolean {
    const s = this.suit, p = s.pos, h = this.hit, n = v1;
    if (speed < 24) return false; // slow enough to land
    // Away from what was touched, which also works on walls.
    vset(n, (p[0] - h.x) / Math.max(h.dist, 1e-4), (p[1] - h.y) / Math.max(h.dist, 1e-4), (p[2] - h.z) / Math.max(h.dist, 1e-4));
    const into = -vdot(s.vel, n);
    if (into > 0.3 * speed + 5) return false;
    const push = Math.max(0, into) + 3.5;
    for (let i = 0; i < 3; i++) {
      s.vel[i] = (s.vel[i] + n[i] * push) * 0.86;
      p[i] += n[i] * 0.3;
    }
    if (into > 0) {
      this.arcade!.drop();
      this.emit({ type: 'scrape', value: into });
      this.rig.kick(saturate(0.35 + into / 20), [-n[0], -n[1], -n[2]]);
    }
    return true;
  }

  /** Belly slide: the ground carries, brakes and turns the body along. */
  private slide(dt: number): void {
    const s = this.suit, st = this.state, w = this.world, p = s.pos;
    const c = w.surface(p[0], p[2], p[1]), soft = c === SURFACE.snow || c === SURFACE.ice, speed = vlen(s.vel);
    const n = w.normal(p[0], p[2], soft ? 5 : 1.5, v1, p[1]), gap = (p[1] - w.ground(p[0], p[2], p[1] + 1)) * n[1];
    if (gap > 0.7) {
      st.sliding = false;
      return;
    }
    const into = -vdot(s.vel, n);
    if (gap < 0.24) {
      for (let i = 0; i < 3; i++) p[i] += n[i] * (0.24 - gap);
      if (into > 0) {
        if (into > (soft ? 9 : 3) || (!soft && c !== SURFACE.grass && speed > 13)) return this.crash(speed);
        for (let i = 0; i < 3; i++) s.vel[i] += n[i] * into * 1.05;
      }
      const mu = c === SURFACE.ice ? 0.08 : soft ? 0.17 : 0.45;
      const brake = (mu * G * n[1] + (soft ? 0.0035 : 0.006) * speed * speed) * dt, v = vlen(s.vel);
      const k = v > brake ? 1 - brake / v : 0;
      for (let i = 0; i < 3; i++) s.vel[i] *= k;
      // Lie flat on the slope, head first.
      this.align(n, dt, 7);
    }
    w.nearest(p[0], p[1], p[2], 6, this.hit);
    this.clear = this.hit.dist;
    if ((this.hit.kind === 'tree' && w.crown(p[0], p[1], p[2]) > 0) || this.hit.kind === 'building') {
      if (this.hit.dist < 0.6) return speed > 6 ? this.crash(speed) : this.land(this.slideStart);
    }
    this.still = speed < 1.4 ? this.still + dt : 0;
    if (this.still > 0.5) this.land(this.slideStart);
  }

  /** Turns the body so that its back points along `n` and its head along the motion. */
  private align(n: Readonly<Vec3>, dt: number, rate: number): void {
    const s = this.suit, v = s.vel;
    const d = vdot(v, n), l = Math.sqrt(Math.max(1e-6, vdot(v, v) - d * d));
    if (l < 0.3) return;
    vset(v2, -(v[0] - n[0] * d) / l, -(v[1] - n[1] * d) / l, -(v[2] - n[2] * d) / l);
    vset(v3, n[1] * v2[2] - n[2] * v2[1], n[2] * v2[0] - n[0] * v2[2], n[0] * v2[1] - n[1] * v2[0]);
    const q: Quat = [0, 0, 0, 1], from: Quat = [s.quat[0], s.quat[1], s.quat[2], s.quat[3]];
    qbasis(q, v3, n, v2);
    qslerp(s.quat, from, q, damp(rate, dt));
    const k = Math.exp(-rate * dt);
    for (let i = 0; i < 3; i++) s.omega[i] *= k;
  }

  private hang(dt: number): void {
    const s = this.suit, st = this.state, c = this.canopy;
    this.help.time = -1;
    this.breathe();
    const f = this.auto ? this.auto.steer(s, c, this.place.agl, this.air.wind) : this.frame;
    const stick = this.pilot.steerCanopy(f, c.heading, c.turn, dt), feet = this.place.agl - HIPS;
    // The legs feel the ground coming: hands off, the pilot still brakes at the last moment.
    const brace = c.open > 0.95 && feet < 3.2 && s.vel[1] < -2.2 ? 0.75 : 0, low = lerp(0.45, 1, smoothstep(6, 26, feet));
    let brake = Math.max(-stick.pitch, brace);
    if (stick.pitch < -0.4 && feet < 9) {
      // A flare: feed the brakes in so that the sink rate fades towards the ground, and keep some for the last step.
      const sink = 0.45 + 0.42 * Math.max(0, feet);
      brake = -stick.pitch * clamp(0.3 + (-s.vel[1] - sink) * 0.85, 0.12, 1);
    }
    stepCanopy(c, s, stick.pitch > 0 ? stick.pitch : -brake, stick.roll * (this.auto ? 1 : low), this.air.wind, dt);
    // From the flying attitude to hanging under the lines while the canopy fills.
    const q: Quat = [0, 0, 0, 1], from: Quat = [s.quat[0], s.quat[1], s.quat[2], s.quat[3]];
    canopyAxes(c, v1, v2, v3);
    qbasis(q, v1, v2, v3);
    qslerp(s.quat, from, q, damp(lerp(1.2, 14, smoothstep(0.7, 2.6, c.time)), dt));
    vset(s.omega, 0, -c.turn, 0);
    const jerk = c.peak;
    st.canopy = c.open;
    st.canopyDamage = c.damage;
    st.pressure = s.pressure;
    if (c.open > 0.05 && c.open < 0.95 && s.load > 2) this.rig.kick(saturate((s.load - 1.5) / 9), c.up);
    if (st.phase === 'deploy' && c.open >= 1 && c.time > 2.6 && jerk >= 0) {
      this.setPhase('canopy');
      this.emit({ type: 'canopyOpen' });
    }
    const moved = vlen(s.vel) * dt, stats = st.stats;
    stats.airtime += dt;
    stats.distance += moved;
    stats.verticalDrop = Math.max(0, this.exit.y + HIPS - s.pos[1]);
    this.clear -= moved;
    if (this.clear < 1.05) this.touch();
  }

  private land(speed: number): void {
    this.arcade?.bank();
    this.state.sliding = false;
    this.setPhase('landed');
    this.emit({ type: 'land', value: speed });
    this.rig.kick(saturate(speed / 40), [0, -1, 0]);
  }

  /** A fatal impact ends the flight on the spot: nothing moves any more, the camera cuts to a view of the place. */
  private crash(speed: number): void {
    const s = this.suit, st = this.state;
    vset(s.vel, 0, 0, 0);
    vset(s.omega, 0, 0, 0);
    vset(this.acc, 0, 0, 0);
    vset(s.felt, 0, G, 0);
    s.airspeed = s.q = s.stall = s.pressure = 0;
    s.load = 1;
    this.turn = 0;
    this.pilot.reset();
    this.arcade?.drop();
    this.arcade?.bank();
    this.air.turbulence = 0;
    vset(this.air.wind, 0, 0, 0);
    st.sliding = false;
    st.pressure = st.canopy = 0;
    this.setPhase('crashed');
    this.keep();
    this.rig.cut();
    this.emit({ type: 'impact', value: speed });
  }

  /** Feet on the ground: run out the rest of the speed. */
  private runOut(dt: number): void {
    const s = this.suit, st = this.state, p = s.pos, w = this.world, prone = st.canopy <= 0;
    const k = Math.exp(-dt * (prone ? 3 : 1.7));
    s.vel[0] *= k;
    s.vel[2] *= k;
    const rest = w.ground(p[0], p[2], p[1] + 1) + (prone ? 0.24 : HIPS);
    s.vel[1] = p[1] > rest + 0.02 ? s.vel[1] - G * dt : 0;
    p[0] += s.vel[0] * dt;
    p[2] += s.vel[2] * dt;
    p[1] = Math.max(p[1] + s.vel[1] * dt, w.ground(p[0], p[2], p[1] + 1) + (prone ? 0.24 : HIPS));
    s.airspeed = vlen(s.vel);
    s.q *= k;
    s.load = 1;
    s.stall = 0;
    s.pressure *= Math.exp(-dt / 0.6);
    st.pressure = s.pressure;
    vset(s.felt, 0, G, 0);
    vset(s.omega, 0, 0, 0);
    if (!prone) {
      st.canopy = Math.max(0.001, st.canopy - dt / 4.5);
      const q: Quat = [0, 0, 0, 1], from: Quat = [s.quat[0], s.quat[1], s.quat[2], s.quat[3]];
      qslerp(s.quat, from, qeuler(q, s.heading, 0, 0), damp(5, dt));
      s.bank *= k;
    } else this.align(w.normal(p[0], p[2], 1.5, v1, p[1]), dt, 5);
  }

  /** Cloud borders, from the density the renderer reports. */
  private clouds(): void {
    const st = this.state, p = st.phase;
    if (p !== 'exit' && p !== 'flight' && p !== 'deploy' && p !== 'canopy') return;
    if (!this.wasInCloud && st.inCloud > 0.35) {
      this.wasInCloud = true;
      this.emit({ type: 'cloudEnter' });
      this.rig.kick(0.22, [0, 1, 0]);
    } else if (this.wasInCloud && st.inCloud < 0.12) {
      this.wasInCloud = false;
      this.emit({ type: 'cloudExit' });
    }
  }

  /** Where the pilot will be in t seconds when the turn goes on like now. */
  private ahead(t: number, out: Vec3): void {
    const s = this.suit;
    if (this.auto?.ahead(s, t, out)) return;
    const h = this.turn * t, a = Math.abs(h) > 0.02 ? Math.sin(h) / this.turn : t, b = Math.abs(h) > 0.02 ? (1 - Math.cos(h)) / this.turn : 0;
    vset(out, s.pos[0] + s.vel[0] * a - s.vel[2] * b, s.pos[1] + s.vel[1] * t, s.pos[2] + s.vel[2] * a + s.vel[0] * b);
  }

  // Output --------------------------------------------------------------------------------------------------------------
  private write(): void {
    const st = this.state, s = this.suit, a = this.carry / STEP, l = this.last, n = this.now, at = this.place, p = st.phase;
    vlerp(st.pos, l.pos, n.pos, a);
    qslerp(st.quat, l.quat, n.quat, a);
    vlerp(st.vel, l.vel, n.vel, a);
    vlerp(st.angVel, l.omega, n.omega, a);
    st.airspeed = lerp(l.airspeed, n.airspeed, a);
    st.timeScale = this.slow;
    st.aoa = s.alpha;
    st.sideslip = s.beta;
    st.bank = s.bank;
    st.gLoad = s.load;
    st.stall = s.stall;
    st.agl = Math.max(0, at.agl - (this.prone < 0.5 ? HIPS : 0));
    st.proximity = at.near;
    vcopy(st.proximityDir, at.dir);
    vcopy(st.wind, p === 'title' || p === 'countdown' ? this.breeze() : this.air.wind);
    st.turbulence = this.air.turbulence;
    const c = st.controls, k = this.pilot.stick;
    c.pitch = k.pitch;
    c.roll = k.roll;
    c.tuck = k.tuck;
    const look = damp(9, st.dt);
    c.lookYaw += (this.frame.lookYaw - c.lookYaw) * look;
    c.lookPitch += (this.frame.lookPitch - c.lookPitch) * look;
    if (Math.abs(c.lookYaw) < 1e-4) c.lookYaw = 0;
    if (Math.abs(c.lookPitch) < 1e-4) c.lookPitch = 0;

    if (this.arcade) {
      Object.assign(st.flow, this.arcade.flow);
      if (p !== 'flight') Object.assign(st.flow, { on: false, spin: 0, spread: 0, burn: 0, rush: p === 'crashed' ? 0 : st.flow.rush * Math.exp(-2 * st.dt) });
      if (st.flow.spin) qmul(st.quat, st.quat, [0, 0, -Math.sin(st.flow.spin / 2), Math.cos(st.flow.spin / 2)]);
    }

    const cam = st.camera;
    cam.mode = this.rig.mode;
    vcopy(v1, cam.pos);
    cam.fovY = this.rig.view(a, st.pos, this.clock + this.carry, cam.pos, cam.quat);
    cam.shake = this.rig.shake;
    if (this.rig.takeCut()) {
      cam.cut = true;
      vcopy(cam.vel, st.vel);
    } else if (st.dt > 1e-5 && !st.paused) {
      const i = damp(20, st.dt), g = Math.max(this.slow, 0.05) * st.dt;
      for (let j = 0; j < 3; j++) cam.vel[j] += ((cam.pos[j] - v1[j]) / g - cam.vel[j]) * i;
    }
    st.hint = p === 'title' ? (this.wishes.length ? 'wait' : 'start') : p === 'landed' || p === 'crashed' ? 'restart' : this.advice();
  }

  private breeze(): Vec3 {
    // On the ledge the air is measured too, for the fabric and the sound.
    if (this.steps % 4 === 0) {
      this.air.strength = 0.6;
      const p = this.suit.pos;
      this.air.update(p[0], p[1], p[2], this.place as Place, this.state.weather);
    }
    return this.air.wind;
  }

  private advice(): GameState['hint'] {
    const st = this.state, s = this.suit;
    if (st.phase === 'canopy') return this.place.agl < 9 && this.pilot.stick.pitch > -0.6 && s.vel[1] < -2.5 ? 'flare' : '';
    if (st.phase !== 'flight' || st.sliding || this.auto) return '';
    return this.urgent > 0.5 ? 'deploy' : '';
  }
}

/** Fastest opening of a flight by hand, m/s. */
const CALM = 62;
const passName = (near: number, kind: HitKind): TrickName =>
  kind === 'tree' ? 'trees' : kind === 'building' ? 'roof' : kind === 'cable' ? 'wire' : near < 4.5 ? 'insane' : near < 9 ? 'wild' : 'close';

/** Title cameras for exits that bring none. */
const VIEWS: ExitView[] = [
  { azimuth: [232, 250], radius: [7, 6], height: [1.2, 0.7], fov: [44, 41], seconds: 26, x: 0.25 },
  { azimuth: [184, 172], radius: [3.6, 5.6], height: [1, 3], fov: [54, 54], seconds: 18, x: 0.2 },
];
const AUTO: InputFrame = { ...idleInput(), rate: 9 };

/** Real seconds since the push-off to simulation speed: a short held breath, then a snap back. */
export function pushOffTime(t: number): number {
  if (t > 1.15) return 1;
  return lerp(lerp(1, 0.2, smoothstep(0, 0.06, t)), 1, smoothstep(0.92, 1.15, t));
}

/** Without exits.json: stand on the highest edge near the Jungfrau so that the game still runs. */
function fallbackExits(w: SimWorld): ExitFile {
  const x = 2160, z = 2586;
  return { version: 1, start: 'jungfrau', exits: [{ id: 'jungfrau', name: 'Jungfrau', about: '', x, z, y: w.ground(x, z), heading: 335, views: VIEWS }], landings: [] };
}
