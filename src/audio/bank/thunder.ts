import { Noise, OnePole, SPEED_OF_SOUND, clamp, smoothstep, soft } from '../dsp/util';

/** What the listener has to do with a flash. Offsets in metres: east, up, south. */
export interface Strike {
  east: number;
  up: number;
  south: number;
  /** Metres from the strike point up into the cloud. 0 for a flash inside the cloud. */
  height: number;
  energy: number;
  /** 0 open sky .. 1 between the walls of the valley. */
  valley: number;
  seed: number;
}

/** Sound field at the listener: pressure, and how much of it comes from the east and from the south. */
export interface Thunder {
  channels: Float32Array[];
  rate: number;
  /** Seconds between flash and first sound. */
  delay: number;
  /** Metres to the nearest part of the channel. */
  nearest: number;
}

type Point = [east: number, up: number, south: number];
/** Relative lengths of the shock waves. */
const PULSES = [0.55, 0.78, 1, 1.31, 1.72, 2.3];

/**
 * Thunder from its physics (after Few, Ribner and Roy). A lightning channel is a crooked line of air heated within
 * microseconds. Every metre of it sends out a shock that arrives as one N-shaped pulse, at its own time and with its
 * own strength. Nobody designs the clap, the tearing and the roll: parts of the channel that lie across the line of
 * sight arrive together and clap, parts that run away from us arrive one after another and roll. Side branches are
 * weaker and shorter, so they rip like cloth just before the main stroke when it is close.
 */
export function paintThunder(s: Strike): Thunder {
  const noise = new Noise(s.seed);
  const strokes: { points: Point[]; energy: number }[] = [];

  /** Walks a crooked path. `pull` keeps it roughly on course. */
  const walk = (from: Point, course: Point, length: number, crooked: number): Point[] => {
    const points: Point[] = [from];
    const d: Point = [...course];
    let at = from;
    for (let done = 0; done < length; ) {
      const step = 5 + 9 * noise.uni();
      for (let i = 0; i < 3; i++) d[i] += (course[i] - d[i]) * 0.16 + crooked * noise.gauss();
      const l = Math.hypot(...d) || 1;
      at = [at[0] + (d[0] / l) * step, at[1] + (d[1] / l) * step, at[2] + (d[2] / l) * step];
      points.push(at);
      done += step;
    }
    return points;
  };
  const foot: Point = [s.east, s.up, s.south];
  const heading = noise.uni() * 2 * Math.PI;
  const level: Point = [Math.cos(heading), 0.08, Math.sin(heading)];
  if (s.height > 0) {
    const trunk = walk(foot, [0.12 * noise.next(), 1, 0.12 * noise.next()], s.height, 0.33);
    strokes.push({ points: trunk, energy: 1 });
    const branches = 16 + Math.floor(10 * noise.uni());
    for (let b = 0; b < branches; b++) {
      const at = trunk[Math.floor(trunk.length * noise.uni() ** 1.2)];
      const a = noise.uni() * 2 * Math.PI;
      strokes.push({ points: walk(at, [Math.cos(a), -0.55, Math.sin(a)], 60 + 420 * noise.uni(), 0.5), energy: 0.08 + 0.2 * noise.uni() });
    }
    // Inside the cloud the channel runs on, level and far.
    strokes.push({ points: walk(trunk[trunk.length - 1], level, 1600 + 2200 * noise.uni(), 0.42), energy: 0.42 });
    strokes.push({ points: walk(trunk[trunk.length - 1], [-level[0], 0.05, -level[2]], 900 + 1500 * noise.uni(), 0.42), energy: 0.34 });
  } else {
    strokes.push({ points: walk(foot, level, 2300 + 2000 * noise.uni(), 0.42), energy: 0.7 });
    strokes.push({ points: walk(foot, [-level[0], 0.1, -level[2]], 1800 + 1800 * noise.uni(), 0.42), energy: 0.6 });
  }

  let nearest = Infinity;
  let farthest = 0;
  for (const { points } of strokes) {
    for (const q of points) {
      const r = Math.hypot(...q);
      nearest = Math.min(nearest, r);
      farthest = Math.max(farthest, r);
    }
  }
  nearest = Math.max(nearest, 25);
  // Far thunder has no treble left, so a lower sample rate carries all of it. Close thunder is over sooner. Both keep the
  // clip small: it has to be copied on the main thread, and a storm brings one every few seconds.
  const rate = nearest > 2600 ? 16000 : nearest > 900 ? 24000 : 48000;
  const roll = 4 + 9 * smoothstep(300, 5000, nearest) + 3 * s.valley;
  const longest = nearest > 2600 ? 22 : nearest > 900 ? 15 : 10;
  const n = Math.ceil(Math.min((farthest - nearest) / SPEED_OF_SOUND + roll, longest) * rate);
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];

  // Arrivals per sample, then every arrival becomes an N wave. Running sums do that at a cost independent of its length.
  // The channel is not equally strong everywhere, so the waves come in several lengths. One length for all would leave
  // the same gaps in every spectrum and make the thunder hum.
  const field = (): Float64Array[] => [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  const main = PULSES.map(() => field());
  const twigs = PULSES.map(() => field());
  for (const { points, energy } of strokes) {
    const lengths = energy < 0.3 ? twigs : main;
    for (let i = 0; i + 1 < points.length; i++) {
      const a = points[i];
      const b = points[i + 1];
      const shots = 9;
      for (let k = 0; k < shots; k++) {
        const into = lengths[Math.floor(noise.uni() * PULSES.length)];
        const t = (k + noise.uni()) / shots;
        const e = a[0] + (b[0] - a[0]) * t;
        const u = a[1] + (b[1] - a[1]) * t;
        const z = a[2] + (b[2] - a[2]) * t;
        const r = Math.max(Math.hypot(e, u, z), 25);
        const at = ((r - nearest) / SPEED_OF_SOUND) * rate;
        const j = Math.floor(at);
        if (j < 0 || j + 1 >= n) continue;
        const w = (Math.sqrt(energy) * (0.6 + 0.8 * noise.uni())) / (shots * r);
        const part = at - j;
        [w, (w * e) / r, (w * z) / r].forEach((amount, c) => {
          into[c][j] += amount * (1 - part);
          into[c][j + 1] += amount * part;
        });
      }
    }
  }
  // What the eye sees as flicker is the same channel firing again, two to four times within a quarter second.
  if (s.height > 0) {
    let after = 0;
    const again = 2 + Math.floor(3 * noise.uni());
    const first = main.map((f) => f.map((c) => c.slice()));
    for (let k = 0; k < again; k++) {
      after += 0.035 + 0.06 * noise.uni();
      const shift = Math.round(after * rate);
      const g = 0.75 * 0.78 ** k * (0.6 + 0.6 * noise.uni());
      main.forEach((f, p) => f.forEach((c, e) => {
        for (let i = shift; i < n; i++) c[i] += first[p][e][i - shift] * g;
      }));
    }
  }
  // Pulses stretch on their way: milliseconds up close, tens of milliseconds from the next valley.
  const strong = Math.sqrt(clamp(s.energy, 0.15, 2));
  const stretch = (nearest / 300) ** 0.12;
  const nWave = (hits: Float64Array, seconds: number, to: Float32Array): void => {
    const T = Math.max(Math.round(seconds * rate), 4);
    let box = 0;
    let p = 0;
    for (let i = 0; i < n; i++) {
      const old = i >= T ? hits[i - T] : 0;
      p += hits[i] + old - (2 / T) * box;
      box += hits[i] - old;
      to[i] += p;
    }
  };
  PULSES.forEach((length, k) => {
    for (let c = 0; c < 3; c++) {
      nWave(main[k][c], 0.0044 * length * strong * stretch, out[c]);
      nWave(twigs[k][c], 0.0013 * length * strong * stretch, out[c]);
    }
  });

  // Air takes the treble, more with every metre, and rock faces and clouds send copies back: that is the rolling.
  for (const ch of out) {
    const air = [new OnePole(rate), new OnePole(rate), new OnePole(rate)];
    for (let i = 0; i < n; i++) {
      if (i % 64 === 0) {
        const r = nearest + (i / rate) * SPEED_OF_SOUND;
        const cut = clamp(9.5e6 / (r + 120) ** 1.12, 110, 17000);
        for (const f of air) f.set(cut);
      }
      ch[i] = air[2].low(air[1].low(air[0].low(ch[i])));
    }
  }
  echoes(out, rate, s.valley, roll, noise);

  // No ear and no microphone follows a shock to its peak. Bending the peaks over lets the roar behind them be heard,
  // and gives deep thunder the overtones that small speakers need.
  // The level is set by what is audible above the sub-bass.
  let power = 0;
  const blast = Math.min(n, Math.round(1.6 * rate));
  const floor = new OnePole(rate);
  floor.set(110);
  for (let i = 0; i < blast; i++) power += (out[0][i] - floor.low(out[0][i])) ** 2;
  const drive = (0.24 + 0.2 * (1 - smoothstep(300, 3000, nearest))) / (Math.sqrt(power / blast) + 1e-12);
  for (let i = 0; i < n; i++) {
    const x = out[0][i] * drive;
    const bent = soft(x);
    const k = (Math.abs(x) > 1e-6 ? bent / x : 1) * drive * 0.9 * (1 - smoothstep(0.82, 1, i / n));
    for (const ch of out) ch[i] *= k;
  }
  return { channels: out, rate, delay: nearest / SPEED_OF_SOUND, nearest };
}

/** Mountains answer from all around. Between valley walls the answers come sooner, stronger and more often. */
function echoes(field: Float32Array[], rate: number, valley: number, roll: number, noise: Noise): void {
  const n = field[0].length;
  const dry = field.map((c) => c.slice());
  const walls = Math.round(7 + 9 * valley);
  for (let w = 0; w < walls; w++) {
    const x = (w + noise.uni()) / walls;
    const at = 0.35 + (0.55 + 0.45 * (1 - valley)) * roll * x ** 1.25;
    const g = (0.4 + 0.3 * valley) * Math.exp(-2.3 * x) * (0.6 + 0.8 * noise.uni());
    const from = noise.uni() * 2 * Math.PI;
    const tone = [new OnePole(rate), new OnePole(rate)];
    for (const f of tone) f.set(900 * Math.exp(-2.1 * x) + 90);
    // A rock face a kilometre wide smears the sound over a tenth of a second and more.
    const facets = Array.from({ length: 7 }, () => Math.round((at + (0.03 + 0.22 * x) * noise.next()) * rate));
    const wet = new Float32Array(n);
    for (const f of facets) for (let i = Math.max(f, 0); i < n; i++) wet[i] += dry[0][i - f] ?? 0;
    for (let i = 0; i < n; i++) {
      const v = tone[1].low(tone[0].low(wet[i])) * g * 0.5;
      field[0][i] += v;
      field[1][i] += v * Math.cos(from) * 0.8;
      field[2][i] += v * Math.sin(from) * 0.8;
    }
  }
}
