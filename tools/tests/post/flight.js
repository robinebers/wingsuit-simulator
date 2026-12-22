// Runs inside the page: scripted camera flights with exact time steps. Serialised, so it must not use anything from outside.
export function inpage() {
  if (window.__flight) return;
  const wing = window.__wing;
  const post = () => wing.engine.modules.find((m) => m.name === 'post');
  const rad = Math.PI / 180;
  const mul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const axis = (x, y, z, a) => [x * Math.sin(a / 2), y * Math.sin(a / 2), z * Math.sin(a / 2), Math.cos(a / 2)];
  const orient = (yaw, pitch, roll) => mul(mul(axis(0, 1, 0, -yaw * rad), axis(1, 0, 0, pitch * rad)), axis(0, 0, 1, -roll * rad));
  const forward = (yaw, pitch) => [Math.sin(yaw * rad) * Math.cos(pitch * rad), Math.sin(pitch * rad), -Math.cos(yaw * rad) * Math.cos(pitch * rad)];
  const ground = (x, z) => wing.engine.world.heightAt(x, z);

  /** Every path: start, optional speed along the view, rates in degrees per second, `follow` metres above the ground. */
  const PATHS = {
    valley: { pos: [-2150, 1199.5, 700], yaw: 6, pitch: -7, fov: 70, speed: 62 },
    trees: { pos: [-2754, 1691, -808], yaw: 20, pitch: -14, fov: 70, speed: 78, follow: 9 },
    // North along the west wall, always `beside` metres away from the rock at that height.
    wall: { pos: [-2300, 1230, 150], yaw: 0, pitch: -4, fov: 75, speed: 75, beside: 13, look: -7 },
    skim: { pos: [-2300, 1230, 150], yaw: 0, pitch: -4, fov: 75, speed: 82, beside: 5, look: -4 },
    meadow: { pos: [-2531, 893.3, 1726], yaw: 8, pitch: -4, fov: 70, speed: 55, follow: 4 },
    glacier: { pos: [1900, 3560, 2250], yaw: 318, pitch: -24, fov: 70, speed: 52, follow: 26 },
    summit: { pos: [2191.7, 4159.5, 2922.9], yaw: 307, pitch: -14, fov: 72, speed: 45 },
    still: { pos: [-2150, 1199.5, 700], yaw: 6, pitch: -7, fov: 70, speed: 0 },
    stilltrees: { pos: [-2754, 1691, -808], yaw: 20, pitch: -14, fov: 70, speed: 0 },
    pan: { pos: [-2150, 1199.5, 700], yaw: 0, pitch: -7, fov: 70, speed: 0, yawRate: 6 },
    drift: { pos: [-2754, 1691, -808], yaw: 20, pitch: -14, fov: 70, speed: 3 },
    roll: { pos: [-2150, 1199.5, 700], yaw: 6, pitch: -7, fov: 70, speed: 62, rollRate: 150 },
    sun: { pos: [-1700, 2300, -300], yaw: 'sun', pitch: 'sun', pitchOffset: -14, yawOffset: 12, fov: 72, speed: 50 },
    sunridge: { pos: [-1700, 2300, -300], yaw: 'sun', pitch: 'sun', pitchOffset: 3, yawOffset: 0, fov: 72, speed: 50 },
    // From bright snow down into the shaded valley, for the exposure.
    dive: { pos: [2191.7, 4159.5, 2922.9], yaw: 307, pitch: -14, fov: 72, speed: 60, pitchRate: -14 },
  };

  let p, time, frame, o, pose = null;
  // The last word on the camera and forced values belongs to this test, whatever the sim or the weather just did.
  const render = wing.engine.render.bind(wing.engine);
  wing.engine.render = (s) => { if (pose) pose(s); render(s); };
  const place = (t) => {
    const s = wing.state;
    const sunAz = s.sunAzimuth / rad;
    const sunEl = s.sunElevation / rad;
    const yaw = (p.yaw === 'sun' ? sunAz + (p.yawOffset ?? 0) : p.yaw) + (p.yawRate ?? 0) * t;
    const pitch = (p.pitch === 'sun' ? sunEl + (p.pitchOffset ?? 0) : p.pitch) + (p.pitchRate ?? 0) * t;
    const f = forward(p.yaw === 'sun' ? sunAz : p.yaw, p.yaw === 'sun' ? 0 : p.pitch);
    const pos = p.pos.map((v, i) => v + f[i] * p.speed * t);
    if (p.follow) {
      // Smoothed ground height ahead, so that the camera flies a line a person could fly.
      let h = 0;
      let w = 0;
      for (let d = -40; d <= 60; d += 5) { const k = Math.exp(-((d / 35) ** 2)); h += k * ground(pos[0] + f[0] * d, pos[2] + f[2] * d); w += k; }
      pos[1] = Math.max(h / w + p.follow, ground(pos[0], pos[2]) + 2);
    }
    let turn = 0;
    if (p.beside) {
      pos[1] = p.pos[1] - 14 * t;
      const rock = (z) => { let x = -2000; while (x > -3400 && ground(x, z) < pos[1]) x -= 1; return x; };
      const line = (z) => { let h = 0; let w = 0; for (let d = -48; d <= 48; d += 8) { const k = Math.exp(-((d / 26) ** 2)); h += k * rock(z + d); w += k; } return h / w; };
      let x = line(pos[2]) + p.beside;
      x = Math.max(x, rock(pos[2]) + 2.5);
      pos[0] = x;
      turn = Math.atan2(line(pos[2] - 30) - line(pos[2] + 10), 40) / rad + (p.look ?? 0);
    }
    return { pos, quat: orient(yaw + turn, pitch, (p.rollRate ?? 0) * t), fwd: f };
  };
  const apply = (t, cut = false) => { pose = (s) => { write(s, t); if (cut) s.camera.cut = true; }; };
  const write = (s, t) => {
    const a = place(t);
    const b = place(t - 1 / 240);
    s.camera.pos = a.pos;
    s.camera.quat = a.quat;
    s.camera.fovY = p.fov * rad;
    s.camera.vel = a.pos.map((v, i) => (v - b.pos[i]) * 240);
    s.airspeed = p.speed;
    s.vel = [...s.camera.vel];
    // The pilot flies in front of the camera with a little life of its own.
    const q = a.quat, rot = (v) => { const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]); return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx]; };
    const off = rot([0.25 * Math.sin(t * 1.7), -0.95 + 0.12 * Math.sin(t * 2.3), -4.6]);
    s.pos = a.pos.map((v, i) => v + off[i]);
    s.quat = mul(q, mul(axis(1, 0, 0, -0.1), axis(0, 0, 1, 0.12 * Math.sin(t * 1.3))));
    s.pressure = 1;
    for (const [k, v] of Object.entries(o.state ?? {})) {
      const parts = k.split('.');
      let x = s;
      while (parts.length > 1) x = x[parts.shift()];
      x[parts[0]] = v;
    }
  };

  // Steps one frame at once and waits for the GPU only now and then: waiting after every frame is what makes tests slow.
  let queued = 0;
  const step = async () => {
    const done = wing.step(1 / o.fps, 1);
    if (++queued % 8 === 0) await done;
  };

  window.__flight = {
    async begin(name, options) {
      o = options;
      p = PATHS[name];
      if (!p) throw new Error(`no path ${name}, known: ${Object.keys(PATHS)}`);
      wing.freeze(true);
      if (o.sun) wing.setTime({ sunAzimuth: o.sun[0], sunElevation: o.sun[1] });
      Object.assign(post().params, o.params ?? {});
      Object.assign(post().surface.force, o.glass ?? {});
      wing.state.phase = 'flight';
      wing.setCamera(null);
      if (o.weather) wing.setWeather(o.weather, true);
      time = 0;
      frame = 0;
      apply(0, true);
      await wing.step(1 / o.fps, 1);
    },
    params: () => ({ ...post().params }),
    /** Back to the start of the path with other parameters. */
    async again(params) {
      Object.assign(post().params, params);
      time = 0;
      frame = 0;
      apply(0, true);
      await step();
    },
    async advance(n) {
      for (let i = 0; i < n; i++) {
        time += 1 / o.fps;
        frame++;
        const cut = o.cutAt === frame;
        if (cut) { p = PATHS[o.cutTo ?? 'meadow']; time = 0; }
        apply(time, cut);
        if (o.rescaleAt === frame) wing.engine.resize(wing.engine.displaySize[0], wing.engine.displaySize[1], o.rescaleTo);
        await step();
      }
      await wing.engine.queue.onSubmittedWorkDone();
    },
    /** Replaces the picture with a reference made of many samples. */
    async truth(kind, samples) {
      const m = post();
      const exposure = await m.startReference(wing.engine);
      for (let i = 0; i < samples; i++) {
        // Shutter open from half the exposure before to half after the frame.
        apply(kind === 'blur' ? time + ((i + 0.5) / samples - 0.5) * exposure : time);
        await step();
      }
      await wing.engine.queue.onSubmittedWorkDone();
    },
    info: async () => ({ ...(await post().inspect(wing.engine)), frame, pos: wing.state.camera.pos.map((v) => +v.toFixed(1)), agl: +(wing.state.camera.pos[1] - ground(wing.state.camera.pos[0], wing.state.camera.pos[2])).toFixed(1) }),
    async perf(n) {
      for (let i = 0; i < n; i++) await this.advance(1);
      const s = wing.stats();
      return { passes: s.passes, gpuMs: s.gpuMs, cpuMs: s.cpuMs, mine: ['prep', 'encode', 'upscale', 'blur setup', 'blur tiles', 'blur fine', 'blur wide', 'bloom', 'exposure', 'glass', 'glare', 'final'] };
    },
  };
}
