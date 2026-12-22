// Checks at many window sizes that no text ever leaves the screen or touches another text: every speed from 0 to 320 and
// back, every height, the loading number along its whole way, all exits, the hint and extreme end cards. Positions are read
// right after each update and in the frames after a new digit, so a block that slides in from outside is caught as well.
// usage: node tools/tests/ui/overflow.mjs
import { speak, withPage } from './lib.mjs';

const UNITS = { 'de-CH': 'km/h', 'en-US': 'mph' };
const SIZES = [[900, 600], [1024, 768], [1120, 700], [1280, 720], [1440, 900], [1728, 1117], [1920, 1080], [2560, 1440], [3008, 1692], [3440, 1440], [5120, 1440]];
let bad = 0;
await withPage(async ({ url, launch }) => {
  const jobs = SIZES.flatMap((size) => Object.keys(UNITS).map((language) => [size, language]));
  await Promise.all(Array.from({ length: 6 }, async () => {
    const page = await launch();
    for (let s; (s = jobs.shift()); ) {
      const [[width, height], language] = s;
      await speak(page, language);
      await page.setViewport({ width, height });
      await page.goto(url({ bare: '' }));
      const r = await page.evaluate(async () => {
        await window.demo.ready;
        await document.fonts.load('600 40px "Special Gothic UI"');
        const { ui, state } = window.demo, W = innerWidth, H = innerHeight, problems = new Map();
        let checks = 0;
        const report = (what, detail) => { const p = problems.get(what) ?? { n: 0, detail }; p.n++; problems.set(what, p); };
        const parts = '.name,.head .prompt,.speed .run,.speed .unit,.height .run,.height .unit,.exits>.small,.weather>.small,.controls,.credits,.hint .prompt,.note .prompt,.value,.stat>.unit,.label,.loading>.small';
        const seen = (e) => { for (let n = e; n && n.id !== 'ui'; n = n.parentElement) { const c = getComputedStyle(n); if (c.visibility === 'hidden' || c.display === 'none') return false; } return e.textContent.trim() !== ''; };
        let list = [];
        const range = document.createRange();
        const collect = () => (list = [...document.querySelectorAll(parts)].filter((e) => { const c = e.closest('.stage > *'); return c.classList.contains('on') && getComputedStyle(e).visibility === 'visible'; }));
        const check = (when, all = false) => {
          checks++;
          const boxes = [];
          for (const e of list) {
            if (!e.textContent.trim() || (all && !seen(e))) continue;
            // Figures: the digits themselves, not the box that has room for more of them.
            const fig = e.classList.contains('run'), b = e.getBoundingClientRect();
            let l = b.left, r = b.right;
            if (fig) { range.selectNodeContents(e); const t = range.getBoundingClientRect(); l = t.left + b.height * 0.04; r = t.right - b.height * 0.04; }
            const box = { e, name: `${e.closest('.stage > *').className.replace(' on', '')} ${e.className}`, l, r, t: b.top, b: b.bottom };
            if (box.l < 0 || box.r > W || box.t < 0 || box.b > H) report(`${box.name} leaves the screen`, `${when}: ${Math.round(box.l)}..${Math.round(box.r)} x ${Math.round(box.t)}..${Math.round(box.b)}`);
            boxes.push(box);
          }
          for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
            const a = boxes[i], b = boxes[j];
            if (a.l < b.r - 1 && b.l < a.r - 1 && a.t < b.b - 1 && b.t < a.b - 1) report(`${a.name} touches ${b.name}`, when);
          }
        };
        const tick = (change) => { state.dt = 0.1; state.time += 0.1; state.phaseTime += 0.1; change?.(); ui.update(state); state.events.length = 0; };
        const enter = (p) => { state.phase = p; state.phaseTime = 0; };

        // Loading: the number travels with the pen.
        for (let p = 0; p <= 1; p += 0.05) { ui.setLoading(p, 'Glaciers and rock'); await new Promise((r) => setTimeout(r, 40)); collect(); check(`loading ${p.toFixed(2)}`); }
        // Title: every exit.
        enter('countdown'); tick(); enter('title');
        for (const id of ['jungfrau', 'silberhorn', 'muerren']) { tick(() => (state.exitId = id)); for (let i = 0; i < 12; i++) tick(); collect(); check(`title ${id}`, true); }
        // Sound on and off, the only text that can appear on any screen.
        const sound = (when) => { tick(() => (state.muted = !state.muted)); collect(); check(`${when} with the sound note`); };
        sound('title');
        // Flight: every speed up and down again, then every height.
        const fly = (phase, v, agl) => { tick(() => { state.phase = phase; state.airspeed = v / 3.6; state.agl = agl; state.proximity = 250; }); };
        state.pos = [0, 2000, 0];
        // Transitions only run between painted frames, so give the moments in which a digit appears real frames.
        const frames = async (n) => { while (n--) await new Promise(requestAnimationFrame); };
        // The number starts on the ground line in the very first frame, wherever it was before.
        const lift = document.querySelector('.lift'), ground = document.querySelector('.speed').getBoundingClientRect().bottom;
        const starts = (when) => { checks++; const off = ground - lift.getBoundingClientRect().bottom; if (off < -1 || off > H * 0.12) report('height does not start at the ground', `${when}: ${Math.round(off)} px above it`); };
        enter('title'); tick(); await frames(3); enter('countdown'); tick(); await frames(3); enter('exit'); fly('exit', 0, 1); starts('jump');
        for (let i = 0; i < 4; i++) { await frames(1); starts(`${i + 1} frames after the jump`); }
        collect();
        for (let v = 0; v <= 320; v++) {
          const grows = v === 10 || v === 100;
          if (grows) await frames(3);
          fly(v < 120 ? 'exit' : 'flight', v, 400); check(`${v} km/h up`);
          for (let i = 0; grows && i < 6; i++) { await frames(1); check(`${v} km/h up, ${i + 1} frames later`); }
        }
        for (let v = 320; v >= 90; v--) { fly('flight', v, 400); check(`${v} km/h down`); }
        for (let h = 0; h <= 4200; h += h < 120 ? 1 : 10) { fly('flight', 210, h); check(`${h} m`); }
        // The parachute hint.
        state.hint = 'deploy'; fly('flight', 188, 240); fly('flight', 188, 240); collect(); check('hint'); state.hint = '';
        for (let i = 0; i < 30; i++) fly('flight', 188, 240);
        // Parachute: down to a standstill, looking in the middle of the glide too.
        fly('canopy', 180, 200); collect();
        for (let v = 180; v >= 0; v--) { fly('canopy', v, v); check(`${v} km/h canopy`); if (v % 45 === 0) { await new Promise((r) => setTimeout(r, 120)); check(`${v} km/h gliding`); } }
        // End cards, short and long.
        for (const [phase, st] of [['landed', { airtime: 222, distance: 9640, verticalDrop: 3176, maxSpeed: 68, minProximity: 4.2 }], ['landed', { airtime: 1799, distance: 28840, verticalDrop: 3244, maxSpeed: 88.8, minProximity: 128 }], ['crashed', { airtime: 4, distance: 40, verticalDrop: 61, maxSpeed: 20, minProximity: 0 }], ['crashed', { airtime: 96, distance: 5210, verticalDrop: 684, maxSpeed: 77, minProximity: 0 }]]) {
          enter('flight'); fly('flight', 200, 300); Object.assign(state.stats, st); enter(phase);
          for (let i = 0; i < 30; i++) tick();
          collect(); check(`${phase} ${JSON.stringify(st)}`, true);
          sound(phase);
          // Pausing here must not touch the end card.
          const title = document.querySelector('.name').textContent; tick(() => (state.paused = true)); tick(() => (state.paused = false));
          if (document.querySelector('.name').textContent !== title) report('pausing changes the end card', phase);
        }
        enter('flight'); fly('flight', 217, 1800); sound('high flight'); tick(() => (state.paused = true)); collect(); check('paused', true); sound('paused'); tick(() => (state.paused = false));
        // Impact: black in the same frame, then the words alone, then the numbers and the way back.
        const shown = (sel) => { const e = document.querySelector(sel), c = getComputedStyle(e); return c.visibility === 'visible' && +c.opacity > 0; };
        const seenNow = () => [['veil', '.veil'], ['speed', '.speed'], ['height', '.height'], ['words', '.head'], ['numbers', '.died']].filter(([, sel]) => shown(sel)).map(([n]) => n).join(' ');
        const expect = (when, want) => { checks++; const got = seenNow(); if (got !== want) report(`impact, ${when}`, `shows "${got}" instead of "${want}"`); };
        enter('flight'); fly('flight', 217, 300); await frames(3);
        state.phase = 'crashed'; state.phaseTime = 0; state.dt = 1 / 60; state.events.push({ type: 'impact', value: 60 }); ui.update(state); state.events.length = 0;
        expect('same frame', 'veil');
        if (+getComputedStyle(document.querySelector('.veil')).opacity !== 1) report('impact, same frame', 'the screen is not fully black');
        state.phaseTime = 0.68; ui.update(state); await frames(2); expect('0.68 s', 'veil');
        state.phaseTime = 0.72; ui.update(state); await frames(4); expect('0.72 s', 'veil words');
        state.phaseTime = 2.3; ui.update(state); await frames(4); expect('2.3 s', 'veil words');
        if (+getComputedStyle(document.querySelector('.head .prompt')).opacity !== 0) report('impact, 2.3 s', 'the prompt is there too early');
        state.phaseTime = 2.45; ui.update(state); await frames(6); expect('2.45 s', 'veil words numbers');
        // The next jump clears it at once.
        enter('countdown'); state.events.push({ type: 'countdown', value: 3 }); tick(); await new Promise((r) => setTimeout(r, 320)); expect('after pressing R', '');
        ui.showError('This needs WebGPU', 'Open it in desktop Chrome on an Apple Silicon Mac, M3 or newer.'); collect(); check('error', true);
        return { unit: document.querySelector('.speed .unit').textContent, checks, problems: [...problems] };
      });
      bad += r.problems.length;
      if (r.unit !== UNITS[language]) r.problems.push([`wrong unit ${r.unit} for ${language}`, { n: 1, detail: 'start' }]);
      console.log(`${width}x${height} ${r.unit}: ${r.checks} checks, ${r.problems.length ? '' : 'nothing leaves the screen, nothing overlaps'}`);
      for (const [what, p] of r.problems) console.log(`   ${what}: ${p.n} times, first at ${p.detail}`);
    }
  }));
});
process.exit(bad ? 1 : 0);
