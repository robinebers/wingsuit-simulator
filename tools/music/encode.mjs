// Cuts the rendered WAVs into chunks, encodes them as Ogg Opus and writes the manifest the game reads.
//   node encode.mjs <wav-dir> <public/music dir> [bitrate factor] [only files matching this]
// Ogg is the one container whose Opus length and start Chrome reproduces to the sample (WebM loses 24, MP4 shifts 312).
import { spawn } from 'node:child_process';
import { mkdirSync, openSync, readSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [src, dst, factor = '1', only = ''] = process.argv.slice(2);
if (!src || !dst) { console.error('usage: node encode.mjs <wav-dir> <out-dir>'); process.exit(1); }
const BAR = 64000, BEAT = 16000, PAD = 4800;
const STEMS = ['drums', 'bass', 'harmony', 'lead', 'atmos', 'intensity'];
const KBPS = { drums: 104, bass: 48, harmony: 96, lead: 64, atmos: 48, intensity: 80 };

/** Reads frames [from, to) of a 32-bit float stereo WAV. Outside the file is silence. */
function pcm(file, from, to) {
  const fd = openSync(file, 'r'), frames = (statSync(file).size - 44) / 8;
  const out = Buffer.alloc((to - from) * 8), a = Math.max(0, from), b = Math.min(frames, to);
  if (b > a) readSync(fd, out, (a - from) * 8, (b - a) * 8, 44 + a * 8);
  return out;
}
function encode(data, file, kbps) {
  if (!new RegExp(only).test(file)) return 0;
  return new Promise((ok, fail) => {
    const tmp = file.replace(/\.ogg$/, '.tmp.ogg');
    const p = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', '-', '-map_metadata', '-1', '-c:a', 'libopus', '-b:a', `${Math.min(500, Math.round(kbps * Number(factor)))}k`, '-vbr', 'on', '-compression_level', '10', '-frame_duration', '20', '-application', 'audio', tmp], { stdio: ['pipe', 'inherit', 'inherit'] });
    p.on('error', fail);
    p.on('close', (c) => { if (c) return fail(new Error(`ffmpeg ${c} on ${file}`)); renameSync(tmp, file); ok(statSync(file).size); });
    p.stdin.end(data);
  });
}

mkdirSync(join(dst, 'flight'), { recursive: true });
const jobs = [], man = { bpm: 180, sampleRate: 48000, stems: STEMS, pad: PAD / 48000, chunks: [], cues: {} };
// Sixteen bars per chunk. The last one also carries the first four bars of A, so C can hand over to A mid-section.
const COUNT = 11, LAST = 20;
for (let k = 0; k < COUNT; k++) {
  const bars = k === COUNT - 1 ? LAST : 16, from = k * 16 * BAR;
  man.chunks.push({ bar: k * 16, bars, files: STEMS.map((s) => `flight/${s}_${String(k).padStart(2, '0')}.ogg`) });
  STEMS.forEach((s, i) => jobs.push(() => encode(pcm(join(src, `flight_${s}.wav`), from - PAD, from + bars * BAR + PAD), join(dst, man.chunks[k].files[i]), KBPS[s])));
}
man.loop = { from: COUNT - 1, chunk: 1, bar: 4 };
man.sections = [['drop', 0], ['A', 16], ['B', 48], ['breakdown', 80], ['drop2', 112], ['C', 144]].map(([name, bar]) => ({ name, bar }));
const cue = (name, kbps, extra) => {
  const file = join(src, `${name}.wav`), frames = (statSync(file).size - 44) / 8;
  man.cues[name] = { file: `${name}.ogg`, seconds: frames / 48000, ...extra };
  jobs.push(() => encode(pcm(file, 0, frames), join(dst, `${name}.ogg`), kbps));
};
// Loops are written with half a beat of real audio on either side of the loop points.
cue('title', 128, { loop: [BEAT / 2 / 48000, (BEAT / 2 + 32 * BAR) / 48000], bars: 32 });
cue('canopy', 128, { loop: [BEAT / 2 / 48000, (BEAT / 2 + 32 * BAR) / 48000], bars: 32 });
cue('countdown', 128, {});
cue('bloom', 128, {});
cue('landed', 128, {});
cue('crash', 128, {});

const t0 = Date.now();
let next = 0, bytes = 0;
await Promise.all(Array.from({ length: 3 }, async () => { while (next < jobs.length) { const n = await jobs[next++](); bytes += n; } }));
writeFileSync(join(dst, 'music.tmp.json'), JSON.stringify(man));
renameSync(join(dst, 'music.tmp.json'), join(dst, 'music.json'));
console.log(`${jobs.length} files, ${(bytes / 1e6).toFixed(2)} MB in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
