import type { Vec3 } from '../game/state';

/**
 * Where things sound in the real valley, in world metres.
 * Rivers, bell towers and cableways come from OpenStreetMap (ODbL), heights and open meadows from swisstopo data.
 */

/** The parts of public/world/hydro.json that matter for sound. */
export interface Fall {
  name?: string | null;
  lip: number[];
  foot: number[];
  /** m3/s */
  flow: number;
  /** metres */
  drop: number;
}

/** Everything the game can tell the sound about the world. All optional, the built-in places fill the gaps. */
export interface ListenerWorld {
  /** `falls` of public/world/hydro.json. The whole parsed file can be passed as it is. */
  falls?: Fall[];
  /** Polylines along flowing rivers. */
  rivers?: Vec3[][];
  /** Bell towers. */
  churches?: Vec3[];
  /** Middle of meadows with cattle. */
  herds?: Vec3[];
  /** Surface class at a place, numbers as in docs/BRIEF.md. Decides between grass, snow, rock and gravel underfoot. */
  surfaceAt?(x: number, z: number): number;
  /** Ground elevation. Tells where a lightning channel ends. */
  groundAt?(x: number, z: number): number;
}

/** The great falls of the valley, used until hydro.json arrives. */
export const FALLS: Fall[] = [
  { name: 'Staubbachfall', lip: [-2290, 1105, -2905], foot: [-2215, 830, -2944], flow: 0.3, drop: 275 },
  { name: 'Spissbachfall', lip: [-2364, 1229, -2189], foot: [-2307, 1016, -2227], flow: 0.12, drop: 213 },
  { name: 'Buchenbachfall', lip: [-2260, 1274, -1945], foot: [-2169, 951, -1949], flow: 0.1, drop: 323 },
  { name: 'Truemmelbach', lip: [-1487, 964, -650], foot: [-1597, 823, -704], flow: 1.95, drop: 141 },
  { name: 'Aegertenbachfall', lip: [-2590, 1274, -180], foot: [-2503, 972, -131], flow: 0.1, drop: 302 },
  { name: 'Muerrenbachfall', lip: [-2944, 1334, 864], foot: [-2814, 918, 909], flow: 0.2, drop: 416 },
  { name: 'Mattenbachfall', lip: [-1862, 1286, 1866], foot: [-1926, 1091, 1844], flow: 0.1, drop: 195 },
  { name: 'Staldenbachfall', lip: [-1620, 1600, 2300], foot: [-1672, 1376, 2318], flow: 0.08, drop: 224 },
  { name: 'Sefinen-Luetschine', lip: [-3042, 1139, 2483], foot: [-3002, 1072, 2495], flow: 1.9, drop: 67 },
  { name: 'Schmadribachfall', lip: [-3060, 1892, 6060], foot: [-3049, 1814, 6064], flow: 0.5, drop: 78 },
];

export const RIVERS: Vec3[][] = [
  // Weisse Luetschine
  [
    [-3600, 1527, 5643], [-3163, 1480, 5387], [-3095, 1403, 5226], [-2836, 1362, 5064], [-2734, 1343, 4833],
    [-2417, 1305, 4643], [-2433, 1219, 4264], [-2192, 1162, 3876], [-2165, 1056, 3262], [-2077, 1031, 3100],
    [-2220, 984, 2703], [-2143, 955, 2484], [-2295, 921, 2220], [-2674, 892, 1909], [-2638, 872, 1264],
    [-2495, 853, 537], [-2178, 839, 34], [-1929, 818, -921], [-1678, 809, -1370], [-1654, 796, -2221],
    [-1964, 782, -3311], [-1915, 763, -3944], [-2077, 754, -4151], [-2239, 735, -4884], [-2420, 731, -5058],
    [-2494, 726, -5384], [-2398, 716, -5646], [-2490, 702, -5888], [-2476, 682, -6288], [-2348, 671, -6535],
    [-2417, 656, -7240], [-2790, 646, -7824],
  ],
  // Sefinen-Luetschine
  [
    [-6370, 1450, 3307], [-5836, 1402, 3176], [-5478, 1354, 2924], [-4366, 1224, 2488], [-2950, 1065, 2484],
    [-2774, 995, 2345], [-2665, 903, 2105], [-2675, 892, 1896],
  ],
];

/** Lauterbrunnen, Muerren, Wengen. The bells hang about 18 m above the ground. */
export const CHURCHES: Vec3[] = [
  [-1996, 814, -3263],
  [-2986, 1669, 236],
  [-1171, 1298, -4900],
];

export const HERDS: Vec3[] = [
  [-2400, 884, 1504], [-2336, 851, 450], [-2208, 837, -224], [-1952, 820, -960], [-1952, 830, -2240],
  [-1824, 789, -2976], [-3232, 1369, 2016], [-3744, 1768, 288], [-4128, 1847, 192], [-3424, 1822, -1408],
  [928, 1862, -1248], [-736, 1322, -4128], [160, 1688, -800], [-3616, 1817, 3552],
];

/** Cable cars with a cabin on the way: both ends of the rope. */
export const CABLEWAYS: [Vec3, Vec3][] = [
  [[-2469, 868, 878], [-3281, 1640, 597]],
  [[-3307, 1645, 602], [-5841, 2680, 156]],
  [[-2097, 806, -3941], [-3343, 1490, -3691]],
  [[-1006, 1286, -4779], [479, 2236, -5557]],
];

/** Hanging glaciers and icefalls that crack and drop seracs. */
export const GLACIERS: Vec3[] = [
  [1676, 3228, 1731], [792, 3389, 2235], [390, 2960, 1893], [2384, 2780, 1029], [1854, 3850, 2500], [1105, 2777, 5002],
  [-708, 2859, 6348],
];

/** Nearest point on a polyline, written into `out`. Returns the distance. */
export function nearestOnLine(line: Vec3[], p: Vec3, out: Vec3): number {
  let best = Infinity;
  for (let i = 0; i + 1 < line.length; i++) {
    const a = line[i];
    const b = line[i + 1];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const t = Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy + (p[2] - a[2]) * dz) / (dx * dx + dy * dy + dz * dz || 1)));
    const x = a[0] + dx * t;
    const y = a[1] + dy * t;
    const z = a[2] + dz * t;
    const d = Math.hypot(p[0] - x, p[1] - y, p[2] - z);
    if (d < best) {
      best = d;
      out[0] = x;
      out[1] = y;
      out[2] = z;
    }
  }
  return best;
}
