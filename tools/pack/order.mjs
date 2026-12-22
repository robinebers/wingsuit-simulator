// Triangle order for packing: every triangle next to the ones before it, so that corners repeat and new vertices lie close to known ones.

/** The corners of a triangle mesh in a new order of triangles. Each one keeps its turning direction. */
export function reorder(corners) {
  const n = corners.length / 3, around = new Map(), done = new Uint8Array(n), out = new corners.constructor(corners.length);
  const edge = (a, b) => a * 2 ** 26 + b;
  for (let t = 0; t < n; t++) for (let k = 0; k < 3; k++) {
    const e = edge(corners[t * 3 + k], corners[t * 3 + ((k + 1) % 3)]);
    if (!around.has(e)) around.set(e, []);
    around.get(e).push(t);
  }
  let at = 0;
  const open = [];
  /** Writes a triangle so that the shared edge comes first, and queues its neighbours. */
  const put = (t, first) => {
    done[t] = 1;
    const c = [0, 1, 2].map((k) => corners[t * 3 + ((first + k) % 3)]);
    out.set(c, at);
    at += 3;
    open.push([c[0], c[2]], [c[2], c[1]]);
  };
  for (let seed = 0; seed < n; seed++) {
    if (done[seed]) continue;
    put(seed, 0);
    while (open.length) {
      const [a, b] = open.pop();
      // The neighbour walks along a shared edge the other way round.
      const t = around.get(edge(a, b))?.find((q) => !done[q]) ?? -1;
      if (t < 0) continue;
      put(t, [0, 1, 2].find((k) => corners[t * 3 + k] === a && corners[t * 3 + ((k + 1) % 3)] === b));
    }
  }
  return out;
}
