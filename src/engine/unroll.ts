/**
 * Writes out short loops with a fixed count. Safari's engine counts the rounds of every loop in memory, so that none can run for ever. That
 * keeps Metal from unrolling it and from holding in registers what the loop indexes, and some of our shaders took twice as long.
 */

/** Longest result, in characters. Larger loops do enough per round not to feel the counter, and would take long to compile. */
const LONGEST = 6000;
const MOST = 64;
const LOOP = /\b(?:for|while|loop)\b/;
const HEAD = /\bfor\s*\(\s*var\s+(\w+)\s*=\s*([^;]+);\s*\1\s*(<=?)\s*([^;]+);\s*\1\s*(?:\+\+|\+=\s*([^;){]+))\s*\)\s*\{/g;

export function unroll(source: string): string {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');
  const known = new Map<string, string>();
  for (const [, name, value] of code.matchAll(/\bconst\s+(\w+)\s*(?::\s*[iuf]32)?\s*=\s*(-?[\d.]+[iuf]?)\s*;/g)) known.set(name, value);
  const first = write(code, known), keep = [...first.matchAll(/\bfn\s+(\w+)[^{]*\{/g)].filter((m) => LOOP.test(first.slice(m.index + m[0].length, closing(first, m.index + m[0].length))));
  return keep.length ? write(code, known, new RegExp(`\\b(?:${keep.map((m) => m[1]).join('|')})\\s*\\(`)) : first;
}

/** `keep` finds calls of functions that have a loop left. A loop with jumps around one stays as it is: written out, the one in the BC7 encoder took a quarter longer. */
function write(code: string, known: Map<string, string>, keep?: RegExp): string {
  let out = '', at = 0;
  HEAD.lastIndex = 0;
  for (let m: RegExpExecArray | null; (m = HEAD.exec(code)); ) {
    const start = HEAD.lastIndex, end = closing(code, start), name = m[1];
    const body = write(code.slice(start, end), known, keep), rounds = values(m, known);
    const round = rounds && !changes(body, name) ? straight(body) : undefined;
    out += code.slice(at, m.index);
    if (!round || rounds!.length * round.length > LONGEST || (round !== body && keep?.test(body))) out += `${m[0]}${body}}`;
    else if (round.includes(STOP)) out += `{ var more = true; ${rounds!.map((v) => `if (more) { let ${name} = ${v}; ${round.replaceAll(STOP, 'more = false;')}}`).join('\n')}}`;
    else out += `{${rounds!.map((v) => `{ let ${name} = ${v}; ${round}}`).join('\n')}}`;
    at = HEAD.lastIndex = end + 1;
  }
  return out + code.slice(at);
}

/** What the variable is in every round, as literals, if the loop's head tells it. */
function values([, , from, compare, to, step]: RegExpExecArray, known: Map<string, string>): string[] | undefined {
  const parts = [from, to, step ?? '1'].map((t) => /^(-?[\d.]+)([iuf]?)$/.exec(known.get(t.trim()) ?? t.trim()));
  if (parts.some((p) => !p)) return undefined;
  const [a, b, by] = parts.map((p) => Number(p![1]));
  const kind = parts[0]![2] || (parts[0]![1].includes('.') ? 'f' : 'i'), list: string[] = [];
  for (let v = a; compare === '<' ? v < b : v <= b; v += by) if (list.push(`${v}${kind}`) > MOST) return undefined;
  return list;
}

const changes = (body: string, name: string) => new RegExp(`\\b${name}\\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\\b${name}\\s*(?:\\+\\+|--)|&\\s*${name}\\b`).test(body);

const STOP = '@stop';
/** The body without jumps: what follows an `if` that ends with one goes into its `else`. Nothing if a jump stands anywhere else. */
function straight(body: string): string | undefined {
  // What belongs to inner loops and switches is skipped.
  const next = /\b(?:for|while|loop|switch)\b[^{]*\{|\bif\s*\(|\b(?:break|continue)\b|\{/g;
  for (let m: RegExpExecArray | null; (m = next.exec(body)); ) {
    if (!/[({]$/.test(m[0])) return undefined;
    const open = m[0].endsWith('(') ? body.indexOf('{', closing(body, next.lastIndex, '(', ')')) + 1 : next.lastIndex;
    const end = closing(body, open), inside = body.slice(open, end);
    next.lastIndex = end + 1;
    if (/^(?:for|while|loop|switch)/.test(m[0]) || !/\b(?:break|continue)\b/.test(inside)) continue;
    const jump = /^([\s\S]*)\b(break|continue)\s*;\s*$/.exec(inside), before = body.slice(0, m.index), after = body.slice(end + 1);
    if (!m[0].startsWith('if') || !jump || /\belse\s*$/.test(before) || /^\s*else\b/.test(after)) return straight(inside) === inside ? straightFrom(body, end + 1) : undefined;
    const rest = straight(after), first = straight(jump[1]);
    if (rest === undefined || first !== jump[1]) return undefined;
    return `${body.slice(0, open)}${first}${jump[2] === 'break' ? STOP : ''}} else {${rest}}`;
  }
  return body;
}
function straightFrom(body: string, at: number): string | undefined {
  const rest = straight(body.slice(at));
  return rest === undefined ? undefined : body.slice(0, at) + rest;
}

/** Where the block ends that began just before `at`. */
function closing(code: string, at: number, open = '{', close = '}'): number {
  for (let depth = 1; ; at++) {
    const c = code[at];
    if (c === open) depth++;
    else if (c === close && !--depth) return at;
    else if (c === undefined) throw new Error('A block in a shader does not end');
  }
}
