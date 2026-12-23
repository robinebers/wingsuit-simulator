/**
 * Writes out short loops with a fixed count. Safari's engine counts the rounds of every loop in memory, so that none can run for ever. That
 * keeps Metal from unrolling it and from holding in registers what the loop indexes, and some of our shaders took three times as long.
 */

/** Longest result, in characters. Larger loops do enough per round not to feel the counter. */
const LONGEST = 24000;
const HEAD = /\bfor\s*\(\s*var\s+(\w+)\s*=\s*([^;]+);\s*\1\s*(<=?)\s*([^;]+);\s*\1\s*(?:\+\+|\+=\s*([^;){]+))\s*\)\s*\{/g;

export function unroll(source: string): string {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');
  const known = new Map<string, string>();
  for (const [, name, value] of code.matchAll(/\bconst\s+(\w+)\s*(?::\s*[iuf]32)?\s*=\s*(-?[\d.]+[iuf]?)\s*;/g)) known.set(name, value);
  return write(code, known);
}

function write(code: string, known: Map<string, string>): string {
  let out = '', at = 0;
  HEAD.lastIndex = 0;
  for (let m: RegExpExecArray | null; (m = HEAD.exec(code)); ) {
    const start = HEAD.lastIndex, end = closing(code, start);
    const body = write(code.slice(start, end), known);
    const rounds = values(m, known);
    out += code.slice(at, m.index);
    out += rounds && rounds.length * body.length < LONGEST && free(body, m[1]) ? `{${rounds.map((v) => `{ let ${m![1]} = ${v}; ${body}}`).join('\n')}}` : `${m[0]}${body}}`;
    at = HEAD.lastIndex = end + 1;
  }
  return out + code.slice(at);
}

/** What the variable is in every round, as literals, if that can be told from the loop's head. */
function values([, , from, compare, to, step]: RegExpExecArray, known: Map<string, string>): string[] | undefined {
  const parts = [from, to, step ?? '1'].map((t) => /^(-?[\d.]+)([iuf]?)$/.exec(known.get(t.trim()) ?? t.trim()));
  if (parts.some((p) => !p)) return undefined;
  const [a, b, by] = parts.map((p) => Number(p![1]));
  const kind = parts[0]![2] || (parts[0]![1].includes('.') ? 'f' : 'i'), list: string[] = [];
  for (let v = a; compare === '<' ? v < b : v <= b; v += by) if (list.push(`${v}${kind}`) > 64) return undefined;
  return list;
}

/** Whether the rounds can stand one after the other: nothing jumps between them or changes the variable. */
function free(body: string, name: string): boolean {
  if (new RegExp(`\\b${name}\\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\\b${name}\\s*(?:\\+\\+|--)|&\\s*${name}\\b`).test(body)) return false;
  // What is left inside of other loops and switches is theirs.
  for (let m: RegExpExecArray | null, inner = /\b(?:for|while|loop|switch)\b[^{]*\{|\b(?:break|continue)\b/g; (m = inner.exec(body)); ) {
    if (!m[0].endsWith('{')) return false;
    inner.lastIndex = closing(body, inner.lastIndex) + 1;
  }
  return true;
}

/** Where the block ends that began just before `at`. */
function closing(code: string, at: number): number {
  for (let depth = 1; ; at++) {
    const c = code[at];
    if (c === '{') depth++;
    else if (c === '}' && !--depth) return at;
    else if (c === undefined) throw new Error('A block in a shader does not end');
  }
}
