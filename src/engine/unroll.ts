/**
 * Writes out short loops with a fixed count. Safari's engine counts the rounds of every loop in memory, so that none can run for ever. That
 * keeps Metal from unrolling it and from holding in registers what the loop indexes, and some of our shaders took twice as long.
 * Only loops of the form `for (var i = 0; i < 4; i++)` or with `i += 2` are taken.
 */

/** Loops with more rounds stay. */
const MOST = 64;
const HEAD = /\bfor\s*\(\s*var\s+(\w+)\s*=\s*([^;]+);\s*\1\s*(<=?)\s*([^;]+);\s*\1\s*(?:\+\+|\+=\s*([^;){]+))\s*\)\s*\{/g;

export function unroll(source: string): string {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');
  const known = new Map<string, string>();
  for (const [, name, type = '', value, suffix] of code.matchAll(/\bconst\s+(\w+)\s*(?::\s*([iu])32)?\s*=\s*(-?\d+)([iu]?)\s*;/g)) known.set(name, value + (type || suffix));
  return share(write(code, known));
}

/** Rounds of a loop that share one count of Safari's. */
const SHARED = 4;
/** Longer bodies stay as they are. */
const LONGEST = 9000;
/** Puts four rounds behind each other in every innermost loop that is left. */
function share(code: string): string {
  let out = '', at = 0;
  const next = /\bfor\s*\(/g;
  for (let m: RegExpExecArray | null; (m = next.exec(code)); ) {
    const open = next.lastIndex, close = closing(code, open, '(', ')'), start = code.indexOf('{', close) + 1, end = closing(code, start);
    const body = code.slice(start, end), head = code.slice(open, close).split(';');
    out += code.slice(at, start);
    if (/\b(?:for|while|loop)\b/.test(body)) { at = next.lastIndex = start; continue; }
    const round = body.length < LONGEST && head.length === 3 ? straight(body, 'continue') : undefined;
    out += round === undefined ? body : Array.from({ length: SHARED }, () => `{${round}}`).join(` ${head[2]}; if (!(${head[1]})) { break; }\n`);
    at = next.lastIndex = end;
  }
  return out + code.slice(at);
}

function write(code: string, known: Map<string, string>): string {
  let out = '', at = 0;
  HEAD.lastIndex = 0;
  for (let m: RegExpExecArray | null; (m = HEAD.exec(code)); ) {
    const start = HEAD.lastIndex, end = closing(code, start), name = m[1];
    const body = write(code.slice(start, end), known), rounds = values(m, known);
    const round = rounds && !changes(body, name) ? straight(body) : undefined;
    out += code.slice(at, m.index);
    if (!round) out += `${m[0]}${body}}`;
    else if (round.includes(STOP)) out += `{ var more = true; ${rounds!.map((v) => `if (more) { let ${name} = ${v}; ${round.replaceAll(STOP, 'more = false;')}}`).join('\n')}}`;
    else out += `{${rounds!.map((v) => `{ let ${name} = ${v}; ${round}}`).join('\n')}}`;
    at = HEAD.lastIndex = end + 1;
  }
  return out + code.slice(at);
}

/** What the variable is in every round, as literals, if the loop's head tells it. */
function values([, , from, compare, to, step]: RegExpExecArray, known: Map<string, string>): string[] | undefined {
  const parts = [from, to, step ?? '1'].map((t) => /^(-?\d+)([iu]?)$/.exec(known.get(t.trim()) ?? t.trim()));
  if (parts.some((p) => !p)) return undefined;
  const [a, b, by] = parts.map((p) => Number(p![1]));
  const kind = parts[0]![2] || 'i', list: string[] = [];
  for (let v = a; compare === '<' ? v < b : v <= b; v += by) if (list.push(`${v}${kind}`) > MOST) return undefined;
  return list;
}

const changes = (body: string, name: string) => new RegExp(`\\b${name}\\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\\b${name}\\s*(?:\\+\\+|--)|&\\s*${name}\\b`).test(body);

const STOP = '@stop';
/** The body without jumps: what follows an `if` that ends with one goes into its `else`. Nothing if a jump stands anywhere else. */
function straight(body: string, jumps = 'break|continue'): string | undefined {
  // What belongs to inner loops and switches is skipped, but `continue` in a switch belongs to this loop.
  const next = new RegExp(`\\b(?:for|while|loop|switch)\\b[^{]*\\{|\\bif\\s*\\(|\\b(?:${jumps})\\b|\\{`, 'g'), any = new RegExp(`\\b(?:${jumps})\\b`);
  for (let m: RegExpExecArray | null; (m = next.exec(body)); ) {
    if (!/[({]$/.test(m[0])) return undefined;
    const open = m[0].endsWith('(') ? body.indexOf('{', closing(body, next.lastIndex, '(', ')')) + 1 : next.lastIndex;
    const end = closing(body, open), inside = body.slice(open, end);
    next.lastIndex = end + 1;
    if (/^(?:for|while|loop)/.test(m[0]) || !(m[0].startsWith('switch') ? /\bcontinue\b/ : any).test(inside)) continue;
    const jump = new RegExp(`^([\\s\\S]*)\\b(${jumps})\\s*;\\s*$`).exec(inside), before = body.slice(0, m.index), after = body.slice(end + 1);
    if (!m[0].startsWith('if') || !jump || /\belse\s*$/.test(before) || /^\s*else\b/.test(after)) return straight(inside, jumps) === inside ? straightFrom(body, end + 1, jumps) : undefined;
    const rest = straight(after, jumps), first = straight(jump[1], jumps);
    if (rest === undefined || first !== jump[1]) return undefined;
    return `${body.slice(0, open)}${first}${jump[2] === 'break' ? STOP : ''}} else {${rest}}`;
  }
  return body;
}
function straightFrom(body: string, at: number, jumps: string): string | undefined {
  const rest = straight(body.slice(at), jumps);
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
