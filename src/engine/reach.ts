/** Finds the resources that an entry point of a WGSL module can reach. */

/** `sampleType viewDimension` or `access viewDimension` of a texture: what Metal has one C++ class for. */
export type TextureKind = string;

const NAME = /^(?:@\w+(?:\((?:[^()]|\([^()]*\))*\))?\s*)*(?:fn|struct|alias|const|override|var(?:\s*<[^>]*>)?)\s+(\w+)/;
const BINDING = /@group\((\d+)\)\s*@binding\((\d+)\)|@binding\((\d+)\)\s*@group\((\d+)\)/;

export class Reach {
  private declarations = new Map<string, string>();
  private found = new Map<string, Set<string>>();

  constructor(code: string) {
    const text = code.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '');
    let depth = 0, from = 0;
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      if (c === 123) depth++; // {
      else if ((c === 125 && --depth === 0) || (c === 59 && !depth)) { // } ;
        const part = text.slice(from, i + 1).trim();
        const name = part.match(NAME)?.[1];
        if (name) this.declarations.set(name, part);
        from = i + 1;
      }
    }
  }

  /** Every `group.binding` that `entry` uses, directly or through other functions. Without a name it is the only one of its stage. */
  bindings(entry: string | undefined, stage: 'vertex' | 'fragment' | 'compute'): Set<string> {
    entry ??= [...this.declarations].find(([, d]) => new RegExp(`^(?:@[^@{]*)*@${stage}\\b`).test(d))![0];
    let out = this.found.get(entry);
    if (out) return out;
    this.found.set(entry, (out = new Set()));
    const seen = new Set<string>(), open = [entry];
    for (let n = open.pop(); n !== undefined; n = open.pop()) {
      const d = this.declarations.get(n);
      if (!d || seen.has(n)) continue;
      seen.add(n);
      const b = d.match(BINDING);
      if (b) out.add(b[1] ? `${b[1]}.${b[2]}` : `${b[4]}.${b[3]}`);
      open.push(...d.match(/[A-Za-z_]\w*/g)!);
    }
    return out;
  }
}

/** Metal's class for a layout entry, undefined for buffers and samplers. */
export function textureKind(e: GPUBindGroupLayoutEntry): TextureKind | undefined {
  if (e.texture) {
    const s = e.texture.sampleType ?? 'float';
    return `${s === 'unfilterable-float' ? 'float' : s} ${e.texture.viewDimension ?? '2d'}${e.texture.multisampled ? ' multisampled' : ''}`;
  }
  if (e.storageTexture) {
    const f = e.storageTexture.format;
    return `${e.storageTexture.access ?? 'write-only'} ${f.endsWith('uint') ? 'uint' : f.endsWith('sint') ? 'sint' : 'float'} ${e.storageTexture.viewDimension ?? '2d'}`;
  }
}
