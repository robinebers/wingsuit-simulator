import { el } from './dom';
import { SECTION, SECTION_STEP } from './section-data';

/** Where the line runs, in CSS pixels of the stage. */
export interface SectionBox {
  width: number;
  height: number;
  left: number;
  right: number;
  /** y of the valley floor and y of the exit. */
  ground: number;
  top: number;
}

const NS = 'http://www.w3.org/2000/svg';

function svgLine(cls: string): [SVGSVGElement, SVGPathElement] {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', cls);
  const path = document.createElementNS(NS, 'path');
  svg.append(path);
  return [svg, path];
}

/**
 * The real terrain between the valley floor and the exit as a single hairline, at true scale. Loading draws it from
 * left to right; the undrawn part stays faintly visible so that the way to go can be read off the mountain.
 */
export class Section {
  readonly el: HTMLElement;
  private readonly paths: SVGPathElement[];
  private readonly svgs: SVGSVGElement[];
  private readonly mask: HTMLElement;
  private readonly unmask: HTMLElement;
  private box: SectionBox = { width: 0, height: 0, left: 0, right: 0, ground: 0, top: 0 };
  private xs = new Float32Array(0);
  private ys = new Float32Array(0);
  private hs = new Float32Array(0);
  /** Pen position and elevation after the last `draw`. */
  x = 0;
  y = 0;
  elevation = SECTION[0];

  constructor() {
    const [faint, faintPath] = svgLine('faint');
    const [drawn, drawnPath] = svgLine('drawn');
    this.unmask = el('unmask', drawn);
    this.mask = el('mask', this.unmask);
    this.el = el('section', faint, this.mask);
    this.svgs = [faint, drawn];
    this.paths = [faintPath, drawnPath];
  }

  /** Fits the line into the box so that it ends at the exit's elevation in the top right corner. */
  layout(box: SectionBox, exitElevation: number): void {
    this.box = box;
    let tip = SECTION.findIndex((h) => h >= exitElevation);
    if (tip < 0) tip = SECTION.length - 1;
    // Same scale both ways. The floor sits on the ground line, so the scale follows from the climb alone.
    const span = box.right - box.left;
    let start = 0;
    let scale = 1;
    for (let base = SECTION[0], i = 0; i < 4; i++) {
      scale = (box.ground - box.top) / Math.max(1, exitElevation - base);
      start = Math.max(0, tip - Math.round(span / scale / SECTION_STEP));
      base = Math.min(...SECTION.slice(start, tip + 1));
    }
    const base = Math.min(...SECTION.slice(start, tip + 1));
    const n = tip - start + 1;
    // One extra point at the far left keeps the line running along the floor on screens wider than the data.
    this.xs = new Float32Array(n + 1);
    this.ys = new Float32Array(n + 1);
    this.hs = new Float32Array(n + 1);
    for (let i = 0; i <= n; i++) {
      const k = i === 0 ? start : start + i - 1;
      const h = k === tip ? exitElevation : SECTION[k];
      this.xs[i] = i === 0 ? box.left : Math.max(box.left, box.right - (tip - k) * SECTION_STEP * scale);
      this.ys[i] = box.ground - (h - base) * scale;
      this.hs[i] = h;
    }
    let d = '';
    for (let i = 0; i <= n; i++) d += `${i ? 'L' : 'M'}${this.xs[i].toFixed(1)} ${this.ys[i].toFixed(1)}`;
    for (const s of this.svgs) s.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    for (const p of this.paths) p.setAttribute('d', d);
  }

  /** Moves the pen to `progress` (0..1). Transforms only. */
  draw(progress: number): void {
    const { left, right, width } = this.box;
    const x = left + (right - left) * progress;
    let lo = 0;
    let hi = this.xs.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (this.xs[mid] <= x) lo = mid;
      else hi = mid;
    }
    const w = this.xs[hi] - this.xs[lo];
    const f = w > 0 ? Math.min(1, Math.max(0, (x - this.xs[lo]) / w)) : 1;
    this.x = x;
    this.y = this.ys[lo] + (this.ys[hi] - this.ys[lo]) * f;
    this.elevation = this.hs[lo] + (this.hs[hi] - this.hs[lo]) * f;
    this.mask.style.transform = `translate3d(${x - width}px,0,0)`;
    this.unmask.style.transform = `translate3d(${width - x}px,0,0)`;
  }
}
