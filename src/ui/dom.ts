/** Creates an element with a class and optional children or text. */
export function el(cls: string, ...children: (Node | string)[]): HTMLElement {
  const e = document.createElement('div');
  e.className = cls;
  e.append(...children);
  return e;
}

/** 'Press {Space} to jump' with the key wrapped in <b>. */
export function keyed(text: string): Node[] {
  return text.split(/[{}]/).map((part, i) => {
    if (i % 2 === 0) return document.createTextNode(part);
    const b = document.createElement('b');
    b.textContent = part;
    return b;
  });
}

/** A text node that is only written to when its content really changes. */
export class Line {
  readonly node = document.createTextNode('');
  private shown = '';
  set(text: string): void {
    if (text !== this.shown) this.node.data = this.shown = text;
  }
}

/**
 * A number, right aligned in a box for a fixed count of digits. The typeface gives every tabular digit the same width at
 * every weight, so neither the value nor the weight can move anything, and one text node is all it takes. The inner box
 * is a layout island (see .run in ui.css): a new digit never makes the browser look at anything else.
 */
export class Figure {
  readonly el: HTMLElement;
  private readonly line = new Line();
  private weight = 0;

  constructor(cls: string) {
    this.el = el(`fig ${cls}`, el('run', this.line.node));
  }

  set(value: number): void {
    this.line.set(String(value));
  }

  setWeight(weight: number): void {
    if (weight !== this.weight) this.el.style.fontWeight = String((this.weight = weight));
  }
}
