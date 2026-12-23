/**
 * Phones close a page that takes too much memory, and Safari counts what is on the GPU as part of the page. So on a phone the maps of the
 * far land have half the resolution, which its screen cannot show anyway. ?lean=1 and ?lean=0 choose by hand.
 */
const asked = new URLSearchParams(globalThis.location?.search ?? '').get('lean');
export const LEAN = asked ? asked !== '0' : !!globalThis.matchMedia?.('(pointer: coarse)').matches;
