import { starburst } from './starburst';
import { toHalf } from './half';

// The transform takes about 0.1 s. Off the main thread nobody notices.
const texels = toHalf(starburst());
(self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(texels, [texels.buffer]);
