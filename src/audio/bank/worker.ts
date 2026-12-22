import { paintRooms, type Rooms } from './rooms';
import { SOUNDS, type SoundName } from './sounds';
import { paintThunder, type Strike, type Thunder } from './thunder';

/** Everything that is painted once at the start. */
export interface Bank {
  sounds: Record<SoundName, Float32Array[]>;
  rooms: Rooms;
}
export type Order = { id: number; bank: true } | { id: number; strike: Strike };
export type Delivery = { id: number; result: Bank | Thunder };

export function paintBank(): Bank {
  const sounds = Object.fromEntries(
    Object.entries(SOUNDS).map(([name, paint]) => [name, paint()]),
  ) as Bank['sounds'];
  return { sounds, rooms: paintRooms() };
}

/** Paints off the main thread and hands the memory over. */
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = (e: MessageEvent<Order>) => {
    const order = e.data;
    const send = (result: Bank | Thunder, memory: Float32Array[]): void =>
      self.postMessage({ id: order.id, result } satisfies Delivery, { transfer: memory.map((a) => a.buffer as ArrayBuffer) });
    if ('strike' in order) {
      const thunder = paintThunder(order.strike);
      send(thunder, thunder.channels);
    } else {
      const bank = paintBank();
      const { summit, valley, rock } = bank.rooms;
      send(bank, [...Object.values(bank.sounds).flat(), ...rock, summit.re, summit.im, valley.re, valley.im]);
    }
  };
}
