import type { Strike, Thunder } from './thunder';
import type { Bank, Delivery, Order } from './worker';

/**
 * Orders sounds from the worker that paints them. The bank is ordered at once, so it is usually ready before the first click
 * allows any sound. Thunder is painted per flash: its own sound needs seconds to arrive, which is plenty of time.
 */
export class Painter {
  readonly bank: Promise<Bank>;
  private readonly worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  private readonly waiting = new Map<number, { resolve: (r: never) => void; reject: (e: Error) => void }>();
  private next = 0;

  constructor() {
    this.worker.onmessage = (e: MessageEvent<Delivery>) => {
      this.waiting.get(e.data.id)?.resolve(e.data.result as never);
      this.waiting.delete(e.data.id);
    };
    this.worker.onerror = (e) => {
      for (const w of this.waiting.values()) w.reject(new Error(e.message || 'the sound worker failed'));
      this.waiting.clear();
    };
    this.bank = this.order<Bank>((id) => ({ id, bank: true }));
    // Whoever waits for the bank hears about a failure. Nobody waiting yet is no reason for an unhandled rejection.
    this.bank.catch(() => {});
  }

  private order<T>(make: (id: number) => Order): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const id = this.next++;
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage(make(id));
    });
  }

  thunder(strike: Strike): Promise<Thunder> {
    return this.order<Thunder>((id) => ({ id, strike }));
  }

  dispose(): void {
    this.worker.terminate();
    this.waiting.clear();
  }
}
