import { tasks, type TaskInput, type TaskName, type TaskResult } from './tasks.ts';

export interface Runner {
  /** How many tasks are worth having in flight at once. */
  readonly concurrency: number;
  run<K extends TaskName>(name: K, input: TaskInput<K>, onEvent?: (e: any) => void): Promise<TaskResult<K>>;
  destroy(): void;
}

/** Runs tasks on the calling thread: for Node, tests, and environments without module workers. */
export class InlineRunner implements Runner {
  readonly concurrency = 1;
  async run<K extends TaskName>(name: K, input: TaskInput<K>, onEvent: (e: any) => void = () => {}): Promise<TaskResult<K>> {
    await new Promise((r) => setTimeout(r)); // let the UI breathe between tasks
    return (tasks[name] as (i: TaskInput<K>, e: (x: any) => void) => TaskResult<K>)(input, onEvent);
  }
  destroy(): void {}
}

interface Job { name: TaskName; input: unknown; onEvent?: (e: any) => void; resolve(v: any): void; reject(e: Error): void }

export function defaultWorker(): Worker {
  const moduleUrl = import.meta.url;
  if (/^https?:/.test(moduleUrl) && new URL(moduleUrl).origin !== globalThis.location?.origin) {
    // Loaded from a CDN. Browsers refuse to start a worker from another origin, but a local one may import from there.
    // (Going through `moduleUrl` keeps bundlers from treating this as a second copy of the worker.)
    const script = `import ${JSON.stringify(new URL('./worker.js', moduleUrl).href)};`;
    const scriptUrl = URL.createObjectURL(new Blob([script], { type: 'text/javascript' }));
    const worker = new Worker(scriptUrl, { type: 'module' });
    setTimeout(() => URL.revokeObjectURL(scriptUrl), 60000);
    return worker;
  }
  return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
}

export class WorkerRunner implements Runner {
  readonly concurrency: number;
  private create: () => Worker;
  private idle: Worker[] = [];
  private busy = new Map<Worker, Job>();
  private queue: Job[] = [];

  constructor(size = Math.max(1, (globalThis.navigator?.hardwareConcurrency ?? 4) - 1), create: () => Worker = defaultWorker) {
    this.concurrency = size;
    this.create = create;
  }

  run<K extends TaskName>(name: K, input: TaskInput<K>, onEvent?: (e: any) => void): Promise<TaskResult<K>> {
    return new Promise((resolve, reject) => {
      this.queue.push({ name, input, onEvent, resolve, reject });
      this.pump();
    });
  }

  private spawn(): Worker {
    const worker = this.create();
    worker.onmessage = ({ data }) => {
      const job = this.busy.get(worker);
      if (!job) return;
      if ('event' in data) { job.onEvent?.(data.event); return; }
      this.busy.delete(worker);
      this.idle.push(worker);
      if ('error' in data) job.reject(new Error(data.error)); else job.resolve(data.result);
      this.pump();
    };
    worker.onerror = (event) => {
      const job = this.busy.get(worker);
      this.busy.delete(worker);
      worker.terminate();
      job?.reject(new Error(`Reconstruction worker failed: ${event.message || 'could not load the worker script'}`));
      this.pump();
    };
    return worker;
  }

  private pump() {
    while (this.queue.length && (this.idle.length || this.busy.size < this.concurrency)) {
      const job = this.queue.shift()!;
      const worker = this.idle.pop() ?? this.spawn();
      this.busy.set(worker, job);
      worker.postMessage({ name: job.name, input: job.input });
    }
  }

  destroy(): void {
    const reason = new DOMException('Reconstruction cancelled', 'AbortError');
    for (const pending of [...this.busy.values(), ...this.queue]) pending.reject(reason as unknown as Error);
    for (const worker of [...this.idle, ...this.busy.keys()]) worker.terminate();
    this.idle = []; this.queue = []; this.busy.clear();
  }
}
