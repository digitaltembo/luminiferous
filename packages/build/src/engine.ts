import { Gpu } from './gpu.ts';
import { InlineRunner, WorkerRunner, type Runner } from './runner.ts';

/** Where the work runs. */
export interface EngineOptions {
  /** `false` forces the CPU; pass a `GPU` object to use one other than `navigator.gpu`. */
  gpu?: boolean | GPU;
  /** Number of workers, or 0 to run on the calling thread. */
  workers?: number;
  /** Override how workers are created, for bundlers that cannot follow `new URL('./worker.js', import.meta.url)`. */
  createWorker?: () => Worker;
  signal?: AbortSignal;
}

/** Sets up the GPU and workers for one job, and always cleans up after it. */
export async function withEngine<T>({ gpu: choice, workers, createWorker, signal }: EngineOptions, work: (gpu: Gpu | null, runner: Runner) => Promise<T>): Promise<T> {
  signal?.throwIfAborted();
  const gpu = choice === false ? null : await Gpu.create(typeof choice === 'object' ? choice : undefined);
  const runner: Runner = workers !== 0 && typeof Worker !== 'undefined' ? new WorkerRunner(workers, createWorker) : new InlineRunner();
  const onAbort = () => runner.destroy();
  signal?.addEventListener('abort', onAbort);
  try {
    return await work(gpu, runner);
  } catch (error) {
    signal?.throwIfAborted();
    throw error;
  } finally {
    signal?.removeEventListener('abort', onAbort);
    runner.destroy();
    gpu?.destroy();
  }
}
