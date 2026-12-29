import { tasks, type TaskName } from './tasks.ts';

/** Collect the transferable buffers of a result so large arrays are moved, not copied. */
function buffers(value: unknown, out = new Set<ArrayBuffer>()): Set<ArrayBuffer> {
  if (ArrayBuffer.isView(value)) { if (value.buffer instanceof ArrayBuffer) out.add(value.buffer); } else if (value && typeof value === 'object') for (const child of Object.values(value)) buffers(child, out);
  return out;
}

const scope = globalThis as unknown as { onmessage: (e: MessageEvent) => void; postMessage(m: unknown, t?: Transferable[]): void };
scope.onmessage = ({ data }: MessageEvent<{ name: TaskName; input: any }>) => {
  try {
    const result = (tasks[data.name] as (i: any, emit: (e: unknown) => void) => unknown)(data.input, (event) => scope.postMessage({ event }));
    scope.postMessage({ result }, [...buffers(result)]);
  } catch (e) {
    scope.postMessage({ error: e instanceof Error ? e.stack ?? e.message : String(e) });
  }
};
