import type { TerrainExport, TerrainOptions } from './build.ts';

/** `buildTerrain` for browsers, off the main thread so that the page stays responsive. */
export async function buildTerrainInWorker(photos: ArrayLike<File | { file: File; hike?: string }>, { onProgress, onWarning, signal, ...options }: Omit<TerrainOptions, 'fetchBytes'> = {}): Promise<TerrainExport> {
  signal?.throwIfAborted();
  const files = await Promise.all(Array.from(photos, async (photo) => {
    const { file, hike } = photo instanceof File ? { file: photo, hike: undefined } : photo;
    return { name: file.name, bytes: new Uint8Array(await file.arrayBuffer()), hike };
  }));
  const worker = createWorker();
  try {
    return await new Promise((resolve, reject) => {
      signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
      worker.onerror = (event) => reject(new Error(event.message || 'The worker could not start. If this page has been open for a while, it may have been updated since: reload it and try again.'));
      worker.onmessage = ({ data }) => {
        if (data.progress) onProgress?.(data.progress);
        else if (data.warning) onWarning?.(data.warning);
        else if (data.result) resolve(data.result);
        else reject(new Error(data.error));
      };
      worker.postMessage({ photos: files, options }, files.map((file) => file.bytes.buffer));
    });
  } finally { worker.terminate(); }
}

function createWorker(): Worker {
  const moduleUrl = import.meta.url;
  if (/^https?:/.test(moduleUrl) && new URL(moduleUrl).origin !== globalThis.location?.origin) {
    // Loaded from a CDN: only a worker from this origin may start, but it can import from there.
    const scriptUrl = URL.createObjectURL(new Blob([`import ${JSON.stringify(new URL('./worker.js', moduleUrl).href)};`], { type: 'text/javascript' }));
    const worker = new Worker(scriptUrl, { type: 'module' });
    setTimeout(() => URL.revokeObjectURL(scriptUrl), 60000);
    return worker;
  }
  return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
}
