import { buildTerrain, type PhotoFile, type TerrainOptions } from './build.ts';
import { download, maxAge } from './download.ts';
import { canvasCodec } from './images.ts';

/** Keeps map data in the browser, so that the next build of the same area does not fetch it again. */
async function cachingFetch(): Promise<(url: string) => Promise<Uint8Array | null>> {
  // Not available in private windows of some browsers, nor on insecure pages.
  const cache = await globalThis.caches?.open('luminiferous-terrain').catch(() => undefined);
  if (!cache) return (url) => download(url);
  return async (url) => {
    const known = await cache.match(url), age = Date.now() - Number(known?.headers.get('x-stored') ?? 0);
    if (known && age < maxAge(url)) return known.status === 204 ? null : new Uint8Array(await known.arrayBuffer());
    const bytes = await download(url);
    const answer = new Response(bytes as Uint8Array<ArrayBuffer> | null, { status: bytes ? 200 : 204, headers: { 'x-stored': String(Date.now()) } });
    await cache.put(url, answer).catch(() => {}); // the browser's storage may be full
    return bytes;
  };
}

const scope = globalThis as unknown as { onmessage: ((event: MessageEvent) => void) | null; postMessage(message: unknown): void };
scope.onmessage = async ({ data }: MessageEvent<{ photos: PhotoFile[]; options: TerrainOptions }>) => {
  try {
    const result = await buildTerrain(data.photos, canvasCodec, { ...data.options, fetchBytes: await cachingFetch(), onProgress: (progress) => scope.postMessage({ progress }), onWarning: (warning) => scope.postMessage({ warning }) });
    scope.postMessage({ result });
  } catch (error) {
    scope.postMessage({ error: (error as Error).message });
  }
};
