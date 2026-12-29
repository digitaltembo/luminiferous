import { buildTerrain, type PhotoFile, type TerrainOptions } from './build.ts';
import { cachingFetch } from './browser-cache.ts';
import { canvasCodec } from './images.ts';

const scope = globalThis as unknown as { onmessage: ((event: MessageEvent) => void) | null; postMessage(message: unknown): void };
scope.onmessage = async ({ data }: MessageEvent<{ photos: PhotoFile[]; options: TerrainOptions }>) => {
  try {
    const result = await buildTerrain(data.photos, canvasCodec, { ...data.options, fetchBytes: await cachingFetch(), onProgress: (progress) => scope.postMessage({ progress }), onWarning: (warning) => scope.postMessage({ warning }) });
    scope.postMessage({ result });
  } catch (error) {
    scope.postMessage({ error: (error as Error).message });
  }
};
