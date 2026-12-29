/** Overpass turns away programs that do not say what they are. Browsers do that by themselves. */
const headers = 'window' in globalThis || 'WorkerGlobalScope' in globalThis ? undefined : { 'user-agent': 'luminiferous-terrain' };

const DAY = 86400000;
/** How long to keep an answer, in milliseconds. Trails change more often than mountains. */
export const maxAge = (url: string): number => (/\/interpreter\?/.test(url) ? 7 : 180) * DAY;

/** Null when there is no such file. Tries again when a server is busy. */
export async function download(url: string, signal?: AbortSignal): Promise<Uint8Array | null> {
  for (let attempt = 0; ; attempt++) {
    const response = await fetch(url, { signal, headers }).catch((error) => { signal?.throwIfAborted(); if (attempt === 3) throw error; return null; });
    if (response?.ok) return new Uint8Array(await response.arrayBuffer());
    if (response?.status === 404 || response?.status === 204) return null;
    // Only a busy or failing server is worth asking again.
    if (attempt === 3 || (response && response.status < 500 && response.status !== 429)) throw new Error(`${new URL(url).host} answered ${response?.status}`);
    await new Promise((resolve) => setTimeout(resolve, 1000 * 3 ** attempt));
  }
}
