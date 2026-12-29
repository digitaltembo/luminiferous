import type { PanoramaShape } from '../layers/panorama.ts';
import type { LoadOptions } from '../types.ts';

/** Google Photo Sphere metadata (GPano XMP), which phones write into photospheres and partial panoramas. */
export function readGPano(bytes: Uint8Array): Map<string, string> {
  const text = new TextDecoder('latin1').decode(bytes.subarray(0, 256 * 1024));
  const found = new Map<string, string>();
  for (const match of text.matchAll(/GPano:(\w+)(?:="([^"]*)"|>([^<]*)<)/g)) found.set(match[1], match[2] ?? match[3]);
  return found;
}

/** Work out how a picture wraps around the viewer. */
export function detectShape(width: number, height: number, meta: Map<string, string>, options: LoadOptions = {}): PanoramaShape {
  const aspect = width / height, turn = 2 * Math.PI;
  const requested = options.horizontalFov && (options.horizontalFov * Math.PI) / 180;
  const number = (key: string) => { const value = Number(meta.get(key)); return Number.isFinite(value) && value > 0 ? value : undefined; };
  const fullWidth = number('FullPanoWidthPixels'), fullHeight = number('FullPanoHeightPixels');
  const equirectangular = (): PanoramaShape => {
    if (fullWidth && fullHeight && !requested) {
      const cropWidth = number('CroppedAreaImageWidthPixels') ?? width, cropHeight = number('CroppedAreaImageHeightPixels') ?? height;
      const top = number('CroppedAreaTopPixels') ?? 0;
      return { projection: 'equirectangular', width: Math.min(turn, (turn * cropWidth) / fullWidth), height: Math.min(Math.PI, (Math.PI * cropHeight) / fullHeight), top: (Math.PI * top) / fullHeight };
    }
    const horizontal = requested ?? turn, vertical = Math.min(Math.PI, horizontal / aspect);
    return { projection: 'equirectangular', width: horizontal, height: vertical, top: (Math.PI - vertical) / 2 };
  };
  const cylindrical = (): PanoramaShape => {
    // Without metadata, assume a phone sweep about 60° tall.
    const guess = Math.min(turn, aspect * 2 * Math.tan(Math.PI / 6));
    return { projection: 'cylindrical', width: requested ?? guess };
  };
  if (options.projection === 'equirectangular') return equirectangular();
  if (options.projection === 'cylindrical') return cylindrical();
  if (options.projection === 'flat') return { projection: 'flat', width: requested ?? Math.PI / 3 };
  if (meta.get('ProjectionType') === 'cylindrical') return cylindrical();
  if (meta.has('ProjectionType') || (fullWidth && fullHeight)) return equirectangular();
  if (Math.abs(aspect - 2) < 0.02) return equirectangular();
  if (aspect > 2) return cylindrical();
  return { projection: 'flat', width: requested ?? Math.PI / 3 };
}
