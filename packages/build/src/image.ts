import { parseExif } from './exif.ts';
import type { DecodedPhoto } from './types.ts';

export interface DecodeOptions {
  /** Longer side of the decoded pixels. Default 1600. */
  maxSize?: number;
  /** Focal length in pixels at original resolution; overrides EXIF. */
  focal?: number;
  /** Keep a JPEG copy at this size for viewers; 0 disables. Default 1600. */
  pictureSize?: number;
}

/** Decode a picture file, upright, with its focal length from EXIF when present. Browser only. */
export async function decodePhoto(file: Blob, opt: DecodeOptions = {}): Promise<DecodedPhoto> {
  const name = (file as File).name ?? 'photo';
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }).catch(() => { throw new Error(`Cannot decode "${name}". This browser may not support its format.`); });
  const { width: W, height: H } = bitmap;
  const draw = (maxSize: number) => {
    const scale = Math.min(1, maxSize / Math.max(W, H));
    const canvas = new OffscreenCanvas(Math.round(W * scale), Math.round(H * scale));
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return { canvas, ctx };
  };
  const { canvas, ctx } = draw(opt.maxSize ?? 1600);
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const picSize = opt.pictureSize ?? 1600;
  let image: DecodedPhoto['image'];
  if (picSize > 0) {
    const pic = picSize === (opt.maxSize ?? 1600) ? canvas : draw(picSize).canvas;
    const blob = await pic.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
    image = { mime: 'image/jpeg', bytes: new Uint8Array(await blob.arrayBuffer()) };
  }
  bitmap.close();
  const exif = parseExif(new Uint8Array(await file.slice(0, 256 * 1024).arrayBuffer()));
  const original = opt.focal ?? exif?.focalPixels(W, H);
  return {
    name, width: canvas.width, height: canvas.height, rgba, image,
    focal: original && (original * canvas.width) / W,
    cameraKey: exif ? [exif.make, exif.model, exif.lens].join('|') : undefined,
  };
}
