/** Decoding and encoding pictures, which browsers and Node do differently. */

export interface Pixels { width: number; height: number; /** RGBA, row by row. */ data: Uint8Array | Uint8ClampedArray }

export interface ImageCodec {
  /** Decode, upright. With `maxSize`, shrink to that longer side. */
  decode(bytes: Uint8Array, maxSize?: number): Promise<Pixels>;
  encodeJpeg(pixels: Pixels, quality: number): Promise<Uint8Array>;
}

/** For browsers and workers. */
export const canvasCodec: ImageCodec = {
  async decode(bytes, maxSize = Infinity) {
    const bitmap = await createImageBitmap(new Blob([bytes as Uint8Array<ArrayBuffer>]), { colorSpaceConversion: 'none' });
    const scale = Math.min(1, maxSize / Math.max(bitmap.width, bitmap.height)), width = Math.round(bitmap.width * scale), height = Math.round(bitmap.height * scale);
    const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!;
    context.imageSmoothingQuality = 'high';
    context.drawImage(bitmap, 0, 0, width, height);
    bitmap.close();
    return context.getImageData(0, 0, width, height);
  },
  async encodeJpeg({ width, height, data }, quality) {
    const canvas = new OffscreenCanvas(width, height);
    canvas.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(data), width, height), 0, 0);
    return new Uint8Array(await (await canvas.convertToBlob({ type: 'image/jpeg', quality })).arrayBuffer());
  },
};
