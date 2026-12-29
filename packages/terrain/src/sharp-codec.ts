import sharp from 'sharp';
import type { ImageCodec } from './images.ts';

/** For Node. */
export const sharpCodec: ImageCodec = {
  async decode(bytes, maxSize) {
    let image = sharp(bytes).rotate();
    if (maxSize) image = image.resize(maxSize, maxSize, { fit: 'inside', withoutEnlargement: true });
    const { data, info } = await image.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    return { width: info.width, height: info.height, data };
  },
  async encodeJpeg({ width, height, data }, quality) {
    return sharp(data, { raw: { width, height, channels: 4 } }).removeAlpha().jpeg({ quality: Math.round(quality * 100), mozjpeg: true }).toBuffer();
  },
};
