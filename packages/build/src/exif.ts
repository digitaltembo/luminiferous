export interface Exif {
  make?: string;
  model?: string;
  lens?: string;
  focalLength?: number;
  focalLength35?: number;
  /** Focal length in pixels for an image of the given original size, if it can be derived. */
  focalPixels(width: number, height: number): number | undefined;
}

/** Minimal EXIF reader for the tags that help calibrate a camera. Returns null when there is no EXIF block. */
export function parseExif(bytes: Uint8Array): Exif | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let tiff = -1;
  if (bytes.length > 4 && view.getUint16(0) === 0xffd8) {
    for (let marker = 2; marker + 10 < bytes.length && bytes[marker] === 0xff;) {
      const size = view.getUint16(marker + 2);
      if (bytes[marker + 1] === 0xe1 && view.getUint32(marker + 4) === 0x45786966) { tiff = marker + 10; break; }
      if (bytes[marker + 1] === 0xda) break;
      marker += 2 + size;
    }
  }
  if (tiff < 0) return null;
  try {
    const littleEndian = view.getUint16(tiff) === 0x4949;
    const tags = new Map<number, number | string>();
    const readIfd = (ifdOffset: number) => {
      const entryCount = view.getUint16(ifdOffset, littleEndian);
      for (let i = 0; i < entryCount; i++) {
        const entry = ifdOffset + 2 + i * 12, tag = view.getUint16(entry, littleEndian), type = view.getUint16(entry + 2, littleEndian), count = view.getUint32(entry + 4, littleEndian);
        const size = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8][type] ?? 0;
        const value = size * count > 4 ? tiff + view.getUint32(entry + 8, littleEndian) : entry + 8;
        if (type === 2) tags.set(tag, new TextDecoder().decode(bytes.subarray(value, value + count)).replace(/\0.*$/s, '').trim());
        else if (type === 3) tags.set(tag, view.getUint16(value, littleEndian));
        else if (type === 4) tags.set(tag, view.getUint32(value, littleEndian));
        else if (type === 5) tags.set(tag, view.getUint32(value, littleEndian) / view.getUint32(value + 4, littleEndian));
      }
    };
    readIfd(tiff + view.getUint32(tiff + 4, littleEndian));
    const sub = tags.get(0x8769);
    if (typeof sub === 'number') readIfd(tiff + sub);
    const num = (id: number) => { const value = tags.get(id); return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined; };
    const str = (id: number) => { const value = tags.get(id); return typeof value === 'string' ? value : undefined; };
    const focalLength = num(0x920a), focalLength35 = num(0xa405);
    const xRes = num(0xa20e), unit = num(0xa210), exifWidth = num(0xa002);
    return {
      make: str(0x10f), model: str(0x110), lens: str(0xa434), focalLength, focalLength35,
      focalPixels(width, height) {
        // The 35 mm equivalent is defined through the frame diagonal (43.27 mm).
        if (focalLength35) return (focalLength35 / 43.27) * Math.hypot(width, height);
        const mm = unit === 3 ? 10 : unit === 4 ? 1 : unit === 5 ? 0.001 : 25.4;
        if (focalLength && xRes) return ((focalLength * xRes) / mm) * (exifWidth ? Math.max(width, height) / Math.max(exifWidth, 1) : 1);
        return undefined;
      },
    };
  } catch {
    return null; // truncated or malformed block
  }
}
