/** A plain zip archive. Nothing is compressed because pictures and height tiles already are. */
const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) crc = TABLE[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

export function toZip(files: Map<string, Uint8Array>): Blob {
  const parts: Uint8Array<ArrayBuffer>[] = [], directory: Uint8Array<ArrayBuffer>[] = [], encoder = new TextEncoder();
  let offset = 0, directorySize = 0;
  if (files.size > 65535) throw new Error('Too many files for a zip archive.');
  for (const [path, bytes] of files) {
    const name = encoder.encode(path), crc = crc32(bytes), local = new Uint8Array(30 + name.length), entry = new Uint8Array(46 + name.length);
    // Shared by both headers: version 2.0, UTF-8 names, stored, 1 January 1980.
    const common = (at: DataView, start: number) => {
      at.setUint16(start, 20, true); at.setUint16(start + 2, 0x800, true); at.setUint16(start + 8, 0x21, true);
      at.setUint32(start + 10, crc, true); at.setUint32(start + 14, bytes.length, true); at.setUint32(start + 18, bytes.length, true); at.setUint16(start + 22, name.length, true);
    };
    const localView = new DataView(local.buffer), entryView = new DataView(entry.buffer);
    localView.setUint32(0, 0x04034b50, true); common(localView, 4); local.set(name, 30);
    entryView.setUint32(0, 0x02014b50, true); entryView.setUint16(4, 20, true); common(entryView, 6); entryView.setUint32(42, offset, true); entry.set(name, 46);
    parts.push(local, bytes as Uint8Array<ArrayBuffer>);
    directory.push(entry);
    offset += local.length + bytes.length;
    directorySize += entry.length;
    if (offset + directorySize > 0xfffffff0) throw new Error('Too much data for a zip archive.');
  }
  const end = new Uint8Array(22), view = new DataView(end.buffer);
  view.setUint32(0, 0x06054b50, true); view.setUint16(8, files.size, true); view.setUint16(10, files.size, true); view.setUint32(12, directorySize, true); view.setUint32(16, offset, true);
  return new Blob([...parts, ...directory, end], { type: 'application/zip' });
}
