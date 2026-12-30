/** `npm run icons`: makes the icons of the demo and of exported hikes from `assets/logo.png`, which is exported from `logo.xcf`. */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const path = (name: string) => fileURLToPath(new URL(`../${name}`, import.meta.url));
const logo = path('assets/logo.png'), DEMO = 'apps/demo/public';
const png = (size: number) => sharp(logo).resize(size).png({ palette: true, effort: 10 }).toBuffer();

/** An .ico file with a PNG for each size, as every current browser reads. */
async function ico(sizes: number[]): Promise<Buffer> {
  const pictures = await Promise.all(sizes.map(png)), header = Buffer.alloc(6 + 16 * sizes.length);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(sizes.length, 4);
  let offset = header.length;
  for (const [index, picture] of pictures.entries()) {
    const entry = 6 + 16 * index;
    header.writeUInt8(sizes[index], entry);
    header.writeUInt8(sizes[index], entry + 1);
    header.writeUInt16LE(1, entry + 4);
    header.writeUInt16LE(32, entry + 6);
    header.writeUInt32LE(picture.length, entry + 8);
    header.writeUInt32LE(offset, entry + 12);
    offset += picture.length;
  }
  return Buffer.concat([header, ...pictures]);
}

/** Android cuts icons to its own shapes, so the flame gets more room above. The candle still stands on the lower edge. */
async function maskable(size: number): Promise<Buffer> {
  const inner = Math.round(size * 0.8), side = Math.floor((size - inner) / 2), { data } = await sharp(logo).extract({ left: 0, top: 0, width: 1, height: 1 }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return sharp(await png(inner)).extend({ top: size - inner, bottom: 0, left: side, right: size - inner - side, background: { r: data[0], g: data[1], b: data[2] } }).png({ palette: true, effort: 10 }).toBuffer();
}

const icons: [string, Promise<Buffer>][] = [
  [`${DEMO}/favicon.ico`, ico([16, 32, 48])],
  [`${DEMO}/apple-touch-icon.png`, png(180)],
  [`${DEMO}/icon-192.png`, png(192)],
  [`${DEMO}/icon-512.png`, png(512)],
  [`${DEMO}/icon-maskable-512.png`, maskable(512)],
  ['packages/terrain/page/favicon.ico', ico([16, 32])],
];
for (const [name, picture] of icons) {
  const bytes = await picture;
  writeFileSync(path(name), bytes);
  console.log(`${name}  ${bytes.length} bytes`);
}
