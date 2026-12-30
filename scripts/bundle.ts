/** Bundles each package into `cdn/`: minified files that run from a <script type="module"> with nothing to install. */
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { rolldown } from 'rolldown';

const packagePath = (path: string) => fileURLToPath(new URL(`../packages/${path}`, import.meta.url));

// The worker is a separate build because `build` looks for `worker.js` beside itself, and each must stand alone.
for (const [name, entry] of [['build', 'index'], ['build', 'worker'], ['view', 'index'], ['terrain', 'index'], ['terrain', 'worker']]) {
  const dir = packagePath(`${name}/cdn`);
  if (entry === 'index') rmSync(dir, { recursive: true, force: true });
  const bundle = await rolldown({ input: { [entry]: packagePath(`${name}/dist/${entry}.js`) }, platform: 'browser' });
  const { output } = await bundle.write({ dir, format: 'es', minify: true, entryFileNames: '[name].js', chunkFileNames: 'chunk-[hash].js' });
  for (const file of output) if (file.type === 'chunk') console.log(`packages/${name}/cdn/${file.fileName}  ${(file.code.length / 1024).toFixed(0)} KB`);
}

// The page that `@luminiferous/terrain` puts beside each hike: one file, which loads the viewer from a CDN.
rmSync(packagePath('terrain/site'), { recursive: true, force: true });
const page = await rolldown({ input: packagePath('terrain/page/app.ts'), platform: 'browser', external: ['@luminiferous/view'] });
const { output: [app] } = await page.generate({ format: 'es', codeSplitting: false });
const template = readFileSync(packagePath('terrain/page/index.html'), 'utf8'), slot = '/* app.ts */';
if (!template.includes(slot) || app.code.includes('</script')) throw new Error('Cannot put app.ts into the page.');
mkdirSync(packagePath('terrain/site'));
writeFileSync(packagePath('terrain/site/index.html'), template.replace(slot, () => app.code.trim()));
for (const name of ['_headers', 'favicon.ico']) copyFileSync(packagePath(`terrain/page/${name}`), packagePath(`terrain/site/${name}`));

writeFileSync(packagePath('view/cdn/LICENSES.txt'), `This bundle contains the following software.

== three.js, https://github.com/mrdoob/three.js ==

${readFileSync(new URL('../node_modules/three/LICENSE', import.meta.url), 'utf8').trim()}

== fflate, https://github.com/101arrowz/fflate ==

MIT License, https://github.com/101arrowz/fflate/blob/master/LICENSE

== zstddec, https://github.com/donmccurdy/zstddec-js, containing Zstandard, https://github.com/facebook/zstd ==

MIT License, https://github.com/donmccurdy/zstddec-js/blob/main/LICENSE
BSD License, https://github.com/facebook/zstd/blob/dev/LICENSE
`);
