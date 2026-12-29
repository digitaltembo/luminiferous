import { defineConfig } from 'vite';

export default defineConfig({
  base: './', // works at the custom domain and at <user>.github.io/luminiferous
  worker: { format: 'es' },
  build: { target: 'esnext' },
  // Pre-bundling would separate the library from its worker file.
  optimizeDeps: { exclude: ['@luminiferous/build', '@luminiferous/view', '@luminiferous/terrain'] },
});
