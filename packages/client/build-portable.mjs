/**
 * @file Build an optional standalone HTML client with inlined images, styles and a local search
 * worker. Run node packages/client/build-portable.mjs [output.html] from the repository root.
 */
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';
import react from '@vitejs/plugin-react';

const root = dirname(fileURLToPath(import.meta.url));
const target = resolve(process.argv[2] ?? join(root, 'dist', 'Finity.html'));
assert(/\.html$/i.test(target) && target !== join(root, 'index.html'), 'Use a separate output HTML file.');

const result = await build({
    // A classic, self-contained worker can start from a local Blob without a module origin.
    root, configFile: false, plugins: [react()], worker: { format: 'iife' },
    build: { write: false, copyPublicDir: false, rollupOptions: { output: { inlineDynamicImports: true } } },
});
const chunks = result.output.filter(f => f.type === 'chunk');
const worker = result.output.find(f => /\/search\.worker-.*\.js$/.test(f.fileName));
const css = result.output.filter(f => f.fileName.endsWith('.css')).map(f => f.source).join('\n');
assert(chunks.length === 1 && worker && css, 'Expected one application script, a search worker and CSS');

const assets = {};

/**
 * Read and cache a public PNG for the portable bundle.
 *
 * @param path - Image path relative to the client's public directory.
 * @returns A base64 image data URL.
 */
function image(path) {
    return assets[path] ??= 'data:image/png;base64,' + readFileSync(join(root, 'public', path)).toString('base64');
}
for (const medal of ['gold', 'silver', 'bronze']) image('img/medal-' + medal + '.png');
const code = chunks[0].code
    .replace(/(["'])(img\/[\w.-]+\.png)\1/g, (_, quote, path) => {
        image(path);
        return '__finityImages[' + JSON.stringify(path) + ']';
    })
    .replace(/`img\/medal-\$\{([^}]+)\}\.png`/g, (_, type) => '__finityImages["img/medal-"+' + type + '+".png"]')
    .replace(JSON.stringify('/' + worker.fileName), '__finityWorker')
    .replace('new URL(__finityWorker,import.meta.url),{type:"module"}', '__finityWorker');
assert(code.includes('__finityWorker') && !code.includes(worker.fileName), 'Unrecognized worker URL');
assert(code.includes('new Worker(__finityWorker)'), 'A local page needs a classic worker');
assert(Object.keys(assets).length >= 30 && !/img\/[^"']*\.png`/.test(code), 'Unrecognized image URLs');
const script = [
    'const __finityWorker=URL.createObjectURL(new Blob([' + JSON.stringify(Buffer.from(worker.source).toString('utf8')) +
    '],{type:"text/javascript"}));',
    'const __finityImages=' + JSON.stringify(assets) + ';',
    code,
].join('\n').replace(/<\/script/gi, '<\\/script');
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finity · Local play</title><link rel="icon" href="data:,"><style>${css}</style></head>
<body><div id="root"></div><script type="module">${script}</script></body></html>`;
mkdirSync(dirname(target), { recursive: true });
writeFileSync(target, html);
console.log('Wrote', target, Buffer.byteLength(html), 'bytes');
