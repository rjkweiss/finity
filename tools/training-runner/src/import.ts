/**
 * @file Convert complete local browser records to a new deduplicated JSONL file within the training
 * or development split.
 */

import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { convertRecord } from './convert';
import { family } from './records';

const { values, positionals } = parseArgs({
    allowPositionals: true, options: {
        out: { type: 'string' }, imitate: { type: 'boolean' }, split: { type: 'string', default: 'train' },
    }
});
assert(values.split === 'train' || values.split === 'dev');
assert(values.out && positionals.length, 'Use --out <new file.jsonl> <record.json> [...]');
const split = JSON.parse(readFileSync(new URL('../split.json', import.meta.url), 'utf8'));
const seen = new Set<string>();
const output: string[] = [];
let outside = 0;
for (const path of positionals) {
    const game = convertRecord(readFileSync(path, 'utf8'), values.imitate);
    if (!split[values.split].includes(family(game.pattern))) { outside++; continue; }
    const key = game.size + game.pattern + '/' + game.indices.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    output.push(JSON.stringify(game));
}
assert(output.length, 'No records in the chosen split. Do not move held-out families into training.');
writeFileSync(values.out, output.join('\n') + '\n', { flag: 'wx' });
console.log({ imported: output.length, outside, duplicates: positionals.length - outside - output.length });
