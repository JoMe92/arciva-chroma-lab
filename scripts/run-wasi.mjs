// Runs a WASI program, for example a benchmark: node scripts/run-wasi.mjs <file.wasm>
import { readFile } from 'node:fs/promises';
import { setFlagsFromString } from 'node:v8';
import { WASI } from 'node:wasi';

// Node 22 can crash when a fast call into WASI starts a garbage collection.
setFlagsFromString('--no-turbo-fast-api-calls');

const wasi = new WASI({ version: 'preview1', args: process.argv.slice(2) });
const module = await WebAssembly.compile(await readFile(process.argv[2]));
wasi.start(await WebAssembly.instantiate(module, wasi.getImportObject()));
