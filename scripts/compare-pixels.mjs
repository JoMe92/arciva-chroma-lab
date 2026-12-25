// Renders the same photo with every effect, natively and as WebAssembly, and compares the
// checksums. The browser shows the preview and the server makes the export.
//
// Needs rustup, because conda-forge does not have the target for WASI.
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const example = ['--release', '--example', 'bench_effects'];
const run = (program, args) =>
    execFileSync(program, args, {
        cwd: fileURLToPath(new URL('..', import.meta.url)),
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'inherit'],
    });

const native = run('cargo', ['run', ...example, '--', '--checksums']);
run('cargo', ['build', ...example, '--target', 'wasm32-wasip1']);
const wasm = run(process.execPath, [
    '--no-warnings',
    'scripts/run-wasi.mjs',
    'target/wasm32-wasip1/release/examples/bench_effects.wasm',
    '--checksums',
]);

const lines = text => text.trim().split('\n');
const different = lines(native).filter((line, index) => line !== lines(wasm)[index]);
console.log(native);
if (lines(native).length !== lines(wasm).length || different.length) {
    console.error(`WebAssembly calculates other pixels:\n${different.join('\n')}`);
    process.exit(1);
}
console.log('WebAssembly calculates the same pixels.');
