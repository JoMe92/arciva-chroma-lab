// Fails if this is not the compiler of `rust-toolchain.toml`. The speed of the package
// depends on its version, and nothing else would show that another one was used.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const file = readFileSync(new URL('../rust-toolchain.toml', import.meta.url), 'utf8');
const wanted = file.match(/^channel = "(.+)"$/m)[1];
const found = execFileSync('rustc', ['--version'], { encoding: 'utf8' }).split(' ')[1];
if (found !== wanted) {
    console.error(`rustc is ${found}, but rust-toolchain.toml asks for ${wanted}.`);
    console.error('Change both files together: rust-toolchain.toml and pixi.toml.');
    process.exit(1);
}
