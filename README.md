# Rust/WASM Quick Fix Renderer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/JoMe92/arciva-chroma-lab/actions/workflows/quality-checks.yml/badge.svg)](https://github.com/JoMe92/arciva-chroma-lab/actions/workflows/quality-checks.yml)

A standalone Rust/WASM renderer for image adjustments (Geometry, Crop, Rotate, Exposure, Color, Grain).

## Prerequisites

- [Pixi](https://prefix.dev/) (Package Manager)

## Getting Started

1. **Clone the repository:**

    ```bash
    git clone https://github.com/JoMe92/arciva-chroma-lab.git
    cd arciva-chroma-lab
    ```

2. **Install dependencies:**

    ```bash
    pixi install
    ```

3. **Run the example app:**

    ```bash
    pixi run dev
    ```

    This will start the development server for the `minimal-viewer` example. Open your browser to the provided URL (usually `http://localhost:5173`).

## Development Commands

- `pixi run dev`: Start the example app development server.
- `pixi run test`: Run Rust tests.
- `pixi run lint`: Run `cargo fmt` and `cargo clippy`.
- `pixi run build`: Build the WASM package and bundle it.

### Benchmark

`bench_effects` times every effect on a 1440x960 photo and prints a checksum of the result, so a faster version can be compared with the current one:

```bash
cargo run --release --example bench_effects
cargo build --release --example bench_effects --target wasm32-wasip1
node scripts/run-wasi.mjs target/wasm32-wasip1/release/examples/bench_effects.wasm
```

The WASM build uses SIMD, which all current browsers support (Safari since 16.4).

## Architecture

- **`quickfix-renderer`**: Rust crate compiled to WASM.
- **`color-profiles`**: Rust crate that finds color charts and calculates calibrations, film profiles and lookup tables. See [its README](quickfix-renderer/color-profiles/README.md).
- **`examples/minimal-viewer`**: React/Vite app demonstrating usage via Web Worker.

See [Web Worker Architecture](docs/web-worker-architecture.md) for a deep dive into the worker integration.
See [Renderer Integration Guide](docs/renderer-integration.md) for detailed integration steps and data flow diagrams.

## API Documentation

Automated API documentation can be generated for both the Rust crate and the TypeScript client.

### Rust Docs

```bash
cargo doc --open
```

### TypeScript Docs

```bash
pnpm run docs
```

The documentation will be generated in `docs/ts`.

## Feature Flags

- `cpu` (default): Deterministic CPU-based rendering.
- `webgl2`: experimental WebGL2 backend.
- `webgpu`: experimental WebGPU backend.

The npm package contains the CPU backend only.

## License

MIT

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) for details on our code of conduct, and the process for submitting pull requests to us.
