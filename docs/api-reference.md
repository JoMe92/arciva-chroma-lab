# Quick Fix Renderer API Reference

This document describes the TypeScript API for the `@JoMe92/quickfix-renderer` package. This package provides a high-performance image processing pipeline using Rust and WebAssembly, running on the CPU. Experimental WebGPU and WebGL2 backends exist behind Cargo features and are not part of the npm package.

## Installation

```bash
pnpm add @JoMe92/quickfix-renderer
# or
npm install @JoMe92/quickfix-renderer
```

The package is in the GitHub registry. It needs `@JoMe92:registry=https://npm.pkg.github.com` and a token in your `.npmrc`.

> **Note**: This package requires a bundler that supports WebAssembly (like Vite with `vite-plugin-wasm` or Webpack 5).

## Usage Overview

```typescript
import init, { QuickFixRenderer, RendererOptions } from '@JoMe92/quickfix-renderer';

// 1. Initialize the WASM module
await init();

// 2. Create the renderer (auto-selects best backend)
const renderer = await QuickFixRenderer.init(new RendererOptions());

console.log(`Using backend: ${renderer.backend}`);

// 3. Process a frame
const result = await renderer.process_frame(
  pixelData, // Uint8Array (RGBA)
  width,
  height,
  {
    exposure: { exposure: 1.0 },
    grain: { amount: 0.5, size: "fine" }
  }
);

// 4. Use the result
const processedData = result.data; // Uint8Array
```

## API Reference

### `QuickFixRenderer`

The main class for handling image processing.

#### `static init(options?: RendererOptions): Promise<QuickFixRenderer>`

Initializes a new renderer instance. This method is asynchronous because it may need to initialize GPU contexts.

- **Parameters**:
  - `options` (optional): Configuration for the renderer.
- **Returns**: A promise that resolves to a `QuickFixRenderer` instance.
- **Throws**: Error if no suitable backend (WebGPU, WebGL2, or CPU) can be initialized.

#### `process_frame(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments, options?: ProcessOptions): Promise<FrameResult>`

Processes a single image frame with the given adjustments.

- **Parameters**:
  - `data`: A flat `Uint8Array` containing RGBA pixel data. Length must be `width * height * 4`.
  - `width`: Width of the image in pixels.
  - `height`: Height of the image in pixels.
  - `adjustments`: An object defining the edits to apply (see `QuickFixAdjustments`).
  - `options` (optional): Per-frame processing options.
- **Returns**: A promise resolving to a `FrameResult`.

#### `render_to_canvas(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments, canvas: HTMLCanvasElement): Promise<void>`

Helper method to render directly to an HTML Canvas element.

- **Parameters**:
  - Same as `process_frame`, but takes a `canvas` element instead of returning data.
- **Returns**: Promise resolving when rendering is complete.

#### `set_lut(lut: LutResult, id?: string): Promise<void>`

Keeps a color table for `lut` of the photo. `lut.externalId` names one; without it, the last one counts.

#### `set_look_lut(lut: LutResult | null, id?: string): void`

The same for the `lut` of looks, in a place of its own. `null` forgets the table with this id, or all of them. `QuickFixClient` has `uploadLookLut` and `removeLookLut`.

#### `get backend(): string`

Returns the name of the currently active backend: `"webgpu"`, `"webgl2"`, or `"cpu"`.

---

### `RendererOptions`

Configuration object for initializing the renderer.

```typescript
class RendererOptions {
  constructor(preferredBackend?: string | null, maxPreviewSize?: number | null);
  
  preferredBackend?: string; // "webgpu", "webgl2", or "cpu"
  maxPreviewSize?: number;   // Optional limit for internal buffers
}
```

- **preferredBackend**: Hints which backend to try first. Leave it empty to use the best backend in the build. `init` fails if the named backend is not part of the build or cannot start.
  - Example: `new RendererOptions("cpu")`

---

### `QuickFixAdjustments`

The core data structure for defining image edits. All fields are optional; omitted fields are treated as "no change".

```typescript
interface QuickFixAdjustments {
  crop?: CropSettings;
  exposure?: ExposureSettings;
  color?: ColorSettings;
  grain?: GrainSettings;
  geometry?: GeometrySettings;
  levels?: LevelsSettings;
  colorGrading?: ColorGradingSettings;
  blackWhite?: BlackWhiteSettings;
  pointColors?: PointColor[];
  texture?: TextureSettings;
  defringe?: DefringeSettings;
  negative?: NegativeSettings;
  look?: LookSettings;
  // and others, see the types of the package
}
```

The GPU backends, which are experimental and not in the npm package, ignore the fields from `levels` on, as well as `whites`, `blacks`, `brightness`, the `luminance` curve and `masking`.

#### `CropSettings`

```typescript
interface CropSettings {
  rotation?: number;     // Degrees (e.g., 90, -90)
  aspect_ratio?: number; // Target aspect ratio (width / height)
}
```

#### `ExposureSettings`

```typescript
interface ExposureSettings {
  exposure?: number;             // -1.0 to 1.0
  contrast?: number;             // -1.0 to 1.0
  highlights?: number;           // -1.0 to 1.0
  highlight_saturation?: number; // -1.0 to 1.0
  shadows?: number;              // -1.0 to 1.0
  shadow_saturation?: number;    // -1.0 to 1.0
  whites?: number;               // -1.0 to 1.0, the brightest tones
  blacks?: number;               // -1.0 to 1.0, the darkest tones
  brightness?: number;           // -1.0 to 1.0, the middle; black and white stay
}
```

#### Tones and colors

| Field | What it does |
| --- | --- |
| `levels` | Spreads the tones from `black` to `white` over `outBlack` to `outWhite`, with a `gamma` for the middle. For all channels (`master`) and for each one. |
| `curves.luminance` | A curve that changes the brightness and keeps the color. |
| `colorGrading` | A color wheel each for `shadows`, `midtones`, `highlights` and everything (`global`), with `blending` and `balance`. The color does not change the brightness. |
| `blackWhite` | Shades of gray. A value for each of the eight colors makes it darker or brighter. |
| `pointColors` | Changes colors similar to a picked one. `uniformity` makes them more alike, which evens out skin. |
| `texture` | Contrast of fine structures. Less than 0 smooths them and keeps edges. |
| `defringe` | Removes `purple` and `green` fringes at strong edges. |
| `negative` | Turns the scan of a negative into a photo, before all other tones and colors. For each channel, `base` is the film without a picture and `dense` its densest part, both from 0 to 1. |
| `sharpen.masking` | Sharpens only edges, so noise in even areas stays as it is. |

Layers can have all of them except `defringe` and `negative`.

#### `ColorSettings`

```typescript
interface ColorSettings {
  temperature?: number; // -1.0 (Cool) to 1.0 (Warm)
  tint?: number;        // -1.0 (Green) to 1.0 (Magenta)
  saturation?: number;  // -1.0 (gray) to 1.0 (twice as colorful)
  vibrance?: number;    // -1.0 to 1.0, changes pale colors more than strong ones
}
```

#### `LookSettings`

```typescript
interface LookSettings {
  id?: string;                   // Only for the interface
  name?: string;                 // Only for the interface
  strength?: number;             // 0.0 to 1.0, 1.0 by default
  adjustments?: LookAdjustments; // Those of a layer, and lut, grain and vignette
}
```

See [Looks](renderer-integration.md#looks).

#### `GrainSettings`

```typescript
interface GrainSettings {
  amount: number;                      // 0.0 to 1.0
  size?: "fine" | "medium" | "coarse"; // The simple grain, ignored with a profile
  seed?: number;                       // One for each photo, 42 by default

  profile?: string;                    // A film, see GRAIN_PROFILES
  // Only with a profile:
  scale?: number;                      // 0.5 to 2.0, times the size of the film's grain
  roughness?: number;                  // 0.0 (even) to 1.0 (clumps), 0.5 by default
  format?: "small" | "medium" | "large"; // 35 mm, 6x7 or 4x5
  color?: number;                      // 0.0 (gray) to 1.0 (independent colors), 0.15 to 0.25 for color film
  shadows?: number;                    // 0.0 to 1.0, how much grain the tones get
  midtones?: number;
  highlights?: number;
  photo?: GrainPhoto;                  // Only if a part of a photo is rendered
}
```

`GRAIN_PROFILES` in `@JoMe92/quickfix-renderer/grain.js` lists all films with their `id`, `group`, natural share of `color` and whether `format` makes sense. It does not load WASM. In Rust, it is `grain::GRAIN_PROFILES`. See [Film grain](renderer-integration.md#film-grain).

#### `GeometrySettings`

```typescript
interface GeometrySettings {
  vertical?: number;        // -1.0 to 1.0, perspective correction by hand
  horizontal?: number;      // -1.0 to 1.0, perspective correction by hand
  flipVertical?: boolean;
  flipHorizontal?: boolean;
  corners?: Corners;        // [[x, y], …]: top left, top right, bottom right, bottom left
  guides?: Guides;          // How the corners were found. The renderer ignores it.
}
```

`corners` are the places of the upright photo that become the corners of the frame, as fractions that can lie outside of 0 to 1. `[[0, 0], [1, 0], [1, 1], [0, 1]]` changes nothing.

- **Order**: photo → repairs → lens distortion → `corners` → flips → `vertical` and `horizontal` → rotation → crop. A flip therefore mirrors a photo that is already straight, and corners stay valid when it changes.
- **Useless corners** are ignored: crossed, mirrored or dented ones, those that are nearly a line, that lie further than 4 times the size of the photo away, or where one side would be enlarged more than 20 times as much as another.
- **Empty parts** of the frame are transparent: `(0, 0, 0, 0)`. Preview and export are the same, pixel by pixel. Without corners, an older preview with a *rotation* repeats the pixels at the edge instead, while the export is transparent there. This stays, so that saved edits look the same.

---

### Straightening buildings

These functions need no renderer. In Rust, they are in the modules `guides`, `lines` and `perspective`, and the client has them as `cornersFromGuides`, `coveredArea`, `largestCrop`, `mapPoints` and `findGuides`. `width` and `height` are those of the photo; only their ratio matters, apart from rounding.

There are four views of a photo, and positions are fractions of the width and height in each of them:

| View | What it shows | Who uses it |
| --- | --- | --- |
| `photo` | As it was taken | masks, repairs |
| `upright` | After the lens correction | `guides`, `corners` |
| `frame` | After perspective, flips and rotation | `crop.rect`, `covered_area` |
| `result` | After the crop | the finished picture |

#### `corners_from_guides(width, height, guides): { corners } | { problem }`

The corners that make lines straight. `guides.mode` says which lines count: `vertical`, `horizontal`, or `both` (`auto` is the same for lines that were found). It needs two lines, also one of each direction, and takes any further ones into account.

- `strength` from 0 to 1.2: 1 is straight. `aspect` from -1 (twice as wide) to 1 (twice as tall).
- The function turns a virtual camera, so buildings keep their shape. With two lines in both directions the focal length follows from the lines, otherwise it is that of a usual wide-angle lens.
- `problem` is `tooFewLines`, `lineTooShort`, `linesTooClose` (they lie on each other), `linesDisagree` (three or four lines that no perspective makes straight) or `tooStrong`. Keep the last corners then.

#### `covered_area(width, height, adjustments): CoveredArea`

The `polygon` of the frame that shows the photo, its `share` of the frame, and whether the frame is `complete`. It takes sliders, corners, flips, rotation and lens distortion into account, but not the crop.

#### `largest_crop(width, height, adjustments, aspect?, inside?): CropRect | undefined`

The largest `crop.rect` without empty corners for the rotation in `adjustments`. `aspect` is width / height in pixels, by default that of `inside` or of the photo. `inside` is the crop that is wished for: the result lies inside of it, close to its middle, and is the same if it already fits. Ask with the crop that the user chose and not with the last answer, or the crop only ever becomes smaller.

#### `map_points(width, height, adjustments, points, from, to): (Position | undefined)[]`

Moves points from one view to another, for example a line that was drawn on the finished picture (`result`) to the one that is saved (`upright`). Points that do not exist in the other view, such as those behind the horizon, are `undefined`.

#### `find_guides(data, width, height, mode?, adjustments?): Guides | undefined`

Finds lines of buildings that run together in an RGBA photo without adjustments. It returns two lines for each direction that is clear enough, ready for `corners_from_guides`, or `undefined` if there are none. `adjustments` are only needed for the lens distortion. A preview of about 1000 pixels is enough.

```ts
const guides = await client.findGuides('auto');
if (guides) {
  const { corners } = await client.cornersFromGuides(width, height, guides);
  if (corners) {
    adjustments.geometry = { ...adjustments.geometry, corners, guides };
    const rect = await client.largestCrop(width, height, adjustments, undefined, chosenRect);
    adjustments.crop = { ...adjustments.crop, rect };
  }
}
```

---

### `FrameResult`

The result of a `process_frame` call.

```typescript
class FrameResult {
  readonly data: Uint8Array; // The processed RGBA pixel data
  readonly width: number;    // Output width
  readonly height: number;   // Output height
  free(): void;              // Explicitly release WASM memory (optional but recommended for long-running apps)
}
```

## Best Practices

1. **Reuse the Renderer**: Initialize `QuickFixRenderer` once and reuse it. Re-initializing creates new GPU contexts and compiles shaders, which is expensive.
2. **Web Workers**: It is highly recommended to run this renderer in a Web Worker to avoid blocking the main UI thread, especially when processing large images or using the CPU fallback.
3. **Memory Management**: While the JS garbage collector handles most things, calling `.free()` on `FrameResult` objects when you are done with them can help reduce WASM memory pressure in tight loops.
