# Quick Fix Renderer Integration Guide

This guide details how to integrate the `quickfix-renderer` into a web application, covering the worker architecture, data flow, and persistence strategies.

## Architecture Overview

The renderer runs in a **Web Worker** to keep the main thread responsive. Communication happens via a message-passing protocol.

```mermaid
graph TD
    subgraph "Main Thread"
        UI[React UI]
        Client[QuickFixClient]
        Canvas[Canvas Element]
    end

    subgraph "Web Worker"
        Worker[Worker Script]
        WASM[WASM Renderer]
        CPU[CPU Backend]
    end

    UI -->|User Input| Client
    Client -->|"RENDER(settings)"| Worker
    Worker -->|Calls| WASM
    WASM -->|Renders with| CPU
    WASM -->|Returns Buffer| Worker
    Worker -->|"FRAME_READY(bitmap)"| Client
    Client -->|Updates| Canvas
```

## Integration Steps

### 1. Initialize the Worker

Use the `QuickFixClient` wrapper to manage the worker.

```typescript
import { QuickFixClient } from '@JoMe92/quickfix-renderer/client.js';
import workerUrl from '@JoMe92/quickfix-renderer/worker.js?url'; // Vite syntax

// 1. Create Client
const client = new QuickFixClient(workerUrl);

// 2. Initialize WASM & Backend
await client.init({ preferredBackend: 'auto' });

// 3. Set Source Image (Stateful Mode)
// Transfers ownership of the buffer to the worker for efficiency
await client.setImage(imageBuffer, width, height);
```

### 2. Render Loop

Call `render()` whenever adjustments change. The client handles request correlation and cancellation.

```typescript
const settings = {
    exposure: { exposure: 0.5, contrast: 1.0 },
    color: { temperature: 0.0, tint: 0.0 },
    // ... other settings
};

try {
    const result = await client.render(
        null, // null = use stored image
        width,
        height,
        settings
    );
    
    // Draw result to canvas
    const ctx = canvasRef.current.getContext('2d');
    ctx.putImageData(new ImageData(result.data, width, height), 0, 0);
} catch (err) {
    console.error("Render failed:", err);
}
```

## Data Flow & Persistence

### Interactive Editing (Hot Path)

Users expect 60fps feedback. The "Hot Path" avoids main-thread blocking.

1. **User slides slider** -> React State Update.
2. **Effect Hook** triggers `client.render()`.
3. **Worker** processes frame (using cached source image).
4. **Canvas** updates with new frame.

### Persistence (Cold Path)

To save changes without spamming the backend:

1. **Debounce** the save operation (e.g., 500ms after last edit).
2. **Extract** current settings from React State.
3. **Send** settings JSON to the backend API.
4. **Backend** stores settings in the database.

```mermaid
sequenceDiagram
    participant User
    participant React
    participant Worker
    participant API
    participant DB

    User->>React: Moves Slider
    React->>Worker: RENDER (Fast)
    Worker-->>React: Frame Bitmap
    React-->>User: Update Canvas

    Note over React: Debounce 500ms

    React->>API: POST /adjustments (JSON)
    API->>DB: Save Settings
    DB-->>API: OK
    API-->>React: Saved
```

## Debugging Integration

- **Check Network Tab**: Verify `worker.js` and `quickfix_renderer_bg.wasm` are loading correctly.
- **Console Logs**: The worker logs initialization status and errors.
- **Another result on the server**: Arciva renders exports with the same Rust code. If a preview and an export differ, compare the versions of the npm package and of the crate first.

## Layers, masks and repairs

Only the CPU backend, which is the one in the npm package, has these.

Order of all steps: repairs → distortion, geometry (corners, flips, sliders), rotation, crop → denoise → colors → look → LUT of the photo → layers, the lowest first → vignette → sharpen → grain.

- **Positions** are fractions of the width and height of the photo before geometry and crop. **Lengths** are fractions of its long edge. A mask therefore stays on its subject when the crop changes, and fits a preview as well as the full size.
- **`layers`**: each has its own adjustments, an opacity and a mask. A mask is a list of parts, each of which adds to, is subtracted from, or intersects with the parts before it. Without parts, the layer changes the whole photo.
- **`retouch`**: `clone` and `heal` copy from `offset`; `find_heal_source` suggests one. `patch` puts an image in the place of a part of the photo.
- **Images** for masks (`image`) and patches are not part of the adjustments, only their names. Hand them over with `set_image`, or `setNamedImage` of the client, before the first render. A layer whose image is missing changes nothing. For an export, check `QuickFixAdjustments::image_names` first and call `final_render_with_images`.

```ts
client.setNamedImage('person', rgba, width, height);
await client.render(null, 0, 0, {
  layers: [
    {
      opacity: 0.8,
      adjustments: { exposure: { exposure: -0.7 } },
      mask: [
        { type: 'linear', from: [0.5, 0.1], to: [0.5, 0.6] },
        { type: 'image', image: 'person', op: 'subtract' },
      ],
    },
  ],
  retouch: [
    { type: 'heal', strokes: [{ points: [0.4, 0.3], radius: 0.01 }], offset: [0.05, 0] },
  ],
});
```

## Looks

`look` is a step of its own with a copy of the values, so all sliders of the photo stay free.

```ts
client.uploadLookLut(cubeFile, 'cube', 'evening'); // only if the look has a table
await client.render(null, 0, 0, {
  exposure: { exposure: 0.3 },
  look: {
    id: 'evening', name: 'Evening', // only for the interface
    strength: 0.8,
    adjustments: {
      splitToning: { shadowHue: 220, shadowSat: 0.3, highlightHue: 40, highlightSat: 0.2, balance: 0 },
      lut: { intensity: 1, externalId: 'evening' },
      vignette: { amount: -0.3, midpoint: 0.4, roundness: 0, feather: 0.6 },
    },
  },
});
```

- It works on the result of the light and color of the photo and is mixed with it by `strength`, from 0 to 1. With 0, no pixel changes.
- Its `adjustments` are those of a layer, and `lut`, `grain` and `vignette`.
- **Table:** the one of the look runs before the one of the photo. Both have their own place: `set_lut` for the photo, `set_look_lut` for looks. A look whose table is missing does not use the other one. In Rust, hand over `Luts { photo, look }` instead of the `Option` with the table of the photo, which still works.
- **Grain and vignette** run where those of the photo run, with their amount times `strength`. If the photo has a `grain` or `vignette` itself, it counts instead, also with an amount of 0. Leave the field out to get that of the look.

## Film grain

Without `grain.profile`, the grain is simple noise whose size counts in pixels of the result. A large export then looks finer than the preview. An unknown profile gives the same simple grain.

With a profile, the grain belongs to the film. The long side of the uncropped photo is that of the film, so preview, crop and export show the same grain at the same place, and a crop makes it larger. The grain is fine and even as in scans of film, at most a few pixels wide in a photo with 6000 pixels from 35 mm film, and its colors are weaker and coarser than its brightness. A pixel is the mean of the grain on its area. In a small preview, fine grain is therefore weak or cannot be seen, just as if the export was made smaller. Judge it at 100 %.

**What the renderer has to know:**

- **The whole photo, cropped by `crop`:** nothing more. The size of `data` and the crop say where each pixel is on the film. This is the case for previews, small drafts, and exports, also those that were made smaller before.
- **Zoomed parts, cut out of a finished photo:** nothing either. They have the grain of the export because they are the export.
- **Only a part of the photo as `data`:** `grain.photo` with the `width` and `height` of the whole, uncropped photo in pixels of this part, and the `x` and `y` of the part in it. An example is a sample at 100 %. Do not save it. This only works without perspective, rotation and lens distortion, which need other parts of the photo. With them, hand over the whole photo and make the sample with a small `crop.rect`: it is the same as this place of the export, apart from the vignette and from clarity, texture and defringe, which depend on the size of the frame.

```ts
import { GRAIN_PROFILES } from '@JoMe92/quickfix-renderer/grain.js';

// 400 x 400 pixels from the middle of a photo with 6000 x 4000
await client.render(part, 400, 400, {
  grain: { amount: 0.5, profile: 'bw-classic-400', seed, photo: { width: 6000, height: 4000, x: 2800, y: 1800 } },
});
```

- **`seed`:** set it once for each photo. Without it, all photos have the same grain. The one of a look counts for its grain, so put the seed of the photo there when a look is applied.
- **Time:** the first use of a profile calculates its pattern, which is kept until the worker ends. The size, roughness and format of the grain take longer to change than its amount, colors and tones.
- **Older readers:** versions before this one need `size`. Send it along if one of them can get the adjustments.
