/**
 * Web Worker entry point for the Quick Fix Renderer.
 * Manages the WASM renderer instance and handles messages from the main thread.
 */

import init, { QuickFixRenderer, init_panic_hook, RendererOptions, parse_lut, ProcessOptions, find_heal_source, refine_mask } from '../pkg/quickfix_renderer';
import { WorkerMessage, WorkerResponse } from './protocol';

const ctx: DedicatedWorkerGlobalScope = self as any;

let renderer: QuickFixRenderer | null = null;
let wasmInitPromise: Promise<void> | null = null;

// Store source image data to avoid re-transferring on every render
let sourceImage: Uint8Array | null = null;
let sourceWidth = 0;
let sourceHeight = 0;

// The renderer keeps the source image too. Handing it over for every frame would copy it
// and calculate its checksum again.
const SOURCE = 'image';
let sourceKept = false;

/**
 * Initializes the WASM module if not already initialized.
 */
async function initializeWasm() {
    if (!wasmInitPromise) {
        wasmInitPromise = init().then(() => {
            init_panic_hook();
        });
    }
    return wasmInitPromise;
}

/** The pixels of an image that belongs to this worker. */
function pixelsOf(image: ImageBitmap | ArrayBuffer, width: number, height: number): Uint8Array {
    if (image instanceof ArrayBuffer) return new Uint8Array(image);
    const context = new OffscreenCanvas(width, height).getContext('2d');
    if (!context) throw new Error("Could not get OffscreenCanvas context");
    context.drawImage(image, 0, 0);
    // Otherwise its memory stays until the garbage collector finds it.
    image.close();
    return new Uint8Array(context.getImageData(0, 0, width, height).data.buffer);
}

// A crash of the renderer can end up here instead of in an answer. The client would wait
// for that answer forever.
ctx.addEventListener('unhandledrejection', event => {
    const error = String(event.reason);
    ctx.postMessage({ type: 'CRASHED', payload: { error } } as WorkerResponse);
});

ctx.onmessage = async (e: MessageEvent<WorkerMessage>) => {
    const msg = e.data;

    try {
        switch (msg.type) {
            case 'INIT':
                await initializeWasm();
                const { rendererOptions } = msg.payload;

                // Reconstruct options from payload
                const preferredBackend = rendererOptions?.preferredBackend ?? rendererOptions?.backend;
                const options = new RendererOptions(
                    !preferredBackend || preferredBackend === 'auto' ? undefined : preferredBackend,
                    rendererOptions?.maxPreviewSize
                );

                renderer = await QuickFixRenderer.init(options);
                sourceKept = false;
                const response: WorkerResponse = {
                    type: 'INIT_RESULT',
                    payload: { success: true, backend: renderer.backend }
                };
                ctx.postMessage(response);
                break;

            case 'SET_IMAGE':
                const { imageData: newImage, width: w, height: h } = msg.payload;
                sourceImage = pixelsOf(newImage, w, h);
                sourceWidth = w;
                sourceHeight = h;
                sourceKept = false;
                renderer?.remove_source(SOURCE);
                break;

            case 'UPLOAD_LUT':
                if (!renderer) throw new Error("Renderer not initialized");
                try {
                    const { content, extension } = msg.payload;
                    // parse_lut is now the generic function
                    const lutResult = parse_lut(content, extension);
                    await renderer.set_lut(lutResult);
                    // console.log("Worker: LUT parsed and set");
                } catch (e) {
                    console.error("Worker: Failed to parse/set LUT", e);
                    throw e;
                }
                break;

            case 'FINAL_RENDER':
                if (!renderer) throw new Error("Renderer not initialized");

                const { requestId: fReqId, imageData: fImgData, width: fW, height: fH, adjustments: fAdj } = msg.payload;

                const fData = fImgData ? pixelsOf(fImgData, fW, fH) : sourceImage;
                if (!fData) throw new Error("No image data provided and no source image set");

                const fResult = await renderer.final_render(fData, fW, fH, fAdj);
                const fResData = fResult.takeData();
                const fResBuffer = fResData.buffer as ArrayBuffer;

                const fResponse: WorkerResponse = {
                    type: 'FINAL_RENDER_READY',
                    payload: {
                        requestId: fReqId,
                        data: fResBuffer,
                        width: fResult.width, // Should match fW usually, unless crop logic in WASM changed it (Wait, final_render IS crop aware)
                        height: fResult.height
                    }
                };
                ctx.postMessage(fResponse, [fResBuffer]);
                fResult.free();
                break;

            case 'RENDER':
                if (!renderer) throw new Error("Renderer not initialized");

                const { requestId, imageData, width, height, adjustments, sourceId } = msg.payload;

                const startTime = performance.now();

                // Determine which image data to use
                let data: Uint8Array;
                let source = sourceId;
                if (imageData) {
                    // Use provided image data (stateless mode)
                    data = pixelsOf(imageData, width, height);
                } else if (sourceImage) {
                    // Use stored image data (stateful mode)
                    data = sourceImage;
                    const sameSize = width === sourceWidth && height === sourceHeight;
                    // Other backends keep the image as a texture of their own.
                    if (renderer.backend === 'cpu' && (sameSize || (!width && !height))) {
                        if (!sourceKept) {
                            renderer.set_source(SOURCE, sourceImage, sourceWidth, sourceHeight);
                            sourceKept = true;
                        }
                        data = new Uint8Array(0);
                        source = SOURCE;
                    }
                } else {
                    throw new Error("No image data provided and no source image set");
                }

                // Create ProcessOptions using constructor
                const procOpts = new ProcessOptions(undefined, source);

                const result = await renderer.process_frame(data, width, height, adjustments, procOpts);
                const endTime = performance.now();

                const resultData = result.takeData();
                const resultBuffer = resultData.buffer as ArrayBuffer; // Ensure ArrayBuffer

                const frameResponse: WorkerResponse = {
                    type: 'FRAME_READY',
                    payload: {
                        requestId,
                        imageBitmap: resultBuffer, // Sending buffer back for now to be safe/simple
                        width: result.width,
                        height: result.height,
                        timing: endTime - startTime
                    }
                };

                // Transfer the buffer
                ctx.postMessage(frameResponse, [resultBuffer]);
                result.free();
                break;

            case 'SET_NAMED_IMAGE': {
                if (!renderer) throw new Error("Renderer not initialized");
                const { name, data, width, height } = msg.payload;
                renderer.set_image(name, new Uint8Array(data), width, height);
                break;
            }

            case 'REMOVE_NAMED_IMAGE':
                renderer?.remove_image(msg.payload.name);
                break;

            case 'LAYER_MASK': {
                if (!renderer || !sourceImage) throw new Error("No source image set");
                const { requestId, adjustments, index } = msg.payload;
                const mask = renderer.layer_mask(sourceImage, sourceWidth, sourceHeight, adjustments, index);
                const value = { data: mask.data, width: mask.width, height: mask.height };
                mask.free();
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse, [value.data.buffer]);
                break;
            }

            case 'HEAL_SOURCE': {
                if (!sourceImage) throw new Error("No source image set");
                const { requestId, strokes } = msg.payload;
                const offset = find_heal_source(sourceImage, sourceWidth, sourceHeight, strokes);
                const value = offset ? Array.from(offset) : null;
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'REFINE_MASK': {
                await initializeWasm();
                const { requestId, data, mask, width, height, radius } = msg.payload;
                const value = refine_mask(new Uint8Array(data), new Uint8Array(mask), width, height, radius);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse, [value.buffer]);
                break;
            }

            case 'DISPOSE':
                if (renderer) {
                    renderer.free();
                    renderer = null;
                }
                ctx.close();
                break;
        }
    } catch (err: any) {
        console.error("Worker Error:", err);
        const errorResponse: WorkerResponse = {
            type: 'ERROR',
            payload: {
                requestId: (msg as any).payload?.requestId,
                error: err.toString()
            }
        };
        ctx.postMessage(errorResponse);
    }
};
