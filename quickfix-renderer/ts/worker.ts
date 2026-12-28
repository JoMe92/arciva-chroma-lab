/**
 * Web Worker entry point for the Quick Fix Renderer.
 * Manages the WASM renderer instance and handles messages from the main thread.
 */

import init, { QuickFixRenderer, init_panic_hook, RendererOptions, parse_lut, ProcessOptions, find_heal_source, refine_mask, find_guides, corners_from_guides, covered_area, largest_crop, map_points } from '../pkg/quickfix_renderer';
import { WorkerMessage, WorkerResponse } from './protocol';

const ctx: DedicatedWorkerGlobalScope = self as any;

let renderer: QuickFixRenderer | null = null;
let wasmInitPromise: Promise<void> | null = null;

// Track the latest request ID to implement cancellation/superseding
let latestRequestId = 0;

// Store source image data to avoid re-transferring on every render
let sourceImage: Uint8Array | null = null;
let sourceWidth = 0;
let sourceHeight = 0;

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
                const response: WorkerResponse = {
                    type: 'INIT_RESULT',
                    payload: { success: true, backend: renderer.backend }
                };
                ctx.postMessage(response);
                break;

            case 'SET_IMAGE':
                const { imageData: newImage, width: w, height: h } = msg.payload;
                if (newImage instanceof ImageBitmap) {
                    const osc = new OffscreenCanvas(w, h);
                    const osCtx = osc.getContext('2d');
                    if (!osCtx) throw new Error("Could not get OffscreenCanvas context");
                    osCtx.drawImage(newImage, 0, 0);
                    const id = osCtx.getImageData(0, 0, w, h);
                    sourceImage = new Uint8Array(id.data.buffer);
                } else {
                    sourceImage = new Uint8Array(newImage as ArrayBuffer);
                }
                sourceWidth = w;
                sourceHeight = h;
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

            case 'SET_LOOK_LUT': {
                if (!renderer) throw new Error("Renderer not initialized");
                const { content, extension, id } = msg.payload;
                renderer.set_look_lut(content === undefined ? null : parse_lut(content, extension ?? 'cube'), id);
                break;
            }

            case 'FINAL_RENDER':
                if (!renderer) throw new Error("Renderer not initialized");

                const { requestId: fReqId, imageData: fImgData, width: fW, height: fH, adjustments: fAdj } = msg.payload;

                // Simple Cancellation check
                if (fReqId < latestRequestId) {
                    return;
                }
                // Don't update latestRequestId for final render? It's a parallel/long running task?
                // Actually, export acts as a render. If user changes sliders during export, we probably want to cancel export?
                // Or maybe export blocking?
                // Let's assume it respects same ID.
                latestRequestId = fReqId;

                // Determine which image data to use
                let fData: Uint8Array;
                if (fImgData) {
                    if (fImgData instanceof ImageBitmap) {
                        const osc = new OffscreenCanvas(fW, fH);
                        const osCtx = osc.getContext('2d');
                        if (!osCtx) throw new Error("Could not get OffscreenCanvas context");
                        osCtx.drawImage(fImgData, 0, 0);
                        const id = osCtx.getImageData(0, 0, fW, fH);
                        fData = new Uint8Array(id.data.buffer);
                    } else {
                        fData = new Uint8Array(fImgData as ArrayBuffer);
                    }
                } else if (sourceImage) {
                    fData = sourceImage;
                } else {
                    throw new Error("No image data provided and no source image set");
                }

                const fResult = await renderer.final_render(fData, fW, fH, fAdj);

                if (fReqId < latestRequestId) {
                    fResult.free();
                    return;
                }

                const fResData = fResult.data;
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

                // Cancellation check: if a newer request has come in since we started processing (or queued),
                // we technically can't know easily without peeking the queue, but we can track "latest seen".
                if (requestId < latestRequestId) {
                    return;
                }
                latestRequestId = requestId;

                const startTime = performance.now();

                // Determine which image data to use
                let data: Uint8Array;
                if (imageData) {
                    // Use provided image data (stateless mode)
                    if (imageData instanceof ImageBitmap) {
                        const osc = new OffscreenCanvas(width, height);
                        const osCtx = osc.getContext('2d');
                        if (!osCtx) throw new Error("Could not get OffscreenCanvas context");
                        osCtx.drawImage(imageData, 0, 0);
                        const id = osCtx.getImageData(0, 0, width, height);
                        data = new Uint8Array(id.data.buffer);
                    } else {
                        data = new Uint8Array(imageData as ArrayBuffer);
                    }
                } else if (sourceImage) {
                    // Use stored image data (stateful mode)
                    data = sourceImage;
                } else {
                    throw new Error("No image data provided and no source image set");
                }

                // Create ProcessOptions using constructor
                const procOpts = new ProcessOptions(undefined, sourceId);

                const result = await renderer.process_frame(data, width, height, adjustments, procOpts);
                const endTime = performance.now();

                // Check cancellation again before sending back
                if (requestId < latestRequestId) {
                    result.free();
                    return;
                }

                const resultData = result.data; // Uint8Array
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

            case 'FIND_GUIDES': {
                if (!sourceImage) throw new Error("No source image set");
                const { requestId, mode, adjustments } = msg.payload;
                const value = find_guides(sourceImage, sourceWidth, sourceHeight, mode, adjustments);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'CORNERS_FROM_GUIDES': {
                await initializeWasm();
                const { requestId, width, height, guides } = msg.payload;
                const value = corners_from_guides(width, height, guides);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'COVERED_AREA': {
                await initializeWasm();
                const { requestId, width, height, adjustments } = msg.payload;
                const value = covered_area(width, height, adjustments);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'LARGEST_CROP': {
                await initializeWasm();
                const { requestId, width, height, adjustments, aspect, inside } = msg.payload;
                const value = largest_crop(width, height, adjustments, aspect, inside);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'MAP_POINTS': {
                await initializeWasm();
                const { requestId, width, height, adjustments, points, from, to } = msg.payload;
                const value = map_points(width, height, adjustments, points, from, to);
                ctx.postMessage({ type: 'RESULT', payload: { requestId, value } } as WorkerResponse);
                break;
            }

            case 'CANCEL':
                // Update latest request ID to effectively cancel any in-flight work for older IDs
                if (msg.payload.requestId > latestRequestId) {
                    latestRequestId = msg.payload.requestId;
                }
                break;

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
