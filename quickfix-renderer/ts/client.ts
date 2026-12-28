import { InitOptions, MaskImage, WorkerMessage, WorkerResponse } from './protocol';
import {
    CoveredArea, CropRect, GuideCorners, GuideMode, Guides, Position, QuickFixAdjustments, Stroke, View
} from '../pkg/quickfix_renderer';

/**
 * Client-side wrapper for the Quick Fix Web Worker.
 * Handles worker lifecycle, message passing, and request/response correlation.
 */
export class QuickFixClient {
    private worker: Worker;
    private nextRequestId = 1;
    private pendingRequests = new Map<number, { resolve: (value: any) => void, reject: (reason: any) => void }>();

    private initResolver: ((value: void | PromiseLike<void>) => void) | null = null;
    private initRejecter: ((reason?: any) => void) | null = null;

    /**
     * Creates a new QuickFixClient.
     * @param workerOrUrl - The Worker instance or URL to the worker script.
     */
    constructor(workerOrUrl: string | URL | Worker) {
        if (workerOrUrl instanceof Worker) {
            this.worker = workerOrUrl;
        } else {
            this.worker = new Worker(workerOrUrl, { type: 'module' });
        }
        this.worker.onmessage = this.handleMessage.bind(this);
    }

    private handleMessage(event: MessageEvent<WorkerResponse>) {
        const msg = event.data;
        switch (msg.type) {
            case 'INIT_RESULT':
                if (this.initResolver) {
                    this.initResolver();
                    this.initResolver = null;
                    this.initRejecter = null;
                }
                break;
            case 'FRAME_READY':
                const { requestId, imageBitmap, width, height, timing } = msg.payload;
                const resolver = this.pendingRequests.get(requestId);
                if (resolver) {
                    resolver.resolve({ imageBitmap, width, height, timing });
                    this.pendingRequests.delete(requestId);
                }
                break;
            case 'FINAL_RENDER_READY':
                const { requestId: fReqId, data, width: fW, height: fH } = msg.payload;
                const fResolver = this.pendingRequests.get(fReqId);
                if (fResolver) {
                    fResolver.resolve({ data: new Uint8Array(data), width: fW, height: fH });
                    this.pendingRequests.delete(fReqId);
                }
                break;
            case 'RESULT':
                this.pendingRequests.get(msg.payload.requestId)?.resolve(msg.payload.value);
                this.pendingRequests.delete(msg.payload.requestId);
                break;
            case 'ERROR':
                const { requestId: errReqId, error } = msg.payload;
                if (errReqId && this.pendingRequests.has(errReqId)) {
                    this.pendingRequests.get(errReqId)!.reject(new Error(error));
                    this.pendingRequests.delete(errReqId);
                } else if (this.initRejecter) {
                    this.initRejecter(new Error(error));
                    this.initResolver = null;
                    this.initRejecter = null;
                } else {
                    console.error('QuickFixClient Worker Error:', error);
                }
                break;
        }
    }

    /**
     * Initializes the WASM backend in the worker.
     * @param options - Configuration options for the renderer.
     */
    async init(options: InitOptions = {}): Promise<void> {
        return new Promise((resolve, reject) => {
            this.initResolver = resolve;
            this.initRejecter = reject;
            this.worker.postMessage({
                type: 'INIT',
                payload: { rendererOptions: options }
            } as WorkerMessage);
        });
    }

    /**
     * Sets the source image for subsequent render calls.
     * This allows for stateful rendering without re-transferring the image data.
     * @param imageData - The input image data.
     * @param width - Image width.
     * @param height - Image height.
     */
    async setImage(imageData: ImageBitmap | ArrayBuffer, width: number, height: number): Promise<void> {
        // Transfer buffer if it's an ArrayBuffer
        const transfer: Transferable[] = [];
        if (imageData instanceof ArrayBuffer) {
            transfer.push(imageData);
        }
        if (imageData instanceof ImageBitmap) {
            transfer.push(imageData);
        }

        this.worker.postMessage({
            type: 'SET_IMAGE',
            payload: { imageData, width, height }
        } as WorkerMessage, transfer);
    }

    /**
     * Uploads a raw .cube file content to the worker for parsing and application.
     * @param content - The text content of the .cube file.
     */
    async uploadLut(content: string, extension: string): Promise<void> {
        this.worker.postMessage({
            type: 'UPLOAD_LUT',
            payload: { content, extension }
        } as WorkerMessage);
    }

    /**
     * Keeps the color table of a look in the worker, beside the one of `uploadLut`.
     * It has to arrive before the first render that uses it.
     * @param id - What `lut.externalId` in the adjustments of the look refers to. Without
     * one, looks use the last table.
     */
    uploadLookLut(content: string, extension: string, id?: string): void {
        this.worker.postMessage({ type: 'SET_LOOK_LUT', payload: { content, extension, id } } as WorkerMessage);
    }

    /** Forgets the table of a look, or all of them. */
    removeLookLut(id?: string): void {
        this.worker.postMessage({ type: 'SET_LOOK_LUT', payload: { id } } as WorkerMessage);
    }

    /**
     * Sends a render request to the worker.
     * @param imageData - The input image data (optional if setImage was called).
     * @param width - Image width.
     * @param height - Image height.
     * @param adjustments - The adjustments to apply.
     * @returns A promise resolving to the processed image data.
     */
    render(
        imageData: ImageBitmap | ArrayBuffer | null,
        width: number,
        height: number,
        adjustments: QuickFixAdjustments,
        sourceId?: string
    ): Promise<{ imageBitmap: ImageBitmap | ArrayBuffer, width: number, height: number, timing: number }> {
        const requestId = this.nextRequestId++;

        return new Promise((resolve, reject) => {
            this.pendingRequests.set(requestId, { resolve, reject });

            // Transfer buffer if it's an ArrayBuffer
            const transfer: Transferable[] = [];
            if (imageData instanceof ArrayBuffer) {
                transfer.push(imageData);
            }
            // If ImageBitmap, it's also transferable
            if (imageData instanceof ImageBitmap) {
                transfer.push(imageData);
            }

            this.worker.postMessage({
                type: 'RENDER',
                payload: { requestId, imageData: imageData || undefined, width, height, adjustments, sourceId }
            } as WorkerMessage, transfer);
        });
    }

    /**
     * Sends a final high-res render request to the worker using tiling.
     * @param imageData - The input image data.
     * @param width - Image width.
     * @param height - Image height.
     * @param adjustments - The adjustments to apply.
     * @returns A promise resolving to the raw pixel data.
     */
    finalRender(
        imageData: ImageBitmap | ArrayBuffer | null,
        width: number,
        height: number,
        adjustments: QuickFixAdjustments
    ): Promise<{ data: Uint8Array, width: number, height: number }> {
        const requestId = this.nextRequestId++;

        return new Promise((resolve, reject) => {
            this.pendingRequests.set(requestId, { resolve, reject });

            const transfer: Transferable[] = [];
            if (imageData instanceof ArrayBuffer) {
                transfer.push(imageData);
            }
            if (imageData instanceof ImageBitmap) {
                transfer.push(imageData);
            }

            this.worker.postMessage({
                type: 'FINAL_RENDER',
                payload: { requestId, imageData: imageData || undefined, width, height, adjustments }
            } as WorkerMessage, transfer);
        });
    }

    /**
     * Keeps an RGBA image in the worker that masks and patches refer to by its name.
     * It has to arrive before the first render that uses it.
     */
    setNamedImage(name: string, data: ArrayBuffer, width: number, height: number): void {
        this.worker.postMessage(
            { type: 'SET_NAMED_IMAGE', payload: { name, data, width, height } } as WorkerMessage,
            [data]
        );
    }

    removeNamedImage(name: string): void {
        this.worker.postMessage({ type: 'REMOVE_NAMED_IMAGE', payload: { name } } as WorkerMessage);
    }

    /** How much a layer changes each pixel of the finished source image. */
    layerMask(adjustments: QuickFixAdjustments, index: number, sourceId?: string): Promise<MaskImage> {
        return this.request('LAYER_MASK', { adjustments, index, sourceId });
    }

    /** A place in the source image that looks like the surroundings of what `strokes` cover. */
    healSource(strokes: Stroke[]): Promise<Position | null> {
        return this.request('HEAL_SOURCE', { strokes });
    }

    /** Moves the edges of a mask to those in an RGBA image of the same size. */
    refineMask(
        data: ArrayBuffer,
        mask: ArrayBuffer,
        width: number,
        height: number,
        radius: number
    ): Promise<Uint8Array> {
        return this.request('REFINE_MASK', { data, mask, width, height, radius }, [data, mask]);
    }

    /**
     * Lines of a building in the source image that run together, or undefined if none are clear
     * enough. `adjustments` are only needed for the lens correction.
     */
    findGuides(mode?: GuideMode, adjustments?: QuickFixAdjustments): Promise<Guides | undefined> {
        return this.request('FIND_GUIDES', { mode, adjustments });
    }

    /** The corners for `geometry` that make lines straight, or the problem with the lines. */
    cornersFromGuides(width: number, height: number, guides: Guides): Promise<GuideCorners> {
        return this.request('CORNERS_FROM_GUIDES', { width, height, guides });
    }

    /** The part of the frame, before the crop, that shows the photo. */
    coveredArea(width: number, height: number, adjustments: QuickFixAdjustments): Promise<CoveredArea> {
        return this.request('COVERED_AREA', { width, height, adjustments });
    }

    /** The largest crop without empty corners, see `largest_crop`. */
    largestCrop(
        width: number,
        height: number,
        adjustments: QuickFixAdjustments,
        aspect?: number,
        inside?: CropRect
    ): Promise<CropRect | undefined> {
        return this.request('LARGEST_CROP', { width, height, adjustments, aspect, inside });
    }

    /** Moves points from one view of the photo to another, for example to draw lines on it. */
    mapPoints(
        width: number,
        height: number,
        adjustments: QuickFixAdjustments,
        points: Position[],
        from: View,
        to: View
    ): Promise<(Position | undefined)[]> {
        return this.request('MAP_POINTS', { width, height, adjustments, points, from, to });
    }

    private request<T>(type: WorkerMessage['type'], payload: object, transfer: Transferable[] = []): Promise<T> {
        const requestId = this.nextRequestId++;
        return new Promise((resolve, reject) => {
            this.pendingRequests.set(requestId, { resolve, reject });
            this.worker.postMessage({ type, payload: { ...payload, requestId } } as WorkerMessage, transfer);
        });
    }

    /**
     * Terminates the worker and cleans up resources.
     */
    dispose() {
        this.worker.postMessage({ type: 'DISPOSE' } as WorkerMessage);
        this.worker.terminate();
        this.pendingRequests.forEach(p => p.reject(new Error("Client disposed")));
        this.pendingRequests.clear();
    }
}
