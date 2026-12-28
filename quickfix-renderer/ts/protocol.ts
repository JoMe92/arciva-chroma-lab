import {
    RendererOptions, QuickFixAdjustments, Stroke, Position, CropRect, Guides, GuideMode, View
} from '../pkg/quickfix_renderer';

/** Plain-object options for initializing the renderer in the worker. */
export type InitOptions = Partial<Pick<RendererOptions, 'preferredBackend' | 'maxPreviewSize'>> & {
    /** @deprecated Use `preferredBackend`. */
    backend?: string;
};

/**
 * Messages sent from the Main Thread (Client) to the Worker.
 */
export type WorkerMessage =
    | { type: 'INIT'; payload: { rendererOptions: InitOptions } }
    | { type: 'SET_IMAGE'; payload: { imageData: ImageBitmap | ArrayBuffer; width: number; height: number } }
    | { type: 'RENDER'; payload: { imageData?: ImageBitmap | ArrayBuffer; width: number; height: number; adjustments: QuickFixAdjustments; requestId: number; sourceId?: string } }
    | { type: 'FINAL_RENDER'; payload: { imageData?: ImageBitmap | ArrayBuffer; width: number; height: number; adjustments: QuickFixAdjustments; requestId: number } }
    | { type: 'CANCEL'; payload: { requestId: number } }
    | { type: 'DISPOSE' }
    | { type: 'UPLOAD_LUT'; payload: { content: string; extension: string } }
    /** The table of a look. Without `content`, the one with this id or all are forgotten. */
    | { type: 'SET_LOOK_LUT'; payload: { content?: string; extension?: string; id?: string } }
    | { type: 'SET_NAMED_IMAGE'; payload: { name: string; data: ArrayBuffer; width: number; height: number } }
    | { type: 'REMOVE_NAMED_IMAGE'; payload: { name: string } }
    // These use the source image and are answered with RESULT.
    | { type: 'LAYER_MASK'; payload: { requestId: number; adjustments: QuickFixAdjustments; index: number; sourceId?: string } }
    | { type: 'HEAL_SOURCE'; payload: { requestId: number; strokes: Stroke[] } }
    | { type: 'FIND_GUIDES'; payload: { requestId: number; mode?: GuideMode; adjustments?: QuickFixAdjustments } }
    // These need no image and are answered with RESULT.
    | { type: 'CORNERS_FROM_GUIDES'; payload: { requestId: number; width: number; height: number; guides: Guides } }
    | { type: 'COVERED_AREA'; payload: { requestId: number; width: number; height: number; adjustments: QuickFixAdjustments } }
    | { type: 'LARGEST_CROP'; payload: { requestId: number; width: number; height: number; adjustments: QuickFixAdjustments; aspect?: number; inside?: CropRect } }
    | { type: 'MAP_POINTS'; payload: { requestId: number; width: number; height: number; adjustments: QuickFixAdjustments; points: Position[]; from: View; to: View } }
    | { type: 'REFINE_MASK'; payload: { requestId: number; data: ArrayBuffer; mask: ArrayBuffer; width: number; height: number; radius: number } };

/** One value from 0 to 255 for each pixel. */
export type MaskImage = { data: Uint8Array; width: number; height: number };
export type { Position };

/**
 * Messages sent from the Worker back to the Main Thread (Client).
 */
export type WorkerResponse =
    | { type: 'INIT_RESULT'; payload: { success: true; backend: string } }
    | { type: 'FRAME_READY'; payload: { requestId: number; imageBitmap: ImageBitmap | ArrayBuffer; width: number; height: number; timing: number } }
    | { type: 'FINAL_RENDER_READY'; payload: { requestId: number; data: ArrayBuffer; width: number; height: number } }
    | { type: 'RESULT'; payload: { requestId: number; value: unknown } }
    | { type: 'ERROR'; payload: { requestId?: number; error: string } };
