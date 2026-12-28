//! The functions of [`crate::perspective`], [`crate::guides`] and [`crate::lines`] for
//! JavaScript.

use crate::guides::{GuideMode, GuideProblem, Guides};
use crate::perspective::{Corners, View};
use crate::{CropRect, QuickFixAdjustments};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** Top left, top right, bottom right, bottom left. */
export type Corners = [Position, Position, Position, Position];

/** A line that should be level or upright, on the photo after its lens correction and before the perspective. */
export interface GuideLine {
    from: Position;
    to: Position;
    /** Without it, that of the closer axis. */
    direction?: "vertical" | "horizontal";
}

export type GuideMode = "vertical" | "horizontal" | "both" | "auto";

export interface Guides {
    /** Which lines count. "auto" is like "both", for lines that were found. */
    mode: GuideMode;
    /** Two to four lines. */
    lines: GuideLine[];
    /** From 0 to 1.2. 1, the default, is straight. */
    strength?: number;
    /** From -1 (wider) to 1 (taller), against squashed buildings. */
    aspect?: number;
}

/** Why lines give no corners. */
export type GuideProblem =
    | "tooFewLines"
    | "lineTooShort"
    /** They lie on each other. */
    | "linesTooClose"
    /** No perspective makes all of them straight. */
    | "linesDisagree"
    /** The photo would be torn apart. */
    | "tooStrong";

export type GuideCorners = { corners: Corners; problem?: undefined } | { corners?: undefined; problem: GuideProblem };

export interface CoveredArea {
    /** Clockwise, as fractions of the frame before the crop, like `CropRect`. */
    polygon: Position[];
    /** The part of the frame that shows the photo, from 0 to 1. */
    share: number;
    /** Whether no part of the frame is empty. */
    complete: boolean;
}

/**
 * `photo` is as it was taken (masks, repairs), `upright` is after the lens correction (guides,
 * corners), `frame` is after perspective, flips and rotation (`CropRect`), `result` is after the crop.
 */
export type View = "photo" | "upright" | "frame" | "result";

/** The corners that make lines straight, for a photo of this size. */
export function corners_from_guides(width: number, height: number, guides: Guides): GuideCorners;
/** The part of the frame, before the crop, that shows the photo. */
export function covered_area(width: number, height: number, adjustments: QuickFixAdjustments): CoveredArea;
/**
 * The largest crop without empty corners. `aspect` is width / height in pixels. The result lies
 * inside of `inside`, the crop that is wished for, and is the same if that one already fits.
 */
export function largest_crop(width: number, height: number, adjustments: QuickFixAdjustments, aspect?: number, inside?: CropRect): CropRect | undefined;
/** Moves points from one view to another. Undefined for those that are not in the other one. */
export function map_points(width: number, height: number, adjustments: QuickFixAdjustments, points: Position[], from: View, to: View): (Position | undefined)[];
/** Finds lines that run together in an RGBA photo without adjustments, or undefined if none are clear enough. */
export function find_guides(data: Uint8Array, width: number, height: number, mode?: GuideMode, adjustments?: QuickFixAdjustments): Guides | undefined;
"#;

#[derive(Serialize)]
struct GuideCorners {
    #[serde(skip_serializing_if = "Option::is_none")]
    corners: Option<Corners>,
    #[serde(skip_serializing_if = "Option::is_none")]
    problem: Option<GuideProblem>,
}

type Answer = Result<JsValue, JsValue>;

fn answer(value: &impl Serialize) -> Answer {
    Ok(serde_wasm_bindgen::to_value(value)?)
}

#[wasm_bindgen(skip_typescript)]
pub fn corners_from_guides(width: u32, height: u32, guides: JsValue) -> Answer {
    let guides: Guides = serde_wasm_bindgen::from_value(guides)?;
    let result = crate::guides::corners_from_guides(width, height, &guides);
    answer(&GuideCorners {
        corners: result.ok(),
        problem: result.err(),
    })
}

#[wasm_bindgen(skip_typescript)]
pub fn covered_area(width: u32, height: u32, adjustments: JsValue) -> Answer {
    let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
    answer(&crate::perspective::covered_area(
        width,
        height,
        &adjustments,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn largest_crop(
    width: u32,
    height: u32,
    adjustments: JsValue,
    aspect: Option<f32>,
    inside: JsValue,
) -> Answer {
    let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
    let inside: Option<CropRect> = serde_wasm_bindgen::from_value(inside)?;
    answer(&crate::perspective::largest_crop(
        width,
        height,
        &adjustments,
        aspect,
        inside.as_ref(),
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn map_points(
    width: u32,
    height: u32,
    adjustments: JsValue,
    points: JsValue,
    from: JsValue,
    to: JsValue,
) -> Answer {
    let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
    let points: Vec<[f32; 2]> = serde_wasm_bindgen::from_value(points)?;
    let from: View = serde_wasm_bindgen::from_value(from)?;
    let to: View = serde_wasm_bindgen::from_value(to)?;
    answer(&crate::perspective::map_points(
        width,
        height,
        &adjustments,
        &points,
        from,
        to,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn find_guides(
    data: &[u8],
    width: u32,
    height: u32,
    mode: JsValue,
    adjustments: JsValue,
) -> Answer {
    let mode: Option<GuideMode> = serde_wasm_bindgen::from_value(mode)?;
    let adjustments: Option<QuickFixAdjustments> = serde_wasm_bindgen::from_value(adjustments)?;
    answer(&crate::lines::find_guides_in_photo(
        data,
        width,
        height,
        mode.unwrap_or(GuideMode::Auto),
        adjustments.and_then(|a| a.distortion).as_ref(),
    ))
}
