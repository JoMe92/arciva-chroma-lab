use crate::renderer::{RenderedFrame, Renderer, RendererError};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

pub mod api_types;
mod colors;
pub mod geometry;
pub mod grain;
pub mod guides;
pub mod lines;
pub mod look;
pub mod lut_parser;
pub mod masks;
pub mod operations;
pub mod perspective;
pub mod perspective_api;
#[cfg(test)]
mod perspective_tests;
pub mod renderer;
pub mod retouch;
pub mod shaders;
#[cfg(all(target_arch = "wasm32", feature = "webgl2"))]
pub mod webgl;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub mod webgpu;

use api_types::{ProcessOptions, RendererOptions};

#[wasm_bindgen]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CropRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[wasm_bindgen]
pub fn get_opaque_crop(rotation_deg: f32, width: f32, height: f32) -> JsValue {
    let rect = calculate_opaque_crop_rect(rotation_deg, width, height);
    serde_wasm_bindgen::to_value(&rect).unwrap()
}

use crate::api_types::Lut3DSettings;

#[derive(Serialize, Deserialize)]
struct LutResult {
    data: Vec<f32>,
    size: u32,
}

#[wasm_bindgen]
pub fn parse_cube_lut(content: &str) -> Result<JsValue, JsValue> {
    // Legacy support or default to .cube
    parse_lut(content, "cube")
}

#[wasm_bindgen]
pub fn parse_lut(content: &str, ext: &str) -> Result<JsValue, JsValue> {
    let (data, size) = lut_parser::parse_lut(content, ext).map_err(|e| JsValue::from_str(&e))?;
    let res = LutResult { data, size };
    Ok(serde_wasm_bindgen::to_value(&res)?)
}

pub fn calculate_opaque_crop_rect(rotation_deg: f32, width: f32, height: f32) -> CropRect {
    let rotation_rad = rotation_deg.to_radians();
    let (new_w, new_h) = geometry::calculate_largest_interior_rect(width, height, rotation_rad);

    let nw = new_w / width;
    let nh = new_h / height;

    CropRect {
        x: (1.0 - nw) / 2.0,
        y: (1.0 - nh) / 2.0,
        width: nw,
        height: nh,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CropSettings {
    pub rotation: Option<f32>,
    // The TypeScript interface documents the snake_case spelling.
    #[serde(alias = "aspect_ratio")]
    pub aspect_ratio: Option<f32>,
    pub rect: Option<CropRect>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ExposureSettings {
    pub exposure: Option<f32>,
    pub contrast: Option<f32>,
    pub highlights: Option<f32>,
    pub shadows: Option<f32>,
    /// The brightest tones, from -1 (darker) to 1 (brighter).
    pub whites: Option<f32>,
    /// The darkest tones, from -1 (darker) to 1 (brighter).
    pub blacks: Option<f32>,
    /// The middle, from -1 to 1. Black and white stay.
    pub brightness: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ColorSettings {
    pub temperature: Option<f32>,
    pub tint: Option<f32>,
    /// From -1 (gray) to 1 (twice as colorful).
    pub saturation: Option<f32>,
    /// Like the saturation, but the paler a color is, the more it changes.
    pub vibrance: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GrainSettings {
    pub amount: f32, // 0.0 to 1.0
    /// "fine", "medium" or "coarse", for the simple grain without a profile.
    #[serde(default)]
    pub size: String,
    pub seed: Option<u64>,

    /// The `id` of one of the [`grain::GRAIN_PROFILES`]. An unknown one is like none. All
    /// that follows only counts with a profile.
    pub profile: Option<String>,
    /// Times the size of the grain of the profile, from 0.5 to 2.
    pub scale: Option<f32>,
    /// From 0 (even) to 1 (clumps). 0.5 is that of the profile.
    pub roughness: Option<f32>,
    /// "small", "medium" or "large", which makes the grain finer.
    pub format: Option<String>,
    /// From 0 (gray) to 1 (independent colors). The default is that of the profile.
    pub color: Option<f32>,
    /// How much grain the tones get, from 0 to 1.
    pub shadows: Option<f32>,
    pub midtones: Option<f32>,
    pub highlights: Option<f32>,
    /// Only if the pixels to render are a part of a photo.
    pub photo: Option<GrainPhoto>,
}

/// The whole, uncropped photo in pixels of the part that is rendered, and where the part is.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GrainPhoto {
    pub width: f64,
    pub height: f64,
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeometrySettings {
    pub vertical: Option<f32>,
    pub horizontal: Option<f32>,
    pub flip_vertical: Option<bool>,
    pub flip_horizontal: Option<bool>,
    /// The places of the upright photo that become the corners of the frame: top left, top
    /// right, bottom right, bottom left. They can lie outside of it. Corners that are
    /// crossed or otherwise useless are ignored.
    pub corners: Option<perspective::Corners>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DenoiseSettings {
    pub luminance: f32,
    pub color: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CurvePoint {
    pub x: f32, // 0.0 to 1.0
    pub y: f32, // 0.0 to 1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ChannelCurve {
    pub points: Vec<CurvePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CurvesSettings {
    pub intensity: f32,
    pub master: Option<ChannelCurve>,
    pub red: Option<ChannelCurve>,
    pub green: Option<ChannelCurve>,
    pub blue: Option<ChannelCurve>,
    /// Changes the brightness and keeps the color.
    pub luminance: Option<ChannelCurve>,
}

/// The tones from `black` to `white` are spread from `out_black` to `out_white`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LevelRange {
    pub black: f32,
    pub white: f32,
    /// More than 1 makes the middle brighter.
    pub gamma: f32,
    pub out_black: f32,
    pub out_white: f32,
}

impl Default for LevelRange {
    fn default() -> Self {
        Self {
            black: 0.0,
            white: 1.0,
            gamma: 1.0,
            out_black: 0.0,
            out_white: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct LevelsSettings {
    pub master: Option<LevelRange>,
    pub red: Option<LevelRange>,
    pub green: Option<LevelRange>,
    pub blue: Option<LevelRange>,
}

/// What the scan of a negative shows for black and white, from 0 to 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct NegativeRange {
    /// The film without a picture, such as the space between two photos.
    pub base: f32,
    /// The densest part, which becomes white.
    pub dense: f32,
    /// More than 1 makes the middle brighter.
    pub gamma: f32,
}

impl Default for NegativeRange {
    fn default() -> Self {
        Self {
            base: 1.0,
            dense: 0.0,
            gamma: 1.0,
        }
    }
}

/// Each channel has its own range, which takes away the orange of color film.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct NegativeSettings {
    pub red: NegativeRange,
    pub green: NegativeRange,
    pub blue: NegativeRange,
}

/// One color wheel.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct GradingWheel {
    pub hue: f32,        // 0..360
    pub saturation: f32, // 0..1
    pub luminance: f32,  // -1..1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ColorGradingSettings {
    pub shadows: GradingWheel,
    pub midtones: GradingWheel,
    pub highlights: GradingWheel,
    pub global: GradingWheel,
    /// How much the three parts overlap, from 0 to 1.
    pub blending: f32,
    /// More than 0 makes more tones shadows, less than 0 highlights.
    pub balance: f32,
}

impl Default for ColorGradingSettings {
    fn default() -> Self {
        Self {
            shadows: GradingWheel::default(),
            midtones: GradingWheel::default(),
            highlights: GradingWheel::default(),
            global: GradingWheel::default(),
            blending: 0.5,
            balance: 0.0,
        }
    }
}

/// Shades of gray instead of colors. Each value makes a color darker (-1) or brighter (1).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct BlackWhiteSettings {
    /// Switched off, the photo keeps its colors and the settings their values.
    pub enabled: bool,
    pub red: f32,
    pub orange: f32,
    pub yellow: f32,
    pub green: f32,
    pub aqua: f32,
    pub blue: f32,
    pub purple: f32,
    pub magenta: f32,
}

impl Default for BlackWhiteSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            red: 0.0,
            orange: 0.0,
            yellow: 0.0,
            green: 0.0,
            aqua: 0.0,
            blue: 0.0,
            purple: 0.0,
            magenta: 0.0,
        }
    }
}

/// Changes colors that are similar to one that was picked, given as HSL.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PointColor {
    pub hue: f32,        // 0..360
    pub saturation: f32, // 0..1
    pub luminance: f32,  // 0..1
    /// Colors further away than this do not change.
    pub hue_range: f32, // degrees
    pub saturation_range: f32,
    pub luminance_range: f32,
    // From -1 to 1, like those of `HslRangeSettings`.
    pub hue_shift: f32,
    pub saturation_shift: f32,
    pub luminance_shift: f32,
    /// How much similar colors become the picked one, from 0 to 1. Evens out skin.
    pub uniformity: f32,
}

impl Default for PointColor {
    fn default() -> Self {
        Self {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.0,
            hue_range: 30.0,
            saturation_range: 0.5,
            luminance_range: 0.5,
            hue_shift: 0.0,
            saturation_shift: 0.0,
            luminance_shift: 0.0,
            uniformity: 0.0,
        }
    }
}

impl PointColor {
    pub(crate) fn changes(&self) -> bool {
        let shifts = [
            self.hue_shift,
            self.saturation_shift,
            self.luminance_shift,
            self.uniformity,
        ];
        shifts.iter().any(|shift| *shift != 0.0)
    }
}

/// Removes color fringes at strong edges, from 0 to 1.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct DefringeSettings {
    pub purple: f32,
    pub green: f32,
}

/// Contrast of fine structures, between sharpening and clarity.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TextureSettings {
    pub amount: f32, // -1.0 to 1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct HslRangeSettings {
    pub hue: f32, // Offset degrees or normalized? Let's use -1.0 to 1.0 (mapped to e.g. -30 to 30 deg)
    pub saturation: f32, // -1.0 to 1.0 (offset)
    pub luminance: f32, // -1.0 to 1.0 (offset)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SplitToningSettings {
    pub shadow_hue: f32,    // 0..360
    pub shadow_sat: f32,    // 0..1
    pub highlight_hue: f32, // 0..360
    pub highlight_sat: f32, // 0..1
    pub balance: f32,       // -1..1
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct HslSettings {
    pub red: HslRangeSettings,
    pub orange: HslRangeSettings,
    pub yellow: HslRangeSettings,
    pub green: HslRangeSettings,
    pub aqua: HslRangeSettings,
    pub blue: HslRangeSettings,
    pub purple: HslRangeSettings,
    pub magenta: HslRangeSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct QuickFixAdjustments {
    pub crop: Option<CropSettings>,
    pub exposure: Option<ExposureSettings>,
    pub color: Option<ColorSettings>,
    pub curves: Option<CurvesSettings>,
    pub hsl: Option<HslSettings>,
    pub split_toning: Option<SplitToningSettings>,
    pub grain: Option<GrainSettings>,
    pub geometry: Option<GeometrySettings>,
    pub denoise: Option<DenoiseSettings>,

    pub lut: Option<Lut3DSettings>,
    pub vignette: Option<VignetteSettings>,
    pub sharpen: Option<SharpenSettings>,
    pub clarity: Option<ClaritySettings>,
    pub dehaze: Option<DehazeSettings>,
    pub distortion: Option<LensDistortionSettings>,

    pub levels: Option<LevelsSettings>,
    pub color_grading: Option<ColorGradingSettings>,
    pub black_white: Option<BlackWhiteSettings>,
    pub point_colors: Option<Vec<PointColor>>,
    pub texture: Option<TextureSettings>,
    pub defringe: Option<DefringeSettings>,
    /// Turns the scan of a negative into a photo, before all other tones and colors.
    pub negative: Option<NegativeSettings>,

    /// A step between all of these and the layers.
    pub look: Option<look::LookSettings>,

    /// Repairs of single places, applied before everything else.
    pub retouch: Option<Vec<retouch::Retouch>>,
    /// Adjustments of parts of the photo, the lowest layer first.
    pub layers: Option<Vec<Layer>>,
}

/// Adjustments that a layer can have. The others only make sense for a whole photo.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct LayerAdjustments {
    pub exposure: Option<ExposureSettings>,
    pub color: Option<ColorSettings>,
    pub curves: Option<CurvesSettings>,
    pub hsl: Option<HslSettings>,
    pub split_toning: Option<SplitToningSettings>,
    pub dehaze: Option<DehazeSettings>,
    pub clarity: Option<ClaritySettings>,
    pub sharpen: Option<SharpenSettings>,
    pub levels: Option<LevelsSettings>,
    pub color_grading: Option<ColorGradingSettings>,
    pub black_white: Option<BlackWhiteSettings>,
    pub point_colors: Option<Vec<PointColor>>,
    pub texture: Option<TextureSettings>,
}

impl LayerAdjustments {
    pub(crate) fn is_empty(&self) -> bool {
        self.exposure.is_none()
            && self.color.is_none()
            && self.curves.is_none()
            && self.hsl.is_none()
            && self.split_toning.is_none()
            && self.dehaze.is_none()
            && self.clarity.is_none()
            && self.sharpen.is_none()
            && self.levels.is_none()
            && self.color_grading.is_none()
            && self.black_white.is_none()
            && self.point_colors.is_none()
            && self.texture.is_none()
    }

    pub(crate) fn to_adjustments(&self) -> QuickFixAdjustments {
        let layer = self.clone();
        QuickFixAdjustments {
            exposure: layer.exposure,
            color: layer.color,
            curves: layer.curves,
            hsl: layer.hsl,
            split_toning: layer.split_toning,
            dehaze: layer.dehaze,
            clarity: layer.clarity,
            sharpen: layer.sharpen,
            levels: layer.levels,
            color_grading: layer.color_grading,
            black_white: layer.black_white,
            point_colors: layer.point_colors,
            texture: layer.texture,
            ..Default::default()
        }
    }
}

fn yes() -> bool {
    true
}

fn full() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Layer {
    #[serde(default = "yes")]
    pub enabled: bool,
    /// From 0 to 1.
    #[serde(default = "full")]
    pub opacity: f32,
    #[serde(default)]
    pub adjustments: LayerAdjustments,
    /// Without any part, the layer changes the whole photo.
    #[serde(default)]
    pub mask: Vec<masks::MaskPart>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct VignetteSettings {
    pub amount: f32, // 0.0 to 1.0 (or -1.0 to 1.0 if supporting white vignette?) Users usually want dark. Let's assume -1.0 to 1.0 where < 0 is dark.
    pub midpoint: f32, // 0.0 to 1.0 (size of clear area)
    pub roundness: f32, // -1.0 to 1.0 (shape, square vs circle)
    pub feather: f32, // 0.0 to 1.0 (smoothness)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SharpenSettings {
    pub amount: f32,    // 0.0 to 1.0 (or higher)
    pub radius: f32,    // 0.0 to ... px
    pub threshold: f32, // 0.0 to 255.0
    /// From 0 (everything) to 1 (only strong edges).
    #[serde(default)]
    pub masking: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClaritySettings {
    pub amount: f32, // -1.0 to 1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DehazeSettings {
    pub amount: f32, // 0.0 to 1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LensDistortionSettings {
    pub k1: f32, // Main radial distortion
    pub k2: f32, // Secondary radial distortion
                 // We could add centers or scale, but let's stick to k1/k2 for now
}

#[wasm_bindgen(typescript_custom_section)]
const TS_APPEND_CONTENT: &'static str = r#"
export interface CropRect {
    x: number;
    y: number;
    width: number;
    height: number;
}

export interface LutResult {
    data: Float32Array;
    size: number;
}

export function parse_cube_lut(content: string): LutResult;

export class QuickFixRenderer {
  free(): void;
  static init(options?: RendererOptions): Promise<QuickFixRenderer>;
  backend: string;
  process_frame(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments, options?: ProcessOptions): Promise<FrameResult>;
  render_to_canvas(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments, canvas: HTMLCanvasElement): Promise<void>;
  final_render(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments): Promise<FrameResult>;
  set_lut(lut: LutResult, id?: string): Promise<void>;
  /**
   * Keeps the table of a look, beside those of `set_lut`. A look uses the one that its
   * `lut.externalId` names, or the last one if it names none. `null` forgets the table
   * with this id, or all of them.
   */
  set_look_lut(lut: LutResult | null, id?: string): void;
  /** Keeps an RGBA image that masks and patches can refer to by its name. */
  set_image(name: string, data: Uint8Array, width: number, height: number): void;
  remove_image(name: string): void;
  /** How much a layer changes each pixel of the finished frame, from 0 to 255. */
  layer_mask(data: Uint8Array, width: number, height: number, adjustments: QuickFixAdjustments, index: number): MaskResult;
}

export function get_opaque_crop(rotation_deg: number, width: number, height: number): CropRect;

export interface CropSettings {
    rotation?: number;
    aspect_ratio?: number;
    rect?: CropRect;
}

export interface ExposureSettings {
    exposure?: number;
    contrast?: number;
    highlights?: number;
    highlight_saturation?: number;
    shadows?: number;
    shadow_saturation?: number;
    /** The brightest and the darkest tones, from -1 (darker) to 1 (brighter). */
    whites?: number;
    blacks?: number;
    /** The middle, from -1 to 1. Black and white stay. */
    brightness?: number;
}

export interface ColorSettings {
    temperature?: number;
    tint?: number;
    saturation?: number;
    vibrance?: number;
}

export interface GrainSettings {
    /** From 0 to 1. */
    amount: number;
    /** The simple grain, which counts in pixels of the result. Ignored with a profile. */
    size?: "fine" | "medium" | "coarse";
    /** Set once for each photo, so that not all of them have the same grain. */
    seed?: number;
    /** A film, see `GRAIN_PROFILES`. The fields below only count with one. */
    profile?: string;
    /** Size of the grain compared with that of the film, from 0.5 to 2. The default is 1. */
    scale?: number;
    /** From 0 (even) to 1 (clumps). The default 0.5 is that of the film. */
    roughness?: number;
    /** 35 mm, 6x7 or 4x5. A larger film has finer grain. */
    format?: "small" | "medium" | "large";
    /** From 0 (gray) to 1 (independent colors). The default is that of the film. */
    color?: number;
    /** How much grain the tones get, from 0 to 1. The default is 1. */
    shadows?: number;
    midtones?: number;
    highlights?: number;
    /** Only if `data` is a part of a photo. Not to be saved. */
    photo?: GrainPhoto;
}

/** The whole, uncropped photo in pixels of the part that is rendered. */
export interface GrainPhoto {
    width: number;
    height: number;
    /** Left and top of the part in it. */
    x: number;
    y: number;
}

export interface GeometrySettings {
    vertical?: number;
    horizontal?: number;
    flipVertical?: boolean;
    flipHorizontal?: boolean;
    /**
     * The places of the upright photo that become the corners of the frame: top left, top
     * right, bottom right, bottom left. Fractions, also outside of 0 to 1. They work before
     * the sliders, on the photo without flips. Useless ones, such as crossed ones, are ignored.
     */
    corners?: Corners;
    /** How the corners were found. The renderer ignores it. */
    guides?: Guides;
}

export interface DenoiseSettings {
    luminance: number;
    color: number;
}

export interface CurvesSettings {
    intensity: number;
    master?: ChannelCurve;
    red?: ChannelCurve;
    green?: ChannelCurve;
    blue?: ChannelCurve;
    /** Changes the brightness and keeps the color. */
    luminance?: ChannelCurve;
}

/** The tones from `black` to `white` are spread from `outBlack` to `outWhite`. */
export interface LevelRange {
    black?: number;
    white?: number;
    /** More than 1 makes the middle brighter. */
    gamma?: number;
    outBlack?: number;
    outWhite?: number;
}

export interface LevelsSettings {
    master?: LevelRange;
    red?: LevelRange;
    green?: LevelRange;
    blue?: LevelRange;
}

/** What the scan of a negative shows for black and white, from 0 to 1. */
export interface NegativeRange {
    /** The film without a picture, such as the space between two photos. */
    base?: number;
    /** The densest part, which becomes white. */
    dense?: number;
    /** More than 1 makes the middle brighter. */
    gamma?: number;
}

/** Each channel has its own range, which takes away the orange of color film. */
export interface NegativeSettings {
    red?: NegativeRange;
    green?: NegativeRange;
    blue?: NegativeRange;
}

export interface GradingWheel {
    /** From 0 to 360. */
    hue?: number;
    /** From 0 to 1. */
    saturation?: number;
    /** From -1 to 1. */
    luminance?: number;
}

export interface ColorGradingSettings {
    shadows?: GradingWheel;
    midtones?: GradingWheel;
    highlights?: GradingWheel;
    global?: GradingWheel;
    /** How much the three parts overlap, from 0 to 1. The default is 0.5. */
    blending?: number;
    /** More than 0 makes more tones shadows, less than 0 highlights. */
    balance?: number;
}

/** Shades of gray. Each value makes a color darker (-1) or brighter (1). */
export type BlackWhiteSettings = { enabled?: boolean } & Partial<Record<keyof HslSettings, number>>;

/** Changes colors that are similar to one that was picked, given as HSL. */
export interface PointColor {
    /** From 0 to 360. */
    hue: number;
    saturation: number;
    luminance: number;
    /** Colors further away do not change. In degrees, 30 by default. */
    hueRange?: number;
    /** 0.5 by default. */
    saturationRange?: number;
    luminanceRange?: number;
    /** From -1 to 1. */
    hueShift?: number;
    saturationShift?: number;
    luminanceShift?: number;
    /** How much similar colors become the picked one, from 0 to 1. */
    uniformity?: number;
}

/** Removes color fringes at strong edges, from 0 to 1. */
export interface DefringeSettings {
    purple?: number;
    green?: number;
}

export interface TextureSettings {
    /** From -1 to 1. */
    amount: number;
}

export interface HslRangeSettings {
    hue: number;
    saturation: number;
    luminance: number;
}

export interface HslSettings {
    red: HslRangeSettings;
    orange: HslRangeSettings;
    yellow: HslRangeSettings;
    green: HslRangeSettings;
    aqua: HslRangeSettings;
    blue: HslRangeSettings;
    purple: HslRangeSettings;
    magenta: HslRangeSettings;
}

export interface SplitToningSettings {
    shadowHue: number;
    shadowSat: number;
    highlightHue: number;
    highlightSat: number;
    balance: number;
}

export interface VignetteSettings {
    amount: number;
    midpoint: number;
    roundness: number;
    feather: number;
}

export interface SharpenSettings {
    amount: number;
    radius: number;
    threshold: number;
    /** From 0 (everything) to 1 (only strong edges). */
    masking?: number;
}

export interface ClaritySettings {
    amount: number;
}

export interface DehazeSettings {
    amount: number;
}

export interface LensDistortionSettings {
    k1: number;
    k2: number;
}

export interface ChannelCurve {
    points: CurvePoint[];
}

export interface CurvePoint {
    x: number;
    y: number;
}

export interface QuickFixAdjustments {
    crop?: CropSettings;
    exposure?: ExposureSettings;
    color?: ColorSettings;
    curves?: CurvesSettings;
    hsl?: HslSettings;
    splitToning?: SplitToningSettings;
    grain?: GrainSettings;
    geometry?: GeometrySettings;
    denoise?: DenoiseSettings;
    lut?: Lut3DSettings; // includes externalId
    vignette?: VignetteSettings;
    sharpen?: SharpenSettings;
    clarity?: ClaritySettings;
    dehaze?: DehazeSettings;
    distortion?: LensDistortionSettings;
    levels?: LevelsSettings;
    colorGrading?: ColorGradingSettings;
    blackWhite?: BlackWhiteSettings;
    pointColors?: PointColor[];
    texture?: TextureSettings;
    defringe?: DefringeSettings;
    /** Turns the scan of a negative into a photo, before all other tones and colors. */
    negative?: NegativeSettings;
    look?: LookSettings;
    /** Repairs of single places, applied before everything else. */
    retouch?: Retouch[];
    /** Adjustments of parts of the photo, the lowest layer first. At most 16. */
    layers?: Layer[];
}

/** Fractions of the width and height of the photo before geometry and crop. */
export type Position = [number, number];

/** A line drawn with a round brush. */
export interface Stroke {
    /** `x, y, x, y, …`, as in `Position`. */
    points: number[];
    /** Fraction of the long edge of the photo. */
    radius: number;
    /** From 0 (soft) to 1 (sharp). */
    hardness?: number;
    opacity?: number;
    /** Takes away what earlier strokes painted. */
    erase?: boolean;
}

export type MaskShape =
    /** Everything before `from`, nothing after `to`. */
    | { type: "linear"; from: Position; to: Position }
    /** The inside of an ellipse. The radii are fractions of the long edge. */
    | { type: "radial"; center: Position; radius: [number, number]; angle?: number; feather?: number }
    | { type: "brush"; strokes: Stroke[] }
    /** The brightness of an image of the whole photo, see `set_image`. */
    | { type: "image"; image: string; quarters?: number; feather?: number }
    /** By brightness before all adjustments, from 0 to 1. */
    | { type: "luma"; min: number; max: number; feather?: number }
    /** By color before all adjustments, red, green and blue from 0 to 1. */
    | { type: "color"; color: [number, number, number]; tolerance: number; feather?: number };

/** `op` says how a part changes the mask of the parts before it. */
export type MaskPart = MaskShape & { op?: "add" | "subtract" | "intersect"; invert?: boolean };

export type LayerAdjustments = Pick<QuickFixAdjustments,
    "exposure" | "color" | "curves" | "hsl" | "splitToning" | "dehaze" | "clarity" | "sharpen" |
    "levels" | "colorGrading" | "blackWhite" | "pointColors" | "texture">;

/** The table of its `lut` comes from `set_look_lut`. */
export type LookAdjustments = LayerAdjustments & Pick<QuickFixAdjustments, "lut" | "grain" | "vignette">;

/**
 * A step after the light and color of the photo and before its `lut` and layers.
 * The `grain` and `vignette` of the look only count if the photo has none itself.
 */
export interface LookSettings {
    /** Only for the interface, like `name`. */
    id?: string;
    name?: string;
    /** From 0 to 1, which is the default. */
    strength?: number;
    adjustments?: LookAdjustments;
}

export interface Layer {
    enabled?: boolean;
    opacity?: number;
    adjustments?: LayerAdjustments;
    /** Without any part, the layer changes the whole photo. */
    mask?: MaskPart[];
}

export type Retouch =
    /** `offset` leads from the place to its source, as fractions of width and height. */
    | { type: "clone" | "heal"; strokes: Stroke[]; offset: Position; opacity?: number }
    /** An image instead of the part `[x, y, width, height]`, see `set_image`. */
    | { type: "patch"; image: string; rect: [number, number, number, number]; quarters?: number; opacity?: number };

/** A source for healing that looks like the surroundings, or undefined without room for one. */
export function find_heal_source(data: Uint8Array, width: number, height: number, strokes: Stroke[]): Position | undefined;

"#;

impl QuickFixAdjustments {
    pub fn new() -> QuickFixAdjustments {
        QuickFixAdjustments::default()
    }

    /// Images that have to be there for a complete result, each once.
    pub fn image_names(&self) -> Vec<&str> {
        let retouch = self.retouch.iter().flatten().filter_map(|step| match step {
            retouch::Retouch::Patch { image, .. } => Some(image.as_str()),
            _ => None,
        });
        let layers = self.layers.iter().flatten();
        let masks = layers
            .flat_map(|layer| &layer.mask)
            .filter_map(|part| match &part.shape {
                masks::MaskShape::Image { image, .. } => Some(image.as_str()),
                _ => None,
            });
        let mut names: Vec<&str> = retouch.chain(masks).collect();
        names.sort_unstable();
        names.dedup();
        names
    }
}

#[wasm_bindgen]
pub struct FrameResult {
    data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    histogram: Vec<u32>,
}

#[wasm_bindgen]
impl FrameResult {
    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Vec<u8> {
        self.data.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn histogram(&self) -> Vec<u32> {
        self.histogram.clone()
    }
}

/// One value for each pixel.
#[wasm_bindgen]
pub struct MaskResult {
    data: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

#[wasm_bindgen]
impl MaskResult {
    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Vec<u8> {
        self.data.clone()
    }
}

fn rgba_image(data: &[u8], width: u32, height: u32) -> Result<image::RgbaImage, String> {
    image::RgbaImage::from_raw(width, height, data.to_vec())
        .ok_or_else(|| "Invalid buffer size".to_string())
}

#[wasm_bindgen(skip_typescript)]
pub fn find_heal_source(
    data: &[u8],
    width: u32,
    height: u32,
    strokes: JsValue,
) -> Result<Option<Vec<f32>>, JsValue> {
    let strokes: Vec<masks::Stroke> = serde_wasm_bindgen::from_value(strokes)?;
    let photo = rgba_image(data, width, height)?;
    Ok(retouch::find_source(&photo, &strokes).map(|offset| offset.to_vec()))
}

/// Moves the edges of a mask, one value per pixel, to those in an RGBA photo of the same
/// size. `radius` is how far an edge can move, in pixels.
#[wasm_bindgen]
pub fn refine_mask(data: &[u8], mask: &[u8], width: u32, height: u32, radius: u32) -> Vec<u8> {
    masks::refine(data, mask, width as usize, height as usize, radius as usize)
}

// Legacy CPU synchronous entry point - kept for backward compat or direct usage
#[wasm_bindgen]
pub fn process_frame_sync(
    data: &mut [u8],
    width: u32,
    height: u32,
    adjustments: JsValue,
) -> Result<FrameResult, JsValue> {
    let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
    // Sync version does not support LUT for now
    let (data, w, h, histogram) =
        operations::process_frame_internal(data, width, height, &adjustments, None)
            .map_err(JsValue::from)?;

    Ok(FrameResult {
        data,
        width: w,
        height: h,
        histogram,
    })
}

type LutStore = std::collections::HashMap<String, (Vec<f32>, u32)>;

/// The table that the settings name, or the active one if they name none.
fn find_lut<'a>(
    luts: &'a LutStore,
    active: &Option<String>,
    settings: Option<&Lut3DSettings>,
) -> Option<look::Lut<'a>> {
    let named = settings.and_then(|lut| lut.external_id.as_deref());
    let (data, size) = luts.get(named.or(active.as_deref())?)?;
    Some((data.as_slice(), *size))
}

// CPU Renderer wrapper to fit Renderer trait
#[derive(Default)]
struct CpuRenderer {
    luts: LutStore,
    active_lut: Option<String>,
    look_luts: LutStore,
    active_look_lut: Option<String>,
    pipeline: operations::PreviewPipeline,
}

#[async_trait::async_trait(?Send)]
impl Renderer for CpuRenderer {
    async fn init(&mut self) -> Result<(), RendererError> {
        Ok(())
    }

    async fn set_lut(
        &mut self,
        id: Option<&str>,
        data: &[f32],
        size: u32,
    ) -> Result<(), RendererError> {
        let id = id
            .map(|s| s.to_string())
            .unwrap_or_else(|| "default".to_string());
        self.luts.insert(id.clone(), (data.to_vec(), size));
        self.active_lut = Some(id);
        Ok(())
    }

    fn set_look_lut(
        &mut self,
        id: Option<&str>,
        lut: Option<(Vec<f32>, u32)>,
    ) -> Result<(), RendererError> {
        match (lut, id) {
            (Some(lut), id) => {
                let id = id.unwrap_or("default").to_string();
                self.look_luts.insert(id.clone(), lut);
                self.active_look_lut = Some(id);
            }
            (None, Some(id)) => {
                self.look_luts.remove(id);
            }
            (None, None) => self.look_luts.clear(),
        }
        Ok(())
    }

    fn look_lut(&self, settings: &QuickFixAdjustments) -> Option<look::Lut<'_>> {
        let lut = settings.look.as_ref()?.adjustments.lut.as_ref()?;
        find_lut(&self.look_luts, &self.active_look_lut, Some(lut))
    }

    fn pipeline(&mut self) -> Option<&mut operations::PreviewPipeline> {
        Some(&mut self.pipeline)
    }

    async fn render(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        settings: &QuickFixAdjustments,
        _source_id: Option<&str>,
    ) -> Result<RenderedFrame, RendererError> {
        let photo = find_lut(&self.luts, &self.active_lut, settings.lut.as_ref());
        // Not `self.look_lut`, which would borrow the pipeline as well.
        let look_settings = settings.look.as_ref();
        let look = look_settings
            .and_then(|look| look.adjustments.lut.as_ref())
            .and_then(|lut| find_lut(&self.look_luts, &self.active_look_lut, Some(lut)));
        let luts = look::Luts { photo, look };

        let (data, width, height, histogram) = self
            .pipeline
            .process(data, width, height, settings, luts)
            .map_err(RendererError::RenderFailed)?;
        Ok(RenderedFrame {
            data,
            width,
            height,
            histogram,
        })
    }
    async fn render_to_canvas(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        settings: &QuickFixAdjustments,
        canvas: &web_sys::HtmlCanvasElement,
        _source_id: Option<&str>,
    ) -> Result<(), RendererError> {
        let frame = self.render(data, width, height, settings, None).await?;
        draw(&frame, canvas)
    }
}

#[wasm_bindgen]
pub struct QuickFixRenderer {
    renderer: Box<dyn Renderer>,
    backend_name: String,
    lut_cache: Option<(Vec<f32>, u32)>,
}

/// Draws a finished frame with the 2D context.
fn draw(frame: &RenderedFrame, canvas: &web_sys::HtmlCanvasElement) -> Result<(), RendererError> {
    let (w, h) = (frame.width, frame.height);
    if canvas.width() != w || canvas.height() != h {
        canvas.set_width(w);
        canvas.set_height(h);
    }
    let ctx = canvas
        .get_context("2d")
        .map_err(|_| RendererError::RenderFailed("Failed to get 2d context".into()))?
        .ok_or(RendererError::RenderFailed(
            "Failed to get 2d context".into(),
        ))?
        .dyn_into::<web_sys::CanvasRenderingContext2d>()
        .map_err(|_| RendererError::RenderFailed("Failed to cast to 2d context".into()))?;
    let clamped = wasm_bindgen::Clamped(&frame.data[..]);
    let image_data = web_sys::ImageData::new_with_u8_clamped_array_and_sh(clamped, w, h)
        .map_err(|e| RendererError::RenderFailed(format!("{:?}", e)))?;
    ctx.put_image_data(&image_data, 0.0, 0.0)
        .map_err(|e| RendererError::RenderFailed(format!("{:?}", e)))
}

#[wasm_bindgen]
impl QuickFixRenderer {
    // Replaces the old create method with init, matching the requirement
    pub async fn init(options: Option<RendererOptions>) -> Result<QuickFixRenderer, JsValue> {
        let options = options.unwrap_or(RendererOptions {
            preferred_backend: None,
            max_preview_size: None,
        });

        let force = options.preferred_backend.as_deref();

        // 1. Try WebGPU
        #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
        if force.is_none() || force == Some("webgpu") {
            let mut renderer = webgpu::WebGpuRenderer::new();
            if renderer.init().await.is_ok() {
                return Ok(QuickFixRenderer {
                    renderer: Box::new(renderer),
                    backend_name: "webgpu".to_string(),
                    lut_cache: None,
                });
            } else if force == Some("webgpu") {
                return Err(JsValue::from_str("WebGPU forced but failed to initialize"));
            }
        }

        // 2. Try WebGL2
        #[cfg(all(target_arch = "wasm32", feature = "webgl2"))]
        if force.is_none() || force == Some("webgl2") {
            let mut renderer = webgl::WebGlRenderer::new();
            if renderer.init().await.is_ok() {
                return Ok(QuickFixRenderer {
                    renderer: Box::new(renderer),
                    backend_name: "webgl2".to_string(),
                    lut_cache: None,
                });
            } else if force == Some("webgl2") {
                return Err(JsValue::from_str("WebGL2 forced but failed to initialize"));
            }
        }

        // 3. Fallback to CPU
        if force.is_none() || force == Some("cpu") {
            return Ok(QuickFixRenderer {
                renderer: Box::new(CpuRenderer::default()),
                backend_name: "cpu".to_string(),
                lut_cache: None,
            });
        }

        Err(JsValue::from_str(
            "The requested backend is not part of this build",
        ))
    }

    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.backend_name.clone()
    }

    pub async fn process_frame(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: JsValue,
        options: Option<ProcessOptions>,
    ) -> Result<FrameResult, JsValue> {
        let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;

        let source_id = options.as_ref().and_then(|o| o.source_id.as_deref());

        let frame = match self.crop_for_gpu(data, width, height, &adjustments).await? {
            Some((data, width, height, effects)) => {
                self.renderer
                    .render(&data, width, height, &effects, None)
                    .await
            }
            None => {
                self.renderer
                    .render(data, width, height, &adjustments, source_id)
                    .await
            }
        }
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

        Ok(FrameResult {
            data: frame.data,
            width: frame.width,
            height: frame.height,
            histogram: frame.histogram,
        })
    }

    pub async fn set_lut(&mut self, lut: JsValue, id: Option<String>) -> Result<(), JsValue> {
        // lut is expected to be { data: Float32Array, size: number }
        // We can deserialize it into LutResult struct
        let lut: LutResult = serde_wasm_bindgen::from_value(lut)?;
        self.renderer
            .set_lut(id.as_deref(), &lut.data, lut.size)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;

        // Cache for CPU final export
        self.lut_cache = Some((lut.data, lut.size));
        Ok(())
    }

    #[wasm_bindgen(skip_typescript)]
    pub fn set_look_lut(&mut self, lut: JsValue, id: Option<String>) -> Result<(), JsValue> {
        let lut = if lut.is_null() || lut.is_undefined() {
            None
        } else {
            let lut: LutResult = serde_wasm_bindgen::from_value(lut)?;
            Some((lut.data, lut.size))
        };
        self.renderer
            .set_look_lut(id.as_deref(), lut)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(skip_typescript)]
    pub fn set_image(
        &mut self,
        name: &str,
        data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), JsValue> {
        let image = rgba_image(data, width, height)?;
        self.pipeline()?.set_image(name, image);
        Ok(())
    }

    #[wasm_bindgen(skip_typescript)]
    pub fn remove_image(&mut self, name: &str) -> Result<(), JsValue> {
        self.pipeline()?.remove_image(name);
        Ok(())
    }

    #[wasm_bindgen(skip_typescript)]
    pub fn layer_mask(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: JsValue,
        index: usize,
    ) -> Result<MaskResult, JsValue> {
        let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
        let (data, width, height) =
            self.pipeline()?
                .layer_mask(data, width, height, &adjustments, index)?;
        Ok(MaskResult {
            data,
            width,
            height,
        })
    }

    // Keep render_to_canvas for convenience if passing a canvas directly
    pub async fn render_to_canvas(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: JsValue,
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<(), JsValue> {
        let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;
        // source_id not supported in simple render_to_canvas yet or need options?
        // For now pass None.
        match self.crop_for_gpu(data, width, height, &adjustments).await? {
            Some((data, width, height, effects)) => {
                self.renderer
                    .render_to_canvas(&data, width, height, &effects, &canvas, None)
                    .await
            }
            None => {
                self.renderer
                    .render_to_canvas(data, width, height, &adjustments, &canvas, None)
                    .await
            }
        }
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn final_render(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: JsValue,
    ) -> Result<FrameResult, JsValue> {
        let adjustments: QuickFixAdjustments = serde_wasm_bindgen::from_value(adjustments)?;

        // Exports always run on the CPU: tiles avoid GPU texture limits.
        // Use cached LUT
        let luts = look::Luts {
            photo: self.lut_cache.as_ref().map(|(d, s)| (d.as_slice(), *s)),
            look: self.renderer.look_lut(&adjustments),
        };

        let (res, w, h) = operations::final_render_tiled(data, width, height, &adjustments, luts)
            .map_err(|e| JsValue::from_str(&e))?;

        let histogram = operations::compute_histogram(&res);

        Ok(FrameResult {
            data: res,
            width: w,
            height: h,
            histogram,
        })
    }
}

impl QuickFixRenderer {
    fn pipeline(&mut self) -> Result<&mut operations::PreviewPipeline, JsValue> {
        let missing = || JsValue::from_str("Only the CPU backend has layers and repairs");
        self.renderer.pipeline().ok_or_else(missing)
    }

    /// The GPU backends always draw at the size of their input, which would
    /// stretch a cropped photo. This applies geometry and crop first and returns
    /// the cropped pixels with the adjustments that are left to render.
    async fn crop_for_gpu(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: &QuickFixAdjustments,
    ) -> Result<Option<(Vec<u8>, u32, u32, QuickFixAdjustments)>, JsValue> {
        let Some(crop) = &adjustments.crop else {
            return Ok(None);
        };
        let region = operations::crop_region(width, height, crop);
        if self.backend_name == "cpu" || region == (0, 0, width, height) {
            return Ok(None);
        }

        let rotates = crop.rotation.is_some_and(|rotation| rotation.abs() > 1e-5);
        let cropped =
            if rotates || adjustments.geometry.is_some() || adjustments.distortion.is_some() {
                let geometry = QuickFixAdjustments {
                    crop: Some(CropSettings {
                        rotation: crop.rotation,
                        ..Default::default()
                    }),
                    geometry: adjustments.geometry.clone(),
                    distortion: adjustments.distortion.clone(),
                    ..Default::default()
                };
                let frame = self
                    .renderer
                    .render(data, width, height, &geometry, None)
                    .await
                    .map_err(|e| JsValue::from_str(&e.to_string()))?;
                operations::copy_region(&frame.data, width, region)
            } else {
                operations::copy_region(data, width, region)
            };
        let effects = QuickFixAdjustments {
            crop: None,
            geometry: None,
            distortion: None,
            ..adjustments.clone()
        };
        Ok(Some((cropped, region.2, region.3, effects)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_types::Lut3DSettings; // Import specific type
    use crate::operations::apply_lut_in_place; // Import helper
    use image::{Rgba, RgbaImage};

    fn create_test_image(width: u32, height: u32, color: [u8; 4]) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        for p in img.pixels_mut() {
            *p = Rgba(color);
        }
        img
    }

    #[test]
    fn test_serialization() {
        let json = r#"{
            "crop": {"rotation": 90.0},
            "exposure": {"exposure": 1.0},
            "grain": {"amount": 0.5, "size": "fine", "seed": 123}
        }"#;
        let adj: QuickFixAdjustments = serde_json::from_str(json).unwrap();
        assert_eq!(adj.crop.unwrap().rotation, Some(90.0));
        assert_eq!(adj.exposure.unwrap().exposure, Some(1.0));
        assert_eq!(adj.grain.as_ref().unwrap().amount, 0.5);
        assert_eq!(adj.grain.as_ref().unwrap().seed, Some(123));
    }

    #[test]
    fn test_denoise_deserialization() {
        let json = r#"{
            "denoise": {"luminance": 0.5, "color": 0.7}
        }"#;
        let adj: QuickFixAdjustments = serde_json::from_str(json).unwrap();
        assert_eq!(adj.denoise.as_ref().unwrap().luminance, 0.5);
        assert_eq!(adj.denoise.as_ref().unwrap().color, 0.7);
    }

    #[test]
    fn test_deterministic_grain() {
        let width = 100;
        let height = 100;
        let data1 = vec![128u8; (width * height * 4) as usize];
        let data2 = vec![128u8; (width * height * 4) as usize];

        let adj = QuickFixAdjustments {
            grain: Some(GrainSettings {
                amount: 0.5,
                size: "medium".to_string(),
                seed: Some(555),
                ..Default::default()
            }),
            ..Default::default()
        };

        let res1 = operations::process_frame_internal(&data1, width, height, &adj, None).unwrap();
        let res2 = operations::process_frame_internal(&data2, width, height, &adj, None).unwrap();

        assert_eq!(
            res1.0, res2.0,
            "Grain output should be identical for same seed"
        );
    }

    #[test]
    fn test_pipeline_no_panic() {
        let width = 10;
        let height = 10;
        let data = vec![0u8; (width * height * 4) as usize];
        let adj = QuickFixAdjustments::default();
        let res = operations::process_frame_internal(&data, width, height, &adj, None);
        assert!(res.is_ok());
    }

    #[test]
    fn test_apply_lut_identity() {
        let width = 2;
        let height = 2;
        let mut img = create_test_image(width, height, [100, 100, 100, 255]);

        // Identity LUT 2x2x2
        // Order: R(0.0), R(1.0). For each R, G(0), G(1). For each G, B(0), B(1).
        // size = 2.
        // B moves fastest? Code: idx = ((b * size + g) * size + r).
        // Wait, loop order in code:
        // for r.. for g.. for b.. -> sample(root..).
        // sample function: idx = ((b * size + g) * size + r)
        // This implies r is safest (inner-most)? No.
        // ((b * size + g) * size + r) implies:
        // r changes 0..size.
        // g changes 0..size.
        // b changes 0..size.
        // So memory layout: r changes fastest (contiguous).
        // 0,0,0 -> 1,0,0 -> 0,1,0 -> 1,1,0 ...

        // Identity LUT: value at (r,g,b) is (r,g,b).
        let mut lut_data = Vec::new();
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    lut_data.push(r as f32);
                    lut_data.push(g as f32);
                    lut_data.push(b as f32);
                }
            }
        }

        let settings = Lut3DSettings {
            intensity: 1.0,
            ..Default::default()
        };

        apply_lut_in_place(&mut img, &lut_data, 2, &settings);

        let px = img.get_pixel(0, 0);
        // Input 100/255 ~= 0.392.
        // LUT should map 0.392 -> 0.392.
        // Allow simplified rounding error
        assert!((px[0] as i32 - 100).abs() <= 1);
        assert!((px[1] as i32 - 100).abs() <= 1);
        assert!((px[2] as i32 - 100).abs() <= 1);
    }

    #[test]
    fn test_apply_lut_red() {
        let width = 2;
        let height = 2;
        // Input gray
        let mut img = create_test_image(width, height, [100, 100, 100, 255]);

        // Red LUT: Always returns (1.0, 0.0, 0.0)
        let mut lut_data = Vec::new(); // 2x2x2
        for _ in 0..8 {
            lut_data.push(1.0);
            lut_data.push(0.0);
            lut_data.push(0.0);
        }

        let settings = Lut3DSettings {
            intensity: 0.5, // 50% blend
            ..Default::default()
        };

        apply_lut_in_place(&mut img, &lut_data, 2, &settings);

        let px = img.get_pixel(0, 0);
        // Original: 100. Target: 255, 0, 0.
        // Result: 100 * 0.5 + 255 * 0.5 = 50 + 127.5 = 177.5
        // G/B: 100 * 0.5 + 0 = 50.

        assert!(px[0] >= 177 && px[0] <= 178);
        assert!(px[1] >= 49 && px[1] <= 51);
        assert!(px[2] >= 49 && px[2] <= 51);
    }

    #[test]
    fn test_get_opaque_crop_api() {
        let crop = calculate_opaque_crop_rect(90.0, 100.0, 50.0);

        // 90 deg rotation of 100x50 fits into 50x100.
        // Largest interior with ratio 2:1 inside 50x100.
        // w = 50. h = 25.
        // norm_w = 50/100 = 0.5.
        // norm_h = 25/50 = 0.5.
        // x = (1 - 0.5)/2 = 0.25.
        // y = (1 - 0.5)/2 = 0.25.

        assert!((crop.width - 0.5).abs() < 1e-4);
        assert!((crop.height - 0.5).abs() < 1e-4);
        assert!((crop.x - 0.25).abs() < 1e-4);
        assert!((crop.y - 0.25).abs() < 1e-4);
    }

    #[test]
    fn test_cpu_renderer_lut_caching() {
        // Instantiate CpuRenderer directly
        let mut renderer = CpuRenderer::default();

        // LUT A: Red tint (R=1.0, G=0.0, B=0.0)
        let mut lut_a = Vec::with_capacity(8 * 3);
        for _ in 0..8 {
            lut_a.extend_from_slice(&[1.0, 0.0, 0.0]);
        }

        // LUT B: Blue tint (R=0.0, G=0.0, B=1.0)
        let mut lut_b = Vec::with_capacity(8 * 3);
        for _ in 0..8 {
            lut_b.extend_from_slice(&[0.0, 0.0, 1.0]);
        }

        // 1. Upload LUTs using block_on since we don't have tokio runtime
        futures::executor::block_on(async {
            renderer.set_lut(Some("lut_a"), &lut_a, 2).await.unwrap();
            renderer.set_lut(Some("lut_b"), &lut_b, 2).await.unwrap();
        });

        assert_eq!(renderer.luts.len(), 2);
        assert_eq!(renderer.active_lut, Some("lut_b".to_string()));

        // 2. Prepare test image (Medium Gray)
        let input_data = vec![128, 128, 128, 255];
        let width = 1;

        // 3. Render with LUT A (Red) using id
        let settings_a = QuickFixAdjustments {
            lut: Some(Lut3DSettings {
                intensity: 1.0,
                tint: None,
                external_id: Some("lut_a".to_string()),
            }),
            ..Default::default()
        };

        let res_a =
            futures::executor::block_on(renderer.render(&input_data, width, 1, &settings_a, None))
                .unwrap()
                .data;

        assert!(res_a[0] > 200); // Red
        assert!(res_a[1] < 50); // Green
        assert!(res_a[2] < 50); // Blue

        // 4. Render with LUT B (Blue) using id
        let settings_b = QuickFixAdjustments {
            lut: Some(Lut3DSettings {
                intensity: 1.0,
                tint: None,
                external_id: Some("lut_b".to_string()),
            }),
            ..Default::default()
        };

        let res_b =
            futures::executor::block_on(renderer.render(&input_data, width, 1, &settings_b, None))
                .unwrap()
                .data;

        assert!(res_b[0] < 50); // Red
        assert!(res_b[2] > 200); // Blue

        // 5. Render with Missing ID
        let settings_c = QuickFixAdjustments {
            lut: Some(Lut3DSettings {
                intensity: 1.0,
                tint: None,
                external_id: Some("missing".to_string()),
            }),
            ..Default::default()
        };

        let res_c =
            futures::executor::block_on(renderer.render(&input_data, width, 1, &settings_c, None))
                .unwrap()
                .data;
        // Should be original gray
        assert!((res_c[0] as i32 - 128).abs() < 5);
        assert!((res_c[1] as i32 - 128).abs() < 5);
        assert!((res_c[2] as i32 - 128).abs() < 5);
    }

    #[test]
    fn tables_of_looks_are_kept_beside_those_of_photos() {
        let mut renderer = CpuRenderer::default();
        let table = |color: [f32; 3]| (color.repeat(8), 2);
        let (blue, size) = table([0.0, 0.0, 1.0]);
        futures::executor::block_on(renderer.set_lut(None, &blue, size)).unwrap();
        let red = Some(table([1.0, 0.0, 0.0]));
        renderer.set_look_lut(Some("red"), red).unwrap();
        let green = Some(table([0.0, 1.0, 0.0]));
        renderer.set_look_lut(Some("green"), green).unwrap();

        let render = |json: &str, renderer: &mut CpuRenderer| {
            let settings = serde_json::from_str(json).unwrap();
            let frame = renderer.render(&[9, 9, 9, 255], 1, 1, &settings, None);
            futures::executor::block_on(frame).unwrap().data
        };
        let red = r#"{"look":{"adjustments":{"lut":{"intensity":1,"externalId":"red"}}}}"#;
        let last = r#"{"look":{"adjustments":{"lut":{"intensity":1}}}}"#;
        assert_eq!(render(red, &mut renderer), [255, 0, 0, 255]);
        assert_eq!(render(last, &mut renderer), [0, 255, 0, 255]);
        let photo = r#"{"lut":{"intensity":1}}"#;
        assert_eq!(render(photo, &mut renderer), [0, 0, 255, 255]);

        renderer.set_look_lut(Some("red"), None).unwrap();
        assert_eq!(render(red, &mut renderer), [9, 9, 9, 255]);
        renderer.set_look_lut(None, None).unwrap();
        assert_eq!(render(last, &mut renderer), [9, 9, 9, 255]);
    }
}
