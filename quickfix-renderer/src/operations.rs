use crate::colors;
use crate::geometry::SourceMap;
use crate::grain::{Fields, FilmGrain};
use crate::look::{Lut, Luts};
use crate::masks::{Drawings, Images, Mask, MaskPart};
use crate::{
    ColorSettings, CropSettings, CurvesSettings, DehazeSettings, DenoiseSettings, ExposureSettings,
    GeometrySettings, GrainSettings, HslSettings, Layer, LensDistortionSettings, LevelRange,
    LevelsSettings, NegativeSettings, QuickFixAdjustments, SharpenSettings, SplitToningSettings,
    VignetteSettings,
};
use image::{ImageBuffer, Rgba, RgbaImage};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use std::sync::{Arc, Mutex};

// `f32::max` and `f32::min` are function calls in WASM. Comparisons are single instructions.
#[inline(always)]
pub(crate) fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(crate) fn fmin(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(crate) fn clamp(v: f32, min_val: f32, max_val: f32) -> f32 {
    fmin(fmax(v, min_val), max_val)
}

#[inline(always)]
pub(crate) fn clamp_u8(v: f32) -> u8 {
    if cfg!(target_arch = "wasm32") {
        // Same result as below, but the direct conversion has no SIMD form in WASM.
        clamp(v, 0.0, 255.0) as i32 as u8
    } else {
        // The conversion saturates at 0 and 255.
        v as u8
    }
}

use crate::api_types::Lut3DSettings;
// New imports for potential test module or general use
// use super::*;
// use crate::{ChannelCurve, CropRect, CurvePoint};

pub fn compute_histogram(data: &[u8]) -> Vec<u32> {
    let mut histogram = vec![0u32; 256 * 3]; // R, G, B concatenated

    // Each pixel is 4 bytes: R, G, B, A
    for chunk in data.as_chunks::<4>().0 {
        let r = chunk[0] as usize;
        let g = chunk[1] as usize;
        let b = chunk[2] as usize;
        // Alpha ignored

        histogram[r] += 1;
        histogram[256 + g] += 1;
        histogram[512 + b] += 1;
    }

    histogram
}

pub fn process_frame_internal<'a>(
    data: &[u8],
    width: u32,
    height: u32,
    adjustments: &QuickFixAdjustments,
    luts: impl Into<Luts<'a>>,
) -> Result<(Vec<u8>, u32, u32, Vec<u32>), String> {
    PreviewPipeline::default().process(data, width, height, adjustments, luts)
}

fn has_geometry(adjustments: &QuickFixAdjustments) -> bool {
    adjustments.distortion.is_some() || adjustments.geometry.is_some() || adjustments.crop.is_some()
}

/// Steps 0 to 2: lens distortion, perspective, rotation and crop.
fn apply_geometry_steps(source: &RgbaImage, adjustments: &QuickFixAdjustments) -> RgbaImage {
    let (width, height) = source.dimensions();
    let map = SourceMap::new(width, height, adjustments);
    if map.has_corners() {
        let crop = adjustments.crop.as_ref();
        let (_, _, w, h) = crop.map_or((0, 0, width, height), |c| crop_region(width, height, c));
        return RgbaImage::from_fn(w, h, |x, y| sample_photo(source, &map, x as i32, y as i32));
    }
    let mut img: Option<RgbaImage> = None;
    if let Some(distortion) = &adjustments.distortion {
        img = Some(apply_lens_distortion(source, distortion));
    }
    if let Some(geometry) = &adjustments.geometry {
        img = Some(apply_geometry(img.as_ref().unwrap_or(source), geometry));
    }
    if let Some(crop) = &adjustments.crop {
        img = Some(apply_crop_rotate(img.as_ref().unwrap_or(source), crop));
    }
    img.unwrap_or_else(|| source.clone())
}

/// Renders previews and keeps the slow first steps of the last ones.
///
/// Repairing, rotating and denoising a photo and calculating masks takes far longer than
/// most other steps, and their result stays the same while a user changes, for example,
/// the exposure.
#[derive(Default)]
pub struct PreviewPipeline {
    /// The most recently used image is the last one.
    kept: Vec<(StepKey, RgbaImage)>,
    masks: Vec<(StepKey, Vec<MaskPart>, Arc<Vec<u8>>)>,
    drawings: Drawings,
    images: Images,
    grain: Fields,
}

/// Identifies the photo and all settings that led to an image.
#[derive(Clone, PartialEq)]
struct StepKey {
    width: u32,
    height: u32,
    checksum: [u64; 2],
    settings: String,
}

impl PreviewPipeline {
    /// Three steps for each of two sizes of a photo.
    const KEPT_IMAGES: usize = 6;
    /// Those of all layers for each of two sizes.
    const KEPT_MASKS: usize = 2 * MAX_LAYERS;

    /// Keeps an image that adjustments can refer to by `name`.
    pub fn set_image(&mut self, name: &str, image: RgbaImage) {
        self.images.insert(name.to_string(), Arc::new(image));
        self.forget_results();
    }

    pub fn remove_image(&mut self, name: &str) {
        if self.images.remove(name).is_some() {
            self.forget_results();
        }
    }

    fn forget_results(&mut self) {
        self.kept.clear();
        self.masks.clear();
        self.drawings.forget_images();
    }

    /// `luts` is the table of the photo as an `Option`, or [`Luts`] with that of the look.
    pub fn process<'a>(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: &QuickFixAdjustments,
        luts: impl Into<Luts<'a>>,
    ) -> Result<(Vec<u8>, u32, u32, Vec<u32>), String> {
        let layers = active_layers(adjustments);
        let (img, key) = self.first_steps(data, width, height, adjustments, !layers.is_empty())?;
        let mut masks = Vec::with_capacity(layers.len());
        for layer in &layers {
            masks.push(self.mask(&img, &key, &layer.mask, (width, height), adjustments));
        }
        Ok(finish_frame(
            img,
            adjustments,
            luts.into(),
            &layers,
            &masks,
            (width, height),
            &mut self.grain,
        ))
    }

    /// How much layer `index` changes each pixel of the finished frame, from 0 to 255,
    /// with the size of the frame.
    pub fn layer_mask(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: &QuickFixAdjustments,
        index: usize,
    ) -> Result<(Vec<u8>, u32, u32), String> {
        let layers = adjustments.layers.as_deref().unwrap_or_default();
        let layer = layers.get(index).ok_or("There is no such layer")?;
        let (img, key) = self.first_steps(data, width, height, adjustments, true)?;
        let mask = self.mask(&img, &key, &layer.mask, (width, height), adjustments);
        Ok((mask.to_vec(), img.width(), img.height()))
    }

    fn mask(
        &mut self,
        img: &RgbaImage,
        key: &StepKey,
        parts: &[MaskPart],
        size: (u32, u32),
        adjustments: &QuickFixAdjustments,
    ) -> Arc<Vec<u8>> {
        let known = |(kept_key, kept_parts, _): &(StepKey, Vec<MaskPart>, Arc<Vec<u8>>)| {
            kept_key == key && kept_parts == parts
        };
        if let Some(index) = self.masks.iter().position(known) {
            let entry = self.masks.remove(index);
            let mask = entry.2.clone();
            self.masks.push(entry);
            return mask;
        }
        let map = SourceMap::new(size.0, size.1, adjustments);
        let mask = Mask::new(parts, size, &self.images, &mut self.drawings);
        let mask = Arc::new(mask.values(img, &map, 0, 0));
        if self.masks.len() == Self::KEPT_MASKS {
            self.masks.remove(0);
        }
        self.masks.push((key.clone(), parts.to_vec(), mask.clone()));
        mask
    }

    /// The photo after repairs, geometry, crop and denoising. The key is only complete if
    /// it is `needed` or one of these steps was.
    fn first_steps(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        adjustments: &QuickFixAdjustments,
        needed: bool,
    ) -> Result<(RgbaImage, StepKey), String> {
        if data.len() != width as usize * height as usize * 4 {
            return Err("Invalid buffer size".to_string());
        }
        let retouch = adjustments.retouch.as_deref().unwrap_or_default();
        let repairs = !retouch.is_empty();
        let turns = has_geometry(adjustments);
        let denoise = adjustments.denoise.as_ref();
        let mut key = StepKey {
            width,
            height,
            checksum: [0; 2],
            settings: String::new(),
        };
        let photo = || {
            ImageBuffer::from_raw(width, height, data.to_vec())
                .ok_or_else(|| "Invalid buffer size".to_string())
        };
        if !repairs && !turns && denoise.is_none() && !needed {
            return Ok((photo()?, key));
        }

        key.checksum = checksum(data);
        // One key for each step that is needed.
        let mut keys: [Option<StepKey>; 3] = [None, None, None];
        let steps = [
            repairs.then(|| format!("{retouch:?}")),
            turns.then(|| {
                format!(
                    "{:?}{:?}{:?}",
                    adjustments.distortion, adjustments.geometry, adjustments.crop
                )
            }),
            denoise.map(|denoise| format!("{denoise:?}")),
        ];
        for (index, settings) in steps.into_iter().enumerate() {
            if let Some(settings) = settings {
                key.settings += &format!("{index}{settings}");
                keys[index] = Some(key.clone());
            }
        }
        // The last step whose result is known.
        let mut img = None;
        let mut next = 0;
        for index in (0..keys.len()).rev() {
            if let Some(found) = keys[index].as_ref().and_then(|key| self.find(key)) {
                (img, next) = (Some(found), index + 1);
                break;
            }
        }
        let mut img = match img {
            Some(img) => img,
            None => photo()?,
        };
        for (index, step) in keys.into_iter().enumerate().skip(next) {
            let Some(step) = step else {
                continue;
            };
            match index {
                0 => crate::retouch::apply(&mut img, retouch, &self.images),
                1 => img = apply_geometry_steps(&img, adjustments),
                _ => {
                    if let Some(denoise) = denoise {
                        apply_denoise_in_place(&mut img, denoise);
                    }
                }
            }
            self.keep(step, &img);
        }
        Ok((img, key))
    }

    fn find(&mut self, key: &StepKey) -> Option<RgbaImage> {
        let index = self.kept.iter().position(|(kept, _)| kept == key)?;
        let entry = self.kept.remove(index);
        let img = entry.1.clone();
        self.kept.push(entry);
        Some(img)
    }

    fn keep(&mut self, key: StepKey, img: &RgbaImage) {
        if self.kept.len() == Self::KEPT_IMAGES {
            self.kept.remove(0);
        }
        self.kept.push((key, img.clone()));
    }
}

/// Tells photos of the same size apart. Two independent sums make a mix-up unlikely.
fn checksum(data: &[u8]) -> [u64; 2] {
    let mut sums = [0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15];
    for chunk in data.chunks(8) {
        let mut bytes = [0u8; 8];
        bytes[..chunk.len()].copy_from_slice(chunk);
        let value = u64::from_le_bytes(bytes);
        sums[0] = (sums[0] ^ value).wrapping_mul(0x0000_0100_0000_01b3);
        sums[1] = (sums[1].rotate_left(23) ^ value).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    sums
}

/// More layers than this are ignored.
pub const MAX_LAYERS: usize = 16;

/// Layers that change something, the lowest first.
fn active_layers(adjustments: &QuickFixAdjustments) -> Vec<&Layer> {
    let layers = adjustments.layers.as_deref().unwrap_or_default();
    layers
        .iter()
        .take(MAX_LAYERS)
        .filter(|layer| layer.enabled && layer.opacity > 0.0 && !layer.adjustments.is_empty())
        .collect()
}

/// Steps 4 to 7, which a layer can have as well.
fn apply_colors(
    img: &mut RgbaImage,
    adjustments: &QuickFixAdjustments,
    tone: Option<&ToneTables>,
    radii: Radii,
) {
    // 3.5 Fringes, as long as the colors are those of the lens
    if let Some(defringe) = &adjustments.defringe {
        colors::apply_defringe(img, defringe, radii.fringe);
    }
    // 4. - 6. Negative, exposure, color, levels and curves
    if let Some(tone) = tone {
        tone.apply(img);
    }
    // 6.2 Curve for the brightness alone
    if let Some((curves, curve)) = adjustments
        .curves
        .as_ref()
        .and_then(|curves| Some((curves, curves.luminance.as_ref()?)))
    {
        let curve = generate_curve_lut(&curve.points);
        colors::apply_luminance_curve(img, &curve, curves.intensity);
    }
    // 6.5 Saturation
    if let Some(color) = &adjustments.color {
        apply_saturation_in_place(img, color);
    }
    // 7. HSL
    if let Some(hsl) = &adjustments.hsl {
        apply_hsl_in_place(img, hsl);
    }
    // 7.2 Single colors
    if let Some(points) = &adjustments.point_colors {
        colors::apply_point_colors(img, points);
    }
    // 7.3 Black and white. The steps below can tint it.
    if let Some(black_white) = adjustments.black_white.as_ref().filter(|b| b.enabled) {
        colors::apply_black_white(img, black_white);
    }
    // 7.4 Color wheels
    if let Some(grading) = &adjustments.color_grading {
        colors::apply_color_grading(img, grading);
    }
    // 7.5 Split Toning
    if let Some(st) = &adjustments.split_toning {
        apply_split_toning_in_place(img, st);
    }
    // 7.6 Dehaze
    if let Some(dehaze) = &adjustments.dehaze {
        apply_dehaze_in_place(img, dehaze);
    }
    // 7.7 Clarity
    if let Some(clarity) = adjustments
        .clarity
        .as_ref()
        .filter(|c| c.amount.abs() >= 1e-4)
    {
        apply_local_contrast::<false>(img, clarity.amount, radii.clarity);
    }
    // 7.8 Texture, the same for finer structures
    if let Some(texture) = adjustments
        .texture
        .as_ref()
        .filter(|t| t.amount.abs() >= 1e-4)
    {
        let amount = clamp(texture.amount, -1.0, 1.0);
        apply_local_contrast::<true>(img, amount, radii.texture);
    }
}

fn apply_lut(img: &mut RgbaImage, adjustments: &QuickFixAdjustments, lut: Option<Lut>) {
    if let (Some(settings), Some((data, size))) = (&adjustments.lut, lut) {
        apply_lut_in_place(img, data, size, settings);
    }
}

/// Steps 4 to 8: the light and color of the photo, then its look, then its LUT.
fn apply_colors_and_look(
    img: &mut RgbaImage,
    adjustments: &QuickFixAdjustments,
    tone: Option<&ToneTables>,
    look: Option<&ReadyLayer>,
    luts: Luts,
    radii: Radii,
) {
    apply_colors(img, adjustments, tone, radii);
    // 7.9 Look
    if let Some(look) = look {
        look.apply_everywhere(img, luts.look, radii);
    }
    // 8. LUT
    apply_lut(img, adjustments, luts.photo);
}

/// A layer or a look with everything that is the same for the whole photo.
pub(crate) struct ReadyLayer {
    adjustments: QuickFixAdjustments,
    tone: Option<ToneTables>,
    opacity: f32,
}

impl ReadyLayer {
    pub(crate) fn new(adjustments: QuickFixAdjustments, opacity: f32) -> Self {
        Self {
            tone: ToneTables::new(&adjustments),
            adjustments,
            opacity: clamp(opacity, 0.0, 1.0),
        }
    }

    fn change(&self, img: &mut RgbaImage, lut: Option<Lut>, radii: Radii) {
        apply_colors(img, &self.adjustments, self.tone.as_ref(), radii);
        apply_lut(img, &self.adjustments, lut);
        if let Some(sharpen) = &self.adjustments.sharpen {
            apply_sharpen_in_place(img, sharpen);
        }
    }

    /// Like [`ReadyLayer::apply`] with a full mask.
    fn apply_everywhere(&self, img: &mut RgbaImage, lut: Option<Lut>, radii: Radii) {
        let share = (self.opacity * 256.0 + 0.5) as i32;
        if share == 256 {
            return self.change(img, lut, radii);
        }
        let mut changed = img.clone();
        self.change(&mut changed, lut, radii);
        let pixels = img.as_chunks_mut::<4>().0.iter_mut();
        for (old, new) in pixels.zip(changed.as_chunks::<4>().0) {
            for c in 0..3 {
                old[c] = mix(old[c], new[c], share);
            }
        }
    }

    /// Changes `img` where `mask` is not 0.
    fn apply(&self, img: &mut RgbaImage, mask: &[u8], radii: Radii) {
        if mask.iter().all(|value| *value == 0) {
            return;
        }
        let mut changed = img.clone();
        self.change(&mut changed, None, radii);
        // Shares of 256, so that a full mask takes over the new value exactly.
        let shares: [i32; 256] =
            std::array::from_fn(|value| (value as f32 / 255.0 * self.opacity * 256.0 + 0.5) as i32);
        let pixels = img.as_chunks_mut::<4>().0.iter_mut();
        for ((old, new), mask) in pixels.zip(changed.as_chunks::<4>().0).zip(mask) {
            let share = shares[*mask as usize];
            for c in 0..3 {
                old[c] = mix(old[c], new[c], share);
            }
        }
    }
}

/// `share` is out of 256.
#[inline(always)]
fn mix(old: u8, new: u8, share: i32) -> u8 {
    let difference = new as i32 - old as i32;
    (old as i32 + ((difference * share + 128) >> 8)) as u8
}

/// Steps 4 to 9, which run for every change.
fn finish_frame(
    mut img: RgbaImage,
    adjustments: &QuickFixAdjustments,
    luts: Luts,
    layers: &[&Layer],
    masks: &[Arc<Vec<u8>>],
    size: (u32, u32),
    fields: &mut Fields,
) -> (Vec<u8>, u32, u32, Vec<u32>) {
    let (w, h) = img.dimensions();
    let radii = Radii::new(w, h);
    let tone = ToneTables::new(adjustments);
    let look = adjustments.look_step(luts);
    let (tone, look) = (tone.as_ref(), look.as_ref());
    apply_colors_and_look(&mut img, adjustments, tone, look, luts, radii);

    // 8.2 Layers
    for (layer, mask) in layers.iter().zip(masks) {
        ReadyLayer::new(layer.adjustments.to_adjustments(), layer.opacity)
            .apply(&mut img, mask, radii);
    }

    // 8.5 Vignette
    if let Some(vignette) = &adjustments.final_vignette() {
        apply_vignette_in_place(&mut img, vignette, 0, 0, w, h);
    }

    // 8.6 Sharpen
    if let Some(sharpen) = &adjustments.sharpen {
        apply_sharpen_in_place(&mut img, sharpen);
    }

    // 9. Grain
    if let Some(grain) = &adjustments.final_grain() {
        let crop = adjustments.crop.as_ref();
        let (x, y, ..) = crop.map_or((0, 0, w, h), |crop| crop_region(size.0, size.1, crop));
        if let Some(film) = FilmGrain::new(grain, size, (x, y)) {
            let field = film.kept_field([0, 0, w, h], fields);
            film.apply(&mut img, &field, 0, 0, w);
        } else {
            apply_grain_in_place(&mut img, grain, 0, 0);
        }
    }

    let raw = img.into_raw();
    let histogram = compute_histogram(&raw);
    (raw, w, h, histogram)
}

/// Reach of the Gaussian kernel used by `image::imageops::blur`.
fn sharpen_reach(sharpen: &SharpenSettings) -> i32 {
    let edges = if sharpen.masking > 0.0 {
        colors::EDGE_REACH
    } else {
        0
    };
    ((sharpen.radius.max(0.1) * 2.0).ceil() as i32 + 1).max(edges)
}

/// Pixels around a tile that the steps of [`apply_colors`] and the sharpening look at.
fn reach(adjustments: &QuickFixAdjustments, radii: Radii) -> i32 {
    let mut reach = 0;
    if adjustments.defringe.is_some() {
        reach += radii.fringe as i32;
    }
    if adjustments.clarity.is_some() {
        reach += radii.clarity as i32;
    }
    if adjustments.texture.is_some() {
        reach += radii.texture as i32;
    }
    if let Some(sharpen) = &adjustments.sharpen {
        reach += sharpen_reach(sharpen);
    }
    reach
}

pub fn final_render_tiled<'a>(
    data: &[u8],
    source_width: u32,
    source_height: u32,
    adjustments: &QuickFixAdjustments,
    luts: impl Into<Luts<'a>>,
) -> Result<(Vec<u8>, u32, u32), String> {
    let images = Images::new();
    final_render_with_images(
        data,
        source_width,
        source_height,
        adjustments,
        luts,
        &images,
    )
}

/// Renders a photo in full size. `images` are those that adjustments refer to, see
/// [`QuickFixAdjustments::image_names`]. `luts` is the table of the photo as an `Option`,
/// or [`Luts`] with that of the look.
pub fn final_render_with_images<'a>(
    data: &[u8],
    source_width: u32,
    source_height: u32,
    adjustments: &QuickFixAdjustments,
    luts: impl Into<Luts<'a>>,
    images: &Images,
) -> Result<(Vec<u8>, u32, u32), String> {
    let luts = luts.into();
    // Only cropping changes the size; rotation, geometry and distortion keep it.
    let (crop_x, crop_y, final_w, final_h) = match &adjustments.crop {
        Some(crop) => crop_region(source_width, source_height, crop),
        None => (0, 0, source_width, source_height),
    };
    let (crop_off_x, crop_off_y) = (crop_x as i32, crop_y as i32);
    let map = SourceMap::new(source_width, source_height, adjustments);

    // Convert source to image for random access
    // Note: This allocation is unavoidable unless we use raw pointers/unsafe heavily for the source.
    let mut source_img =
        ImageBuffer::<Rgba<u8>, Vec<u8>>::from_vec(source_width, source_height, data.to_vec())
            .ok_or("Invalid source buffer")?;
    if let Some(retouch) = &adjustments.retouch {
        crate::retouch::apply(&mut source_img, retouch, images);
    }

    let mut drawings = Drawings::default();
    let size = (source_width, source_height);
    let layers: Vec<(ReadyLayer, Mask)> = active_layers(adjustments)
        .into_iter()
        .map(|layer| {
            let mask = Mask::new(&layer.mask, size, images, &mut drawings);
            let layer = ReadyLayer::new(layer.adjustments.to_adjustments(), layer.opacity);
            (layer, mask)
        })
        .collect();

    // Only effects that look at neighbouring pixels need a border around each tile.
    let radii = Radii::new(final_w, final_h);
    let look = adjustments.look_step(luts);
    let mut padding: i32 = 0;
    if adjustments.denoise.is_some() {
        padding += 2;
    }
    padding += reach(adjustments, radii);
    if let Some(look) = &look {
        padding += reach(&look.adjustments, radii);
    }
    for (layer, _) in &layers {
        padding += reach(&layer.adjustments, radii);
    }
    // Larger tiles if the borders would be most of the work.
    let tile_size = (padding as u32 * 2).clamp(512, 2048);
    let vignette = adjustments.final_vignette();
    let grain = adjustments.final_grain();
    let film = grain
        .as_ref()
        .and_then(|grain| FilmGrain::new(grain, size, (crop_x, crop_y)));
    let noise = grain
        .as_ref()
        .filter(|_| film.is_none())
        .and_then(grain_noise);
    let tone = ToneTables::new(adjustments);
    // Without a geometric change pixels are copied instead of resampled.
    let resamples = map.resamples();

    let render_tile = |x: u32, y: u32| -> RgbaImage {
        let limit_w = std::cmp::min(tile_size, final_w - x);
        let limit_h = std::cmp::min(tile_size, final_h - y);

        // Define padded region in Final Image Frame
        let pad_x = x as i32 - padding;
        let pad_y = y as i32 - padding;
        let pad_w = limit_w as i32 + padding * 2;
        let pad_h = limit_h as i32 + padding * 2;

        // We need to iterate this padded region, mapping each pixel back to source
        // The mapping pipeline:
        // Final(px, py) -> Rotated(rx, ry) -> Geometry(gx, gy) -> Distorted(dx, dy) -> Source(sx, sy)

        let mut tile_buffer = RgbaImage::new(pad_w as u32, pad_h as u32);

        for ty in 0..pad_h {
            for tx in 0..pad_w {
                // The border repeats the edge pixels of the frame.
                let global_out_x = (pad_x + tx).clamp(0, final_w as i32 - 1);
                let global_out_y = (pad_y + ty).clamp(0, final_h as i32 - 1);

                if !resamples {
                    let (x, y) = (global_out_x + crop_off_x, global_out_y + crop_off_y);
                    let pixel = get_pixel_clamped(&source_img, x, y);
                    tile_buffer.put_pixel(tx as u32, ty as u32, pixel);
                    continue;
                }

                let pixel = sample_photo(&source_img, &map, global_out_x, global_out_y);
                tile_buffer.put_pixel(tx as u32, ty as u32, pixel);
            }
        }

        // Now we have the Geometrically correct padded tile.
        // Apply effects

        if let Some(denoise) = &adjustments.denoise {
            apply_denoise_in_place(&mut tile_buffer, denoise);
        }
        // Masks look at the photo without color adjustments.
        let masks: Vec<Vec<u8>> = layers
            .iter()
            .map(|(_, mask)| mask.values(&tile_buffer, &map, pad_x, pad_y))
            .collect();
        apply_colors_and_look(
            &mut tile_buffer,
            adjustments,
            tone.as_ref(),
            look.as_ref(),
            luts,
            radii,
        );
        for ((layer, _), mask) in layers.iter().zip(&masks) {
            layer.apply(&mut tile_buffer, mask, radii);
        }

        // Vignette needs Global coords: (pad_x, pad_y) are the global coords of the top-left of this tile.
        if let Some(vignette) = &vignette {
            // Ensure we handle negative pad_x correctly?
            // apply_vignette expects u32.
            // We shouldn't actually start with negative pad_x in the buffer if we clamped?
            // No, we loop tx 0..pad_w.
            // pad_x can be negative (e.g. -128).
            // So global_x = -128 + tx.
            // apply_vignette_in_place takes (u32, u32).
            // We should probably modify apply_vignette to take i32 offsets?
            // Or just clamp inside?
            // Actually, if we pass pad_x as i32, we can do the math inside.
            apply_vignette_in_place(&mut tile_buffer, vignette, pad_x, pad_y, final_w, final_h);
        }

        if let Some(sharpen) = &adjustments.sharpen {
            apply_sharpen_in_place(&mut tile_buffer, sharpen);
        }

        if let Some(film) = &film {
            // Not for the border, which is cut off. In bands that fit into the cache.
            const BAND: u32 = 64;
            for from in (0..limit_h).step_by(BAND as usize) {
                let field = film.field([x, y + from, limit_w, BAND.min(limit_h - from)]);
                let top = padding as u32 + from;
                film.apply(&mut tile_buffer, &field, padding as u32, top, limit_w);
            }
        }
        if let (Some(grain), Some(noise)) = (&grain, &noise) {
            apply_grain_noise(&mut tile_buffer, grain, noise, pad_x as u32, pad_y as u32);
        }

        tile_buffer
    };

    let origins: Vec<(u32, u32)> = (0..final_h)
        .step_by(tile_size as usize)
        .flat_map(|y| {
            (0..final_w)
                .step_by(tile_size as usize)
                .map(move |x| (x, y))
        })
        .collect();

    let mut result = vec![0u8; final_w as usize * final_h as usize * 4];
    let mut copy_tile = |(x, y): (u32, u32), tile: &RgbaImage| {
        let columns = std::cmp::min(tile_size, final_w - x) as usize * 4;
        let rows = std::cmp::min(tile_size, final_h - y) as usize;
        let tile_stride = tile.width() as usize * 4;
        for row in 0..rows {
            let from = (row + padding as usize) * tile_stride + padding as usize * 4;
            let to = ((y as usize + row) * final_w as usize + x as usize) * 4;
            result[to..to + columns].copy_from_slice(&tile.as_raw()[from..from + columns]);
        }
    };

    #[cfg(target_arch = "wasm32")]
    for origin in origins {
        copy_tile(origin, &render_tile(origin.0, origin.1));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        // Batches bound the memory held by finished tiles.
        for batch in origins.chunks(rayon::current_num_threads() * 4) {
            let tiles: Vec<RgbaImage> = batch.par_iter().map(|&(x, y)| render_tile(x, y)).collect();
            for (&origin, tile) in batch.iter().zip(&tiles) {
                copy_tile(origin, tile);
            }
        }
    }

    Ok((result, final_w, final_h))
}

fn get_pixel_clamped(img: &RgbaImage, x: i32, y: i32) -> Rgba<u8> {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let x = x.max(0).min(w - 1);
    let y = y.max(0).min(h - 1);
    *img.get_pixel(x as u32, y as u32)
}

/// The pixel of the finished frame at `x`, `y`, which is transparent outside of the photo.
#[inline]
fn sample_photo(photo: &RgbaImage, map: &SourceMap, x: i32, y: i32) -> Rgba<u8> {
    let [u, v] = map.position(x, y);
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return Rgba([0, 0, 0, 0]);
    }
    sample_bicubic(photo, u * photo.width() as f32, v * photo.height() as f32)
}

/// Catmull-Rom weights of the four samples around fraction `t`.
fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

#[inline]
fn sample_bicubic(img: &RgbaImage, u: f32, v: f32) -> Rgba<u8> {
    let (x, y) = (u - 0.5, v - 0.5);
    let (x_floor, y_floor) = (x.floor(), y.floor());
    let weights_x = cubic_weights(x - x_floor);
    let weights_y = cubic_weights(y - y_floor);

    let (width, height) = (img.width() as i32, img.height() as i32);
    let (left, top) = (x_floor as i32 - 1, y_floor as i32 - 1);
    let stride = width as usize * 4;
    let data = img.as_raw();

    let mut block = [[0u8; 16]; 4];
    if left >= 0 && top >= 0 && left + 4 <= width && top + 4 <= height {
        let start = top as usize * stride + left as usize * 4;
        for (i, line) in block.iter_mut().enumerate() {
            line.copy_from_slice(&data[start + i * stride..][..16]);
        }
    } else {
        // The edge pixels repeat outside the image.
        for (i, line) in block.iter_mut().enumerate() {
            let row = (top + i as i32).clamp(0, height - 1) as usize * stride;
            for (j, pixel) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let column = (left + j as i32).clamp(0, width - 1) as usize * 4;
                pixel.copy_from_slice(&data[row + column..][..4]);
            }
        }
    }

    // Four rows into one, then four pixels into one. Whole rows suit SIMD.
    let mut row = [0.0f32; 16];
    for (line, weight) in block.iter().zip(&weights_y) {
        for (sum, value) in row.iter_mut().zip(line) {
            *sum += *value as f32 * weight;
        }
    }
    let mut result = [0.0f32; 4];
    for (pixel, weight) in row.as_chunks::<4>().0.iter().zip(&weights_x) {
        for (sum, value) in result.iter_mut().zip(pixel) {
            *sum += value * weight;
        }
    }
    Rgba(result.map(|value| clamp_u8(value + 0.5)))
}

fn apply_geometry(img: &RgbaImage, settings: &GeometrySettings) -> RgbaImage {
    let v = clamp(settings.vertical.unwrap_or(0.0), -1.0, 1.0);
    let h = clamp(settings.horizontal.unwrap_or(0.0), -1.0, 1.0);
    let flip_v = settings.flip_vertical.unwrap_or(false);
    let flip_h = settings.flip_horizontal.unwrap_or(false);

    // Fast path: No perspective distortion
    if v.abs() < 1e-5 && h.abs() < 1e-5 {
        if !flip_h && !flip_v {
            return img.clone();
        }
        let mut res = img.clone();
        if flip_h {
            res = image::imageops::flip_horizontal(&res);
        }
        if flip_v {
            res = image::imageops::flip_vertical(&res);
        }
        return res;
    }

    let width = img.width();
    let height = img.height();

    // Homography Calculation
    let corners = crate::geometry::calculate_distortion_state(v, h);
    let matrix = crate::geometry::calculate_homography_from_unit_square(&corners);

    // Apply flip logic separately if needed or integrate.
    // The shader applies flip AFTER warp (closer to texture sample).
    // Let's match shader logic: Output UV -> (Warp) -> Source UV -> (Flip) -> Sample.

    let mut new_img = RgbaImage::new(width, height);

    let w_f32 = width as f32;
    let h_f32 = height as f32;

    for y in 0..height {
        let v_coord = (y as f32 + 0.5) / h_f32; // Normalised Output V
        for x in 0..width {
            let u_coord = (x as f32 + 0.5) / w_f32; // Normalised Output U

            // 1. Homography Transform
            // src_h = H * (u, v, 1)
            let src_x_h = matrix[0] * u_coord + matrix[1] * v_coord + matrix[2];
            let src_y_h = matrix[3] * u_coord + matrix[4] * v_coord + matrix[5];
            let src_z_h = matrix[6] * u_coord + matrix[7] * v_coord + matrix[8];

            // Perspective Divide
            let mut sx_norm = if src_z_h.abs() > 1e-6 {
                src_x_h / src_z_h
            } else {
                src_x_h
            };

            let mut sy_norm = if src_z_h.abs() > 1e-6 {
                src_y_h / src_z_h
            } else {
                src_y_h
            };

            // 2. Apply Flips
            if flip_h {
                sx_norm = 1.0 - sx_norm;
            }
            if flip_v {
                sy_norm = 1.0 - sy_norm;
            }

            // Check bounds (0..1)
            if !(0.0..=1.0).contains(&sx_norm) || !(0.0..=1.0).contains(&sy_norm) {
                // Out of bounds - transparent
                new_img.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                continue;
            }

            // Map back to pixel coordinates
            let sx = sx_norm * w_f32;
            let sy = sy_norm * h_f32;

            // Sample
            let px = sample_bicubic(img, sx, sy);
            new_img.put_pixel(x, y, px);
        }
    }

    new_img
}

/// The part of a `width` x `height` frame that a crop keeps, as (x, y, width, height).
pub fn crop_region(width: u32, height: u32, crop: &CropSettings) -> (u32, u32, u32, u32) {
    let (w, h) = (width as f32, height as f32);
    if let Some(rect) = &crop.rect {
        let x = clamp(rect.x, 0.0, 1.0);
        let y = clamp(rect.y, 0.0, 1.0);
        let crop_w = clamp(rect.width, 0.0, 1.0 - x);
        let crop_h = clamp(rect.height, 0.0, 1.0 - y);
        if crop_w > 0.0 && crop_h > 0.0 {
            let x = ((w * x).round() as u32).min(width - 1);
            let y = ((h * y).round() as u32).min(height - 1);
            return (
                x,
                y,
                ((w * crop_w).round() as u32).clamp(1, width - x),
                ((h * crop_h).round() as u32).clamp(1, height - y),
            );
        }
    } else if let Some(ratio) = crop.aspect_ratio.filter(|ratio| *ratio > 0.0) {
        let current = w / h;
        if (current - ratio).abs() > 1e-3 {
            let (crop_w, crop_h) = if current > ratio {
                (((h * ratio).round() as u32).max(1), height)
            } else {
                (width, ((w / ratio).round() as u32).max(1))
            };
            return ((width - crop_w) / 2, (height - crop_h) / 2, crop_w, crop_h);
        }
    }
    (0, 0, width, height)
}

/// Copies one region out of tightly packed RGBA data.
pub(crate) fn copy_region(data: &[u8], stride: u32, region: (u32, u32, u32, u32)) -> Vec<u8> {
    let (x, y, width, height) = region;
    let mut out = Vec::with_capacity(width as usize * height as usize * 4);
    for row in y..y + height {
        let start = (row as usize * stride as usize + x as usize) * 4;
        out.extend_from_slice(&data[start..start + width as usize * 4]);
    }
    out
}

fn apply_crop_rotate(img: &RgbaImage, settings: &CropSettings) -> RgbaImage {
    let (left, top, width, height) = crop_region(img.width(), img.height(), settings);
    let rotation = settings.rotation.unwrap_or(0.0);
    if rotation.abs() <= 1e-5 {
        return image::imageops::crop_imm(img, left, top, width, height).to_image();
    }

    // The photo turns around its centre and keeps its size.
    let (sin, cos) = (-rotation.to_radians()).sin_cos();
    let (cx, cy) = (img.width() as f32 / 2.0, img.height() as f32 / 2.0);

    // Only the visible part is sampled.
    RgbaImage::from_fn(width, height, |x, y| {
        let dx = (left + x) as f32 + 0.5 - cx;
        let dy = (top + y) as f32 + 0.5 - cy;
        let (u, v) = (dx * cos + dy * sin + cx, -dx * sin + dy * cos + cy);
        // Without a frame, the corners are empty, as in the export. The edge of the photo
        // would be smeared over them otherwise.
        let (width, height) = (img.width() as f32, img.height() as f32);
        if !(0.0..=width).contains(&u) || !(0.0..=height).contains(&v) {
            return Rgba([0, 0, 0, 0]);
        }
        sample_bicubic(img, u, v)
    })
}

fn apply_lens_distortion(img: &RgbaImage, settings: &LensDistortionSettings) -> RgbaImage {
    if settings.k1.abs() < 1e-5 && settings.k2.abs() < 1e-5 {
        return img.clone();
    }

    let width = img.width();
    let height = img.height();
    let mut new_img = RgbaImage::new(width, height);

    let w_f32 = width as f32;
    let h_f32 = height as f32;
    let center_x = 0.5;
    let center_y = 0.5;

    // We iterate over OUTPUT pixels (straight image) and map to INPUT pixels (distorted source)
    for y in 0..height {
        let v = (y as f32 + 0.5) / h_f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / w_f32;

            // Distort UV
            // r^2 = x^2 + y^2 (relative to center)
            let rel_x = u - center_x;
            let rel_y = v - center_y;
            let r2 = rel_x * rel_x + rel_y * rel_y;
            let scaling = 1.0 + settings.k1 * r2 + settings.k2 * r2 * r2;

            let src_u = center_x + rel_x * scaling;
            let src_v = center_y + rel_y * scaling;

            // Check bounds
            if !(0.0..=1.0).contains(&src_u) || !(0.0..=1.0).contains(&src_v) {
                // Black
                new_img.put_pixel(x, y, Rgba([0, 0, 0, 255])); // Alpha 255 for opaque black? Or 0? Let's use 0 for transparent border.
                continue;
            }

            let src_x = src_u * w_f32;
            let src_y = src_v * h_f32;

            new_img.put_pixel(x, y, sample_bicubic(img, src_x, src_y));
        }
    }

    new_img
}

/// Exposure, color balance and curves change every channel on its own, so their
/// combined effect fits into one table per channel.
struct ToneTables([[u8; 256]; 3]);

impl ToneTables {
    fn new(adjustments: &QuickFixAdjustments) -> Option<Self> {
        let steps = [
            adjustments.negative.as_ref().map(negative_tables),
            adjustments.exposure.as_ref().map(exposure_tables),
            adjustments.color.as_ref().map(color_balance_tables),
            adjustments.levels.as_ref().map(level_tables),
            adjustments.curves.as_ref().map(curve_tables),
        ];
        steps.into_iter().flatten().reduce(|first, second| {
            Self(std::array::from_fn(|c| {
                first.0[c].map(|value| second.0[c][value as usize])
            }))
        })
    }

    fn apply(&self, img: &mut RgbaImage) {
        let [red, green, blue] = &self.0;
        for pixel in img.as_chunks_mut::<4>().0 {
            pixel[0] = red[pixel[0] as usize];
            pixel[1] = green[pixel[1] as usize];
            pixel[2] = blue[pixel[2] as usize];
        }
    }
}

fn exposure_tables(settings: &ExposureSettings) -> ToneTables {
    let contrast = settings.contrast.unwrap_or(1.0);
    let highlights = settings.highlights.unwrap_or(0.0);
    let shadows = settings.shadows.unwrap_or(0.0);
    let whites = clamp(settings.whites.unwrap_or(0.0), -1.0, 1.0);
    let blacks = clamp(settings.blacks.unwrap_or(0.0), -1.0, 1.0);
    let brightness = clamp(settings.brightness.unwrap_or(0.0), -1.0, 1.0);
    let exposure_factor = 2.0_f32.powf(settings.exposure.unwrap_or(0.0));

    let table = std::array::from_fn(|i| {
        let mut v = i as f32 / 255.0 * exposure_factor;
        if (contrast - 1.0).abs() > 1e-3 {
            v = (v - 0.5) * contrast + 0.5;
        }
        if highlights != 0.0 {
            v += clamp((v - 0.5) * 2.0, 0.0, 1.0) * highlights * 0.5;
        }
        if shadows != 0.0 {
            v += clamp((0.5 - v) * 2.0, 0.0, 1.0) * shadows * 0.5;
        }
        // Both reach only little beyond the middle, and never turn tones around.
        if whites != 0.0 || blacks != 0.0 {
            let bright = clamp(v, 0.0, 1.0);
            let dark = 1.0 - bright;
            v += 0.25 * (whites * bright.powi(3) + blacks * dark.powi(3));
        }
        if brightness != 0.0 {
            v = clamp(v, 0.0, 1.0).powf(2.0_f32.powf(-brightness));
        }
        clamp_u8(v * 255.0)
    });
    ToneTables([table; 3])
}

fn color_balance_tables(settings: &ColorSettings) -> ToneTables {
    let mut temp = clamp(settings.temperature.unwrap_or(0.0), -1.0, 1.0);
    let mut tint = clamp(settings.tint.unwrap_or(0.0), -1.0, 1.0);
    if temp.abs() < 1e-5 && tint.abs() < 1e-5 {
        (temp, tint) = (0.0, 0.0);
    }

    let tint_rb = 1.0 + tint * 0.1;
    let factors = [
        (1.0 + temp * 0.25) * tint_rb,
        1.0 - tint * 0.2,
        (1.0 - temp * 0.25) * tint_rb,
    ];
    ToneTables(factors.map(|factor| std::array::from_fn(|i| clamp_u8(i as f32 * factor))))
}

fn level_tables(settings: &LevelsSettings) -> ToneTables {
    let level = |range: &Option<LevelRange>, v: f32| {
        let Some(range) = range else {
            return v;
        };
        let black = clamp(range.black, 0.0, 0.99);
        let white = clamp(range.white, black + 0.01, 1.0);
        let gamma = clamp(range.gamma, 0.1, 10.0);
        let v = clamp((v - black) / (white - black), 0.0, 1.0).powf(1.0 / gamma);
        range.out_black + v * (range.out_white - range.out_black)
    };
    let channels = [&settings.red, &settings.green, &settings.blue];
    ToneTables(channels.map(|channel| {
        std::array::from_fn(|i| {
            let v = level(channel, level(&settings.master, i as f32 / 255.0));
            clamp_u8(v * 255.0 + 0.5)
        })
    }))
}

/// The density of film grows evenly with each stop of light. So its share of the
/// whole range is the tone, whatever the encoding of the scan is.
fn negative_tables(settings: &NegativeSettings) -> ToneTables {
    // Zero has no logarithm.
    const DARKEST: f32 = 0.5 / 255.0;
    let ranges = [&settings.red, &settings.green, &settings.blue];
    ToneTables(ranges.map(|range| {
        let base = clamp(range.base, 2.0 / 255.0, 1.0);
        let dense = clamp(range.dense, DARKEST, base - 1.0 / 255.0);
        let gamma = clamp(range.gamma, 0.1, 10.0);
        std::array::from_fn(|i| {
            let v = clamp(i as f32 / 255.0, dense, base);
            let tone = (base / v).ln() / (base / dense).ln();
            clamp_u8(tone.powf(1.0 / gamma) * 255.0 + 0.5)
        })
    }))
}

const NOISE_TILE_SIZE: usize = 1024;

/// Deterministic noise that repeats every `NOISE_TILE_SIZE` pixels, so it can be
/// generated once and shared by all tiles of an export.
struct GrainNoise {
    unit: Arc<Vec<f32>>,
    sigma: f32,
}

fn grain_noise(settings: &GrainSettings) -> Option<GrainNoise> {
    if settings.amount <= 0.0 {
        return None;
    }
    Some(GrainNoise {
        unit: unit_noise(settings.seed.unwrap_or(42)),
        sigma: clamp(settings.amount, 0.0, 1.0) * 25.0,
    })
}

/// Normally distributed noise. The last one is kept, because generating it takes
/// longer than applying it and the seed rarely changes.
fn unit_noise(seed: u64) -> Arc<Vec<f32>> {
    static LAST: Mutex<Option<(u64, Arc<Vec<f32>>)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|error| error.into_inner());
    if let Some((_, noise)) = last.as_ref().filter(|(known, _)| *known == seed) {
        return noise.clone();
    }
    let rng = ChaCha8Rng::seed_from_u64(seed);
    let noise: Arc<Vec<f32>> = Arc::new(
        StandardNormal
            .sample_iter(rng)
            .take(NOISE_TILE_SIZE * NOISE_TILE_SIZE)
            .collect(),
    );
    *last = Some((seed, noise.clone()));
    noise
}

pub(crate) fn apply_grain_in_place(
    img: &mut RgbaImage,
    settings: &GrainSettings,
    offset_x: u32,
    offset_y: u32,
) {
    if let Some(noise) = grain_noise(settings) {
        apply_grain_noise(img, settings, &noise, offset_x, offset_y);
    }
}

fn apply_grain_noise(
    img: &mut RgbaImage,
    settings: &GrainSettings,
    noise: &GrainNoise,
    offset_x: u32,
    offset_y: u32,
) {
    let scale = match settings.size.as_str() {
        "medium" => 2,
        "coarse" => 4,
        _ => 1,
    };
    let width = img.width();
    if width == 0 {
        return;
    }
    for (y, row) in img.chunks_exact_mut(width as usize * 4).enumerate() {
        let ny = (offset_y.wrapping_add(y as u32) / scale) as usize % NOISE_TILE_SIZE;
        let noise_row = &noise.unit[ny * NOISE_TILE_SIZE..][..NOISE_TILE_SIZE];
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let nx = (offset_x.wrapping_add(x as u32) / scale) as usize % NOISE_TILE_SIZE;
            let value = noise_row[nx] * noise.sigma;
            for channel in &mut pixel[..3] {
                *channel = clamp_u8(*channel as f32 + value);
            }
        }
    }
}

/// Edge-preserving luminance smoothing and Gaussian chroma smoothing over a 5x5 window.
///
/// The colour conversion runs once per pixel instead of once per neighbour, the range weight
/// is an approximation without a call to `exp` and is used for both pixels of a pair, and the
/// chroma Gaussian is split into a horizontal and a vertical pass.
pub(crate) fn apply_denoise_in_place(img: &mut RgbaImage, settings: &DenoiseSettings) {
    const RADIUS: usize = 2;
    const SIZE: usize = 2 * RADIUS + 1;
    const SIGMA_S: f32 = 2.0;

    let smooth_luminance = settings.luminance > 0.0;
    let smooth_color = settings.color > 0.0;
    let (width, height) = (img.width() as usize, img.height() as usize);
    if (!smooth_luminance && !smooth_color) || width == 0 || height == 0 {
        return;
    }

    let mut spatial = [0.0f32; SIZE];
    for (i, weight) in spatial.iter_mut().enumerate() {
        let d = i as f32 - RADIUS as f32;
        *weight = (-(d * d) / (2.0 * SIGMA_S * SIGMA_S)).exp();
    }

    // Planes with a border that repeats the edge pixels, so the filters need no bounds logic.
    let stride = width + 2 * RADIUS;
    let rows = height + 2 * RADIUS;
    let mut luma = vec![0.0f32; stride * rows];
    let mut chroma_u = vec![0.0f32; stride * rows];
    let mut chroma_v = vec![0.0f32; stride * rows];
    let source = img.as_raw();
    for row in 0..rows {
        let y = row.saturating_sub(RADIUS).min(height - 1);
        for column in 0..stride {
            let x = column.saturating_sub(RADIUS).min(width - 1);
            let px = &source[(y * width + x) * 4..][..3];
            let yuv = rgb_to_yuv([px[0] as f32, px[1] as f32, px[2] as f32]);
            let at = row * stride + column;
            luma[at] = yuv[0];
            chroma_u[at] = yuv[1];
            chroma_v[at] = yuv[2];
        }
    }

    if smooth_color {
        gaussian_5tap(&mut chroma_u, stride, rows, &spatial);
        gaussian_5tap(&mut chroma_v, stride, rows, &spatial);
    }

    let sigma_r = 0.4 * settings.luminance.max(0.001) * 255.0;
    let falloff = 1.0 / (2.0 * sigma_r * sigma_r);
    // Sums and weights of the current row and the two below it. The centre pixel always
    // has weight 1, and every pair of neighbours is calculated once for both pixels.
    let mut open_rows = [0, 1, 2].map(|_| (vec![0.0f32; stride], vec![0.0f32; stride]));
    let mut weights = vec![0.0f32; stride];
    let smooth_row =
        |row: usize, open_rows: &mut [(Vec<f32>, Vec<f32>); 3], weights: &mut [f32]| {
            let [current, below @ ..] = open_rows;
            let line = &luma[row * stride..][..stride];
            for (sum, value) in current.0.iter_mut().zip(line) {
                *sum += value;
            }
            for total in current.1.iter_mut() {
                *total += 1.0;
            }
            for dx in 1..=RADIUS {
                let spatial_weight = spatial[RADIUS] * spatial[RADIUS + dx];
                let (left, right) = (&line[..stride - dx], &line[dx..]);
                pair_weights(weights, left, right, spatial_weight, falloff);
                add_weighted(current, 0, right, weights);
                add_weighted(current, dx, left, weights);
            }
            for (dy, other) in below.iter_mut().enumerate() {
                let dy = dy + 1;
                if row + dy >= rows {
                    break;
                }
                let other_line = &luma[(row + dy) * stride..][..stride];
                for (i, weight_x) in spatial.iter().enumerate() {
                    // Columns that are inside the plane for both pixels of the pair.
                    let (from, to) = (RADIUS.saturating_sub(i), i.saturating_sub(RADIUS));
                    let length = stride - from.max(to);
                    let (a, b) = (&line[from..][..length], &other_line[to..][..length]);
                    pair_weights(weights, a, b, spatial[RADIUS + dy] * weight_x, falloff);
                    add_weighted(current, from, b, weights);
                    add_weighted(other, to, a, weights);
                }
            }
        };
    let next_row = |open_rows: &mut [(Vec<f32>, Vec<f32>); 3]| {
        open_rows.rotate_left(1);
        open_rows[2].0.fill(0.0);
        open_rows[2].1.fill(0.0);
    };
    if smooth_luminance {
        for row in 0..RADIUS {
            smooth_row(row, &mut open_rows, &mut weights);
            next_row(&mut open_rows);
        }
    }

    let buffer: &mut [u8] = img;
    for (y, out_row) in buffer.chunks_exact_mut(width * 4).enumerate() {
        let start = (y + RADIUS) * stride + RADIUS;
        let centers = &luma[start..][..width];
        if smooth_luminance {
            smooth_row(y + RADIUS, &mut open_rows, &mut weights);
        }
        let sums = &open_rows[0].0[RADIUS..][..width];
        let totals = &open_rows[0].1[RADIUS..][..width];

        let us = &chroma_u[start..][..width];
        let vs = &chroma_v[start..][..width];
        for (x, px) in out_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let out_y = if smooth_luminance {
                sums[x] / totals[x]
            } else {
                centers[x]
            };
            let rgb = yuv_to_rgb([out_y, us[x], vs[x]]);
            px[0] = clamp_u8(rgb[0]);
            px[1] = clamp_u8(rgb[1]);
            px[2] = clamp_u8(rgb[2]);
        }
        if smooth_luminance {
            next_row(&mut open_rows);
        }
    }
}

/// The weights of neighbouring pixels: `spatial * exp(-(a - b)^2 * falloff)`.
#[inline(always)]
fn pair_weights(weights: &mut [f32], a: &[f32], b: &[f32], spatial: f32, falloff: f32) {
    for ((weight, a), b) in weights.iter_mut().zip(a).zip(b) {
        let diff = a - b;
        *weight = spatial * exp_minus(diff * diff * falloff);
    }
}

/// Adds weighted values to the sums and weights of a row, starting at a column.
#[inline(always)]
fn add_weighted(row: &mut (Vec<f32>, Vec<f32>), from: usize, values: &[f32], weights: &[f32]) {
    let targets = row.0[from..].iter_mut().zip(&mut row.1[from..]);
    for (((sum, total), value), weight) in targets.zip(values).zip(weights) {
        *sum += value * weight;
        *total += weight;
    }
}

/// `exp(-x)` for `x >= 0` as `(1 - x / 256)^256`. Only multiplications, so loops
/// can use SIMD, and close enough for weights.
#[inline(always)]
fn exp_minus(x: f32) -> f32 {
    let mut value = fmax(1.0 - x * (1.0 / 256.0), 0.0);
    for _ in 0..8 {
        value *= value;
    }
    value
}

/// Separable 5-tap filter. The outer two rows and columns are borders and are only read.
fn gaussian_5tap(plane: &mut [f32], stride: usize, rows: usize, weights: &[f32; 5]) {
    let total: f32 = weights.iter().sum();
    let w = weights.map(|weight| weight / total);
    let mut horizontal = plane.to_vec();
    for row in 0..rows {
        let line = &plane[row * stride..][..stride];
        let out = &mut horizontal[row * stride..][..stride];
        for (value, n) in out[2..].iter_mut().zip(line.windows(5)) {
            *value = n[0] * w[0] + n[1] * w[1] + n[2] * w[2] + n[3] * w[3] + n[4] * w[4];
        }
    }
    for row in 2..rows - 2 {
        let line = |offset: usize| &horizontal[(row + offset - 2) * stride..][..stride];
        let (a, b, c, d, e) = (line(0), line(1), line(2), line(3), line(4));
        let out = &mut plane[row * stride..][..stride];
        for x in 0..stride {
            out[x] = a[x] * w[0] + b[x] * w[1] + c[x] * w[2] + d[x] * w[3] + e[x] * w[4];
        }
    }
}

// Helpers
fn rgb_to_yuv(rgb: [f32; 3]) -> [f32; 3] {
    let y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let u = 0.492 * (rgb[2] - y);
    let v = 0.877 * (rgb[0] - y);
    [y, u, v]
}

fn yuv_to_rgb(yuv: [f32; 3]) -> [f32; 3] {
    let y = yuv[0];
    let u = yuv[1];
    let v = yuv[2];
    let r = y + 1.13983 * v;
    let g = y - 0.39465 * u - 0.58060 * v;
    let b = y + 2.03211 * u;
    [r, g, b]
}

/// The part after the decimal point, with the sign of the value.
#[inline(always)]
fn fraction(value: f32) -> f32 {
    value - value as i32 as f32
}

/// Number of pixels that [`map_blocks`] handles at once.
pub(crate) const BLOCK: usize = 8;

/// Changes the colours of an image in blocks of neighbouring pixels.
///
/// The closure gets the column and row of the first pixel and one array per channel with
/// values from 0 to 1. Loops over these arrays without branches become SIMD code. At the
/// end of a row the block is only partly used.
#[inline(always)]
pub(crate) fn map_blocks(
    img: &mut RgbaImage,
    mut map: impl FnMut(usize, usize, &mut [[f32; BLOCK]; 3]),
) {
    let stride = img.width() as usize * 4;
    if stride == 0 {
        return;
    }
    let buffer: &mut [u8] = img;
    for (y, row) in buffer.chunks_exact_mut(stride).enumerate() {
        for (index, pixels) in row.chunks_mut(BLOCK * 4).enumerate() {
            // Whole pixels as numbers: shifts suit SIMD, picking single bytes does not.
            let mut block = [0u8; BLOCK * 4];
            block[..pixels.len()].copy_from_slice(pixels);
            let mut packed = [0u32; BLOCK];
            for (value, bytes) in packed.iter_mut().zip(block.as_chunks::<4>().0) {
                *value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            let mut colors = [[0.0f32; BLOCK]; 3];
            for (c, channel) in colors.iter_mut().enumerate() {
                for (value, packed) in channel.iter_mut().zip(&packed) {
                    *value = ((packed >> (8 * c)) & 255) as i32 as f32 / 255.0;
                }
            }
            map(index * BLOCK, y, &mut colors);
            for value in &mut packed {
                *value &= 0xff00_0000;
            }
            for (c, channel) in colors.iter().enumerate() {
                for (value, packed) in channel.iter().zip(&mut packed) {
                    let level = clamp(value * 255.0, 0.0, 255.0) as i32 as u32;
                    *packed |= level << (8 * c);
                }
            }
            for (value, bytes) in packed.iter().zip(block.as_chunks_mut::<4>().0) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
            pixels.copy_from_slice(&block[..pixels.len()]);
        }
    }
}

#[inline(always)]
pub(crate) fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];

    let max = fmax(fmax(r, g), b);
    let min = fmin(fmin(r, g), b);
    let delta = max - min;

    // Every case is calculated and one is chosen, so that loops can use SIMD.
    let sector = (r - g) / delta + 4.0;
    let sector = if max == g {
        (b - r) / delta + 2.0
    } else {
        sector
    };
    let sector = if max == r { (g - b) / delta } else { sector };
    let h = sector / 6.0;
    let h = if h < 0.0 { h + 1.0 } else { h };
    let h = if delta > 0.0 { h } else { 0.0 };

    let l = (max + min) / 2.0;
    let s = delta / (1.0 - (2.0 * l - 1.0).abs());
    let s = if delta == 0.0 { 0.0 } else { s };

    [h, s, l]
}

#[inline(always)]
pub(crate) fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let h = hsl[0];
    let s = hsl[1];
    let l = hsl[2];

    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - (2.0 * fraction(h * 3.0) - 1.0).abs());
    let m = l - c / 2.0;

    // The brightest and the middle channel for each sixth of the colour wheel.
    let pick = |full: bool, middle: bool| {
        let value = if middle { x } else { 0.0 };
        if full {
            c
        } else {
            value
        }
    };
    let [s1, s2, s3, s4, s5] = [1.0f32, 2.0, 3.0, 4.0, 5.0].map(|sixth| h < sixth / 6.0);
    let r = pick(s1 | !s5, s2 | !s4);
    let g = pick(!s1 & s3, s1 | (!s3 & s4));
    let b = pick(!s3 & s5, (!s2 & s3) | !s5);

    [r + m, g + m, b + m]
}

/// Moves every color away from the gray of the same brightness, or towards it.
pub(crate) fn apply_saturation_in_place(img: &mut RgbaImage, settings: &ColorSettings) {
    let saturation = 1.0 + clamp(settings.saturation.unwrap_or(0.0), -1.0, 1.0);
    let vibrance = clamp(settings.vibrance.unwrap_or(0.0), -1.0, 1.0);
    if saturation == 1.0 && vibrance == 0.0 {
        return;
    }
    // The result is rounded down afterwards.
    const ROUND: f32 = 0.5 / 255.0;
    map_blocks(img, |_, _, [r, g, b]| {
        for i in 0..BLOCK {
            let gray = 0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i];
            let colorful = fmax(fmax(r[i], g[i]), b[i]) - fmin(fmin(r[i], g[i]), b[i]);
            let factor = saturation * (1.0 + vibrance * (1.0 - colorful));
            r[i] = gray + (r[i] - gray) * factor + ROUND;
            g[i] = gray + (g[i] - gray) * factor + ROUND;
            b[i] = gray + (b[i] - gray) * factor + ROUND;
        }
    });
}

pub(crate) fn apply_hsl_in_place(img: &mut RgbaImage, settings: &HslSettings) {
    // Range centers in Hue (0..1)
    // Red (0), Orange (30), Yellow (60), Green (120), Aqua (180), Blue (240), Purple (270), Magenta (300)
    // Actually standard 8-range is often:
    // Red: 0/360
    // Orange: 30
    // Yellow: 60
    // Green: 120
    // Aqua/Cyan: 180
    // Blue: 240
    // Purple/Violet: 270
    // Magenta: 300

    let ranges = [
        (0.0 / 360.0, &settings.red),
        (30.0 / 360.0, &settings.orange),
        (60.0 / 360.0, &settings.yellow),
        (120.0 / 360.0, &settings.green),
        (180.0 / 360.0, &settings.aqua),
        (240.0 / 360.0, &settings.blue),
        (270.0 / 360.0, &settings.purple),
        (300.0 / 360.0, &settings.magenta),
    ];

    // Ranges without a setting do not change anything.
    let ranges: Vec<_> = ranges
        .into_iter()
        .filter(|(_, s)| s.hue != 0.0 || s.saturation != 0.0 || s.luminance != 0.0)
        .collect();

    map_blocks(img, |_, _, [r, g, b]| {
        let mut hue = [0.0f32; BLOCK];
        let mut saturation = [0.0f32; BLOCK];
        let mut lightness = [0.0f32; BLOCK];
        for i in 0..BLOCK {
            [hue[i], saturation[i], lightness[i]] = rgb_to_hsl([r[i], g[i], b[i]]);
        }

        let mut delta_h = [0.0f32; BLOCK];
        let mut delta_s = [0.0f32; BLOCK];
        let mut delta_l = [0.0f32; BLOCK];
        for (center, s) in &ranges {
            for i in 0..BLOCK {
                // Hue distance with wrapping
                let dist = (hue[i] - center).abs();
                let dist = if dist > 0.5 { 1.0 - dist } else { dist };

                // A smooth falloff over 60 degrees on each side, so ranges overlap.
                let t = dist / (60.0 / 360.0);
                let weight = 1.0 - t * t * (3.0 - 2.0 * t);
                let weight = if t < 1.0 { weight } else { 0.0 };

                delta_h[i] += s.hue * weight;
                delta_s[i] += s.saturation * weight;
                delta_l[i] += s.luminance * weight;
            }
        }

        for i in 0..BLOCK {
            // Hue wraps around, saturation and lightness end at their limits.
            let h = fraction(hue[i] + delta_h[i] * (30.0 / 360.0));
            let h = if h < 0.0 { h + 1.0 } else { h };
            let s = clamp(saturation[i] + delta_s[i], 0.0, 1.0);
            let l = clamp(lightness[i] + delta_l[i], 0.0, 1.0);
            [r[i], g[i], b[i]] = hsl_to_rgb([h, s, l]);
        }
    });
}

fn curve_tables(settings: &CurvesSettings) -> ToneTables {
    let master_lut = settings
        .master
        .as_ref()
        .map(|c| generate_curve_lut(&c.points))
        .unwrap_or_else(|| (0..256).map(|i| i as f32 / 255.0).collect());

    let red_lut = settings
        .red
        .as_ref()
        .map(|c| generate_curve_lut(&c.points))
        .unwrap_or_else(|| (0..256).map(|i| i as f32 / 255.0).collect());

    let green_lut = settings
        .green
        .as_ref()
        .map(|c| generate_curve_lut(&c.points))
        .unwrap_or_else(|| (0..256).map(|i| i as f32 / 255.0).collect());

    let blue_lut = settings
        .blue
        .as_ref()
        .map(|c| generate_curve_lut(&c.points))
        .unwrap_or_else(|| (0..256).map(|i| i as f32 / 255.0).collect());

    // Combine Master and RGB luts
    let mut combined_r = [0u8; 256];
    let mut combined_g = [0u8; 256];
    let mut combined_b = [0u8; 256];

    let intensity = settings.intensity;

    for i in 0..256 {
        let original_f = i as f32 / 255.0;
        // Apply master first, then channel curve
        let m = master_lut[i];
        // For channel curves, we need to interpolate because master might map to non-integer
        let r = sample_lut_linear(&red_lut, m);
        let g = sample_lut_linear(&green_lut, m);
        let b = sample_lut_linear(&blue_lut, m);

        // Mix with original if intensity < 1.0
        let r_final = original_f * (1.0 - intensity) + r * intensity;
        let g_final = original_f * (1.0 - intensity) + g * intensity;
        let b_final = original_f * (1.0 - intensity) + b * intensity;

        combined_r[i] = clamp_u8(r_final * 255.0);
        combined_g[i] = clamp_u8(g_final * 255.0);
        combined_b[i] = clamp_u8(b_final * 255.0);
    }

    ToneTables([combined_r, combined_g, combined_b])
}

fn sample_lut_linear(lut: &[f32], x: f32) -> f32 {
    let x = clamp(x, 0.0, 1.0) * 255.0;
    let i = x.floor() as usize;
    let f = x - i as f32;
    if i >= 255 {
        lut[255]
    } else {
        lut[i] * (1.0 - f) + lut[i + 1] * f
    }
}

pub fn generate_curve_lut(points: &[crate::CurvePoint]) -> Vec<f32> {
    if points.is_empty() {
        return (0..256).map(|i| i as f32 / 255.0).collect();
    }

    // Sort points by X
    let mut sorted_points = points.to_vec();
    sorted_points.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());

    // Ensure we have 0 and 1
    if sorted_points[0].x > 0.0 {
        sorted_points.insert(
            0,
            crate::CurvePoint {
                x: 0.0,
                y: sorted_points[0].y,
            },
        );
    }
    if sorted_points.last().unwrap().x < 1.0 {
        let last_y = sorted_points.last().unwrap().y;
        sorted_points.push(crate::CurvePoint { x: 1.0, y: last_y });
    }

    if sorted_points.len() < 2 {
        return (0..256).map(|i| i as f32 / 255.0).collect();
    }

    // Natural Cubic Spline
    let n = sorted_points.len();
    let mut h = vec![0.0; n - 1];
    for i in 0..n - 1 {
        h[i] = sorted_points[i + 1].x - sorted_points[i].x;
        if h[i] == 0.0 {
            h[i] = 1e-6;
        } // Avoid division by zero
    }

    let mut alpha = vec![0.0; n - 1];
    for i in 1..n - 1 {
        alpha[i] = 3.0 / h[i] * (sorted_points[i + 1].y - sorted_points[i].y)
            - 3.0 / h[i - 1] * (sorted_points[i].y - sorted_points[i - 1].y);
    }

    let mut l = vec![1.0; n];
    let mut mu = vec![0.0; n];
    let mut z = vec![0.0; n];

    for i in 1..n - 1 {
        l[i] = 2.0 * (sorted_points[i + 1].x - sorted_points[i - 1].x) - h[i - 1] * mu[i - 1];
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }

    let mut b = vec![0.0; n];
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];

    for j in (0..n - 1).rev() {
        c[j] = z[j] - mu[j] * c[j + 1];
        b[j] = (sorted_points[j + 1].y - sorted_points[j].y) / h[j]
            - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
    }

    let mut lut = Vec::with_capacity(256);
    for i in 0..256 {
        let x = i as f32 / 255.0;
        // Find interval
        let mut idx = n - 2;
        for j in 0..n - 1 {
            if x <= sorted_points[j + 1].x {
                idx = j;
                break;
            }
        }

        let dx = x - sorted_points[idx].x;
        let y = sorted_points[idx].y + b[idx] * dx + c[idx] * dx * dx + d[idx] * dx * dx * dx;
        lut.push(clamp(y, 0.0, 1.0));
    }

    lut
}

pub(crate) fn apply_lut_in_place(
    img: &mut RgbaImage,
    lut_data: &[f32],
    size: u32,
    settings: &Lut3DSettings,
) {
    if settings.intensity <= 0.0 {
        return;
    }

    let size_f = size as f32;
    let max_idx = size_f - 1.0;
    let intensity = clamp(settings.intensity, 0.0, 1.0);

    for pixel in img.pixels_mut() {
        let r_in = pixel[0] as f32 / 255.0;
        let g_in = pixel[1] as f32 / 255.0;
        let b_in = pixel[2] as f32 / 255.0;
        // alpha ignored for LUT

        // Map 0..1 to 0..size-1 (LUT coordinate space)
        let r_c = r_in * max_idx;
        let g_c = g_in * max_idx;
        let b_c = b_in * max_idx;

        // Trilinear interpolation
        // Indices
        let r0 = r_c.floor() as u32;
        let g0 = g_c.floor() as u32;
        let b0 = b_c.floor() as u32;

        let r1 = (r0 + 1).min(size - 1);
        let g1 = (g0 + 1).min(size - 1);
        let b1 = (b0 + 1).min(size - 1);

        // Weights
        let rw = r_c - r0 as f32;
        let gw = g_c - g0 as f32;
        let bw = b_c - b0 as f32;

        let sample = |r, g, b| {
            let idx = ((b * size + g) * size + r) as usize * 3;
            // .cube format is (size*size*size) lines.
            // Standard order: Red changes fastest, then Green, then Blue.
            // i.e. loop B, loop G, loop R.
            // Index = b * size*size + g * size + r.
            if idx + 2 < lut_data.len() {
                [lut_data[idx], lut_data[idx + 1], lut_data[idx + 2]]
            } else {
                [r_in, g_in, b_in] // Fallback (shouldn't happen if size is correct)
            }
        };

        // 8 corners
        let c000 = sample(r0, g0, b0);
        let c100 = sample(r1, g0, b0);
        let c010 = sample(r0, g1, b0);
        let c001 = sample(r0, g0, b1);
        let c110 = sample(r1, g1, b0);
        let c101 = sample(r1, g0, b1);
        let c011 = sample(r0, g1, b1);
        let c111 = sample(r1, g1, b1);

        // Interpolate along R
        let c00 = [
            c000[0] * (1.0 - rw) + c100[0] * rw,
            c000[1] * (1.0 - rw) + c100[1] * rw,
            c000[2] * (1.0 - rw) + c100[2] * rw,
        ];
        let c10 = [
            c010[0] * (1.0 - rw) + c110[0] * rw,
            c010[1] * (1.0 - rw) + c110[1] * rw,
            c010[2] * (1.0 - rw) + c110[2] * rw,
        ];
        let c01 = [
            c001[0] * (1.0 - rw) + c101[0] * rw,
            c001[1] * (1.0 - rw) + c101[1] * rw,
            c001[2] * (1.0 - rw) + c101[2] * rw,
        ];
        let c11 = [
            c011[0] * (1.0 - rw) + c111[0] * rw,
            c011[1] * (1.0 - rw) + c111[1] * rw,
            c011[2] * (1.0 - rw) + c111[2] * rw,
        ];

        // Interpolate along G
        let c0 = [
            c00[0] * (1.0 - gw) + c10[0] * gw,
            c00[1] * (1.0 - gw) + c10[1] * gw,
            c00[2] * (1.0 - gw) + c10[2] * gw,
        ];
        let c1 = [
            c01[0] * (1.0 - gw) + c11[0] * gw,
            c01[1] * (1.0 - gw) + c11[1] * gw,
            c01[2] * (1.0 - gw) + c11[2] * gw,
        ];

        // Interpolate along B
        let c = [
            c0[0] * (1.0 - bw) + c1[0] * bw,
            c0[1] * (1.0 - bw) + c1[1] * bw,
            c0[2] * (1.0 - bw) + c1[2] * bw,
        ];

        // Mix with original (intensity)
        let r_out = r_in * (1.0 - intensity) + c[0] * intensity;
        let g_out = g_in * (1.0 - intensity) + c[1] * intensity;
        let b_out = b_in * (1.0 - intensity) + c[2] * intensity;

        pixel[0] = clamp_u8(r_out * 255.0);
        pixel[1] = clamp_u8(g_out * 255.0);
        pixel[2] = clamp_u8(b_out * 255.0);
    }
}
pub(crate) fn apply_split_toning_in_place(img: &mut RgbaImage, settings: &SplitToningSettings) {
    let shadow_h = settings.shadow_hue / 360.0;
    let shadow_s = clamp(settings.shadow_sat, 0.0, 1.0);
    let highlight_h = settings.highlight_hue / 360.0;
    let highlight_s = clamp(settings.highlight_sat, 0.0, 1.0);
    let balance = clamp(settings.balance, -1.0, 1.0);

    let shadow_rgb = hsl_to_rgb([shadow_h, shadow_s, 0.5]);
    let highlight_rgb = hsl_to_rgb([highlight_h, highlight_s, 0.5]);

    // Balance shifts the midpoint from 0 (-1) to 1 (1).
    let mid = 0.5 + balance * 0.5;

    map_blocks(img, |_, _, colors| {
        // Shadow/Highlight masks with smooth transition
        let mut shadow_mask = [0.0f32; BLOCK];
        let mut highlight_mask = [0.0f32; BLOCK];
        for i in 0..BLOCK {
            let lum = 0.299 * colors[0][i] + 0.587 * colors[1][i] + 0.114 * colors[2][i];
            highlight_mask[i] = clamp((lum - mid) / fmax(1.0 - mid, 0.01), 0.0, 1.0);
            shadow_mask[i] = 1.0 - clamp(lum / fmax(mid, 0.01), 0.0, 1.0);
        }
        for (strength, tint, mask) in [
            (shadow_s, &shadow_rgb, &shadow_mask),
            (highlight_s, &highlight_rgb, &highlight_mask),
        ] {
            if strength > 0.0 {
                for (channel, blend) in colors.iter_mut().zip(tint) {
                    soft_light(channel, *blend, mask);
                }
            }
        }
    });
}

/// Soft light with one strength for a whole channel, mixed in by a mask.
#[inline(always)]
fn soft_light(channel: &mut [f32; BLOCK], blend: f32, mask: &[f32; BLOCK]) {
    let strength = 2.0 * blend - 1.0;
    // The choice is made once per block. Dark tints need no square root.
    if blend < 0.5 {
        for (value, mask) in channel.iter_mut().zip(mask) {
            let base = *value;
            let tinted = base + strength * base * (1.0 - base);
            *value = tinted * mask + base * (1.0 - mask);
        }
    } else {
        for (value, mask) in channel.iter_mut().zip(mask) {
            let base = *value;
            let polynomial = ((16.0 * base - 12.0) * base + 4.0) * base;
            let root = base.sqrt();
            // Arithmetic instead of a choice, because the compiler turns that into a branch.
            let dark = (base <= 0.25) as i32 as f32;
            let target = polynomial * dark + root * (1.0 - dark);
            let tinted = base + strength * (target - base);
            *value = tinted * mask + base * (1.0 - mask);
        }
    }
}

/// Replaces the colours of a row and keeps its alpha values.
fn copy_colors(row: &mut [u8], colors: &[u8]) {
    for (pixel, color) in row
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(colors.as_chunks::<4>().0)
    {
        let old = u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]);
        let new = u32::from_le_bytes([color[0], color[1], color[2], color[3]]);
        pixel.copy_from_slice(&((old & 0xff00_0000) | (new & 0x00ff_ffff)).to_le_bytes());
    }
}

pub(crate) fn apply_vignette_in_place(
    img: &mut RgbaImage,
    settings: &VignetteSettings,
    offset_x: i32,
    offset_y: i32,
    full_width: u32,
    full_height: u32,
) {
    if settings.amount.abs() < 1e-4 {
        return;
    }

    // Vignette is calculated based on full image center
    let center_x = full_width as f32 / 2.0;
    let center_y = full_height as f32 / 2.0;

    let radius_max_x = center_x;
    let radius_max_y = center_y;

    let roundness = clamp(settings.roundness, -1.0, 1.0);
    let feather = clamp(settings.feather, 0.0, 1.0);
    let amount = clamp(settings.amount, -1.0, 1.0);
    let midpoint = clamp(settings.midpoint, 0.0, 1.0);

    let low = midpoint * (1.0 - 0.9 * feather);
    let high = 1.0 + feather;
    let range = fmax(high - low, 1e-5);

    map_blocks(img, |x, y, colors| {
        let dy = ((offset_y + y as i32) as f32 - center_y) / radius_max_y;
        let mut mask = [0.0f32; BLOCK];
        for (i, mask) in mask.iter_mut().enumerate() {
            let dx = ((offset_x + (x + i) as i32) as f32 - center_x) / radius_max_x;
            let oval = (dx * dx + dy * dy).sqrt();
            let rect = fmax(dx.abs(), dy.abs());
            let mixed = oval * (1.0 - roundness) + rect * roundness;
            let dist = if roundness >= 0.0 { mixed } else { oval };

            let t = clamp((dist - low) / range, 0.0, 1.0);
            *mask = t * t * (3.0 - 2.0 * t);
        }
        for channel in colors {
            for (value, mask) in channel.iter_mut().zip(&mask) {
                let darker = *value * (1.0 - mask * amount.abs());
                let lighter = *value + (1.0 - *value) * (mask * amount);
                *value = if amount < 0.0 { darker } else { lighter };
            }
        }
    });
}

pub(crate) fn apply_sharpen_in_place(img: &mut RgbaImage, settings: &SharpenSettings) {
    if settings.amount <= 0.0 {
        return;
    }

    let (width, height) = (img.width() as usize, img.height() as usize);
    let sigma = settings.radius.max(0.1);
    let rows = gaussian_windows(sigma, height);
    let columns = gaussian_windows(sigma, width);
    // Columns whose window is complete share one set of weights.
    let reach = (sigma * 2.0 + 0.5).ceil() as usize - 1;
    let inner = reach..width.saturating_sub(reach).max(reach);

    let stride = width * 4;
    let source = img.as_raw().clone();
    let edges = (settings.masking > 0.0).then(|| colors::edge_shares(img, settings.masking));
    let mut vertical = vec![0.0f32; stride];
    let mut blurred = vec![0.0f32; stride];
    let mut result = vec![0u8; stride];
    let buffer: &mut [u8] = img;
    for (y, (out, (top, weights))) in buffer.chunks_exact_mut(stride).zip(&rows).enumerate() {
        vertical.fill(0.0);
        for (i, weight) in weights.iter().enumerate() {
            let line = &source[(top + i) * stride..][..stride];
            for (sum, value) in vertical.iter_mut().zip(line) {
                *sum += *value as f32 * weight;
            }
        }

        blurred.fill(0.0);
        if !inner.is_empty() {
            let target = &mut blurred[inner.start * 4..inner.end * 4];
            for (i, weight) in columns[inner.start].1.iter().enumerate() {
                for (sum, value) in target.iter_mut().zip(&vertical[i * 4..]) {
                    *sum += value * weight;
                }
            }
        }
        for x in (0..width).filter(|x| !inner.contains(x)) {
            let (left, weights) = &columns[x];
            for (i, weight) in weights.iter().enumerate() {
                for c in 0..3 {
                    blurred[x * 4 + c] += vertical[(left + i) * 4 + c] * weight;
                }
            }
        }

        // All four channels alike, which suits SIMD. The alpha result is dropped.
        for ((result, value), blur) in result.iter_mut().zip(&*out).zip(&blurred) {
            let value = *value as f32;
            let blur = clamp(blur + 0.5, 0.0, 255.0) as i32 as f32;
            let diff = value - blur;
            let sharpened = value + diff * settings.amount;
            let changed = diff.abs() * 255.0 >= settings.threshold;
            *result = clamp_u8(if changed { sharpened } else { value });
        }
        if let Some(edges) = &edges {
            let shares = &edges[y * width..][..width];
            let old = out.as_chunks::<4>().0;
            for ((new, old), share) in result
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(old)
                .zip(shares)
            {
                for (new, old) in new.iter_mut().zip(old) {
                    let old = *old as f32;
                    *new = clamp_u8(old + (*new as f32 - old) * share + 0.5);
                }
            }
        }
        copy_colors(out, &result);
    }
}

/// For every position the first sample of its Gaussian window and the weights.
/// The window ends at the edge of the image.
fn gaussian_windows(sigma: f32, length: usize) -> Vec<(usize, Vec<f32>)> {
    let support = sigma * 2.0;
    (0..length)
        .map(|position| {
            let center = position as f32 + 0.5;
            let first = (center - support).floor().max(0.0) as usize;
            let end = ((center + support).ceil() as usize).clamp(first + 1, length);
            let weights: Vec<f32> = (first..end)
                .map(|i| {
                    let distance = i as f32 - position as f32;
                    (-(distance * distance) / (2.0 * sigma * sigma)).exp()
                })
                .collect();
            let total: f32 = weights.iter().sum();
            (first, weights.iter().map(|weight| weight / total).collect())
        })
        .collect()
}

/// How far steps look around. It depends on the whole frame, never on a tile, so that
/// a small preview looks like the export.
#[derive(Clone, Copy)]
struct Radii {
    clarity: u32,
    texture: u32,
    fringe: u32,
}

impl Radii {
    fn new(width: u32, height: u32) -> Self {
        let short = width.min(height) as f32;
        Self {
            clarity: (short / 64.0).clamp(8.0, 100.0) as u32,
            texture: (short / 400.0).clamp(1.0, 16.0) as u32,
            fringe: (short / 700.0).clamp(1.0, 8.0) as u32,
        }
    }
}

/// Adds the difference to a box blur. The blur keeps running sums, so its cost does
/// not depend on the radius.
///
/// With `KEEP_EDGES`, large differences hardly change: they are edges and no structure.
fn apply_local_contrast<const KEEP_EDGES: bool>(img: &mut RgbaImage, amount: f32, radius: u32) {
    let (width, height) = (img.width() as usize, img.height() as usize);
    let radius = radius as usize;
    if width == 0 || height == 0 || radius == 0 {
        return;
    }
    let stride = width * 4;
    let mean = BoxMean::new(2 * radius + 1);

    // The sums of the four channels of a pixel share one number with 16 bits each.
    // They fit because the radius is at most 100.
    debug_assert!(2 * radius < 256);
    let mut horizontal = vec![0u8; stride * height];
    let mut line_sums = vec![0u16; stride];
    let mut padded = vec![0u64; width + 2 * radius + 1];
    for (line, out) in img
        .chunks_exact(stride)
        .zip(horizontal.chunks_exact_mut(stride))
    {
        // The edge pixels repeat outside the image.
        let inner = &mut padded[radius..radius + width];
        for (value, pixel) in inner.iter_mut().zip(line.as_chunks::<4>().0) {
            *value = spread_channels(u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]));
        }
        let (first, last) = (inner[0], inner[width - 1]);
        padded[..radius].fill(first);
        padded[radius + width..].fill(last);

        let mut sum: u64 = padded[..2 * radius].iter().sum();
        let entering = &padded[2 * radius..];
        for ((target, entering), leaving) in line_sums
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(entering)
            .zip(&padded)
        {
            sum += entering;
            for (c, value) in target.iter_mut().enumerate() {
                *value = (sum >> (16 * c)) as u16;
            }
            sum -= leaving;
        }
        for (target, sum) in out.iter_mut().zip(&line_sums) {
            *target = mean.of(*sum);
        }
    }

    // Whole rows at a time, which reads the memory in order.
    let row = |y: usize| &horizontal[y.min(height - 1) * stride..][..stride];
    let mut sums: Vec<u16> = row(0)
        .iter()
        .map(|value| *value as u16 * (radius as u16 + 1))
        .collect();
    for y in 1..=radius {
        for (sum, value) in sums.iter_mut().zip(row(y)) {
            *sum += *value as u16;
        }
    }
    let mut result = vec![0u8; stride];
    let buffer: &mut [u8] = img;
    for (y, out) in buffer.chunks_exact_mut(stride).enumerate() {
        for ((result, value), sum) in result.iter_mut().zip(&*out).zip(&sums) {
            let value = *value as f32;
            let blurred = mean.of(*sum) as i32 as f32;
            let mut difference = value - blurred;
            if KEEP_EDGES {
                // Half of the effect remains at a difference of 25.
                difference /= 1.0 + difference * difference * (1.0 / 625.0);
            }
            *result = clamp_u8(value + difference * amount);
        }
        copy_colors(out, &result);
        let entering = row(y + radius + 1);
        let leaving = row(y.saturating_sub(radius));
        for ((sum, entering), leaving) in sums.iter_mut().zip(entering).zip(leaving) {
            *sum = *sum + *entering as u16 - *leaving as u16;
        }
    }
}

/// Spreads the four bytes of a pixel over four numbers of 16 bits.
#[inline(always)]
fn spread_channels(pixel: u32) -> u64 {
    let value = pixel as u64;
    let value = (value | (value << 16)) & 0x0000_ffff_0000_ffff;
    (value | (value << 8)) & 0x00ff_00ff_00ff_00ff
}

/// Divides sums of `count` bytes without a division per value.
struct BoxMean(f32);

impl BoxMean {
    fn new(count: usize) -> Self {
        Self(1.0 / count as f32)
    }

    /// Rounded down. The fractions of the exact result are at least `1 / count` apart,
    /// so the small offset only makes up for the rounding of the factor.
    #[inline(always)]
    fn of(&self, sum: u16) -> u8 {
        clamp_u8(sum as i32 as f32 * self.0 + 0.001)
    }
}

pub(crate) fn apply_dehaze_in_place(img: &mut RgbaImage, settings: &DehazeSettings) {
    if settings.amount <= 0.0 {
        return;
    }

    // Simple Dehaze: "De-fog"
    // Concept: Haze adds a white veil. Dark regions get brighter.
    // 1. Estimate Veil: Dark Channel.
    // 2. Subtract Veil.

    let amount = clamp(settings.amount, 0.0, 1.0) * 0.95; // Limit max amount

    // Optimisation: We can just do per-pixel operation for speed
    // T(x) = 1 - w * min(r,g,b)
    // J(x) = (I(x) - A) / max(T(x), 0.1) + A
    // Taking A = 1.0 (255) approx.

    map_blocks(img, |_, _, colors| {
        let mut transmission = [0.0f32; BLOCK];
        for (i, value) in transmission.iter_mut().enumerate() {
            let dark = fmin(fmin(colors[0][i], colors[1][i]), colors[2][i]);
            // The limit prevents a division by zero.
            *value = fmax(1.0 - amount * dark, 0.1);
        }
        // Recover: J = (I - 1) / t + 1, assuming white haze
        for channel in colors {
            for (value, transmission) in channel.iter_mut().zip(&transmission) {
                *value = (*value - 1.0) / transmission + 1.0;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChannelCurve, CropRect, CurvePoint};
    use crate::{
        ClaritySettings, ColorSettings, CropSettings, CurvesSettings, DehazeSettings,
        DenoiseSettings, ExposureSettings, GeometrySettings, HslSettings, LensDistortionSettings,
        SharpenSettings, SplitToningSettings, VignetteSettings,
    };

    fn create_test_image(width: u32, height: u32, color: [u8; 4]) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        for pixel in img.pixels_mut() {
            *pixel = Rgba(color);
        }
        img
    }

    #[test]
    fn test_apply_exposure() {
        let mut img = create_test_image(10, 10, [100, 100, 100, 255]);
        let settings = ExposureSettings {
            exposure: Some(1.0), // +1 stop = double values
            ..Default::default()
        };
        exposure_tables(&settings).apply(&mut img);

        let px = img.get_pixel(0, 0);
        // 100/255 * 2 = 200/255 approx.
        // 100 * 2 = 200.
        assert!(px[0] >= 199 && px[0] <= 201);
    }

    #[test]
    fn test_apply_color_temperature() {
        let mut img = create_test_image(10, 10, [128, 128, 128, 255]);
        let settings = ColorSettings {
            temperature: Some(0.5), // Warmer: more red, less blue
            ..Default::default()
        };
        color_balance_tables(&settings).apply(&mut img);

        let px = img.get_pixel(0, 0);
        assert!(px[0] > 128); // Red increased
        assert!(px[2] < 128); // Blue decreased
    }

    #[test]
    fn test_apply_crop() {
        let img = create_test_image(100, 100, [255, 0, 0, 255]);
        let settings = CropSettings {
            aspect_ratio: Some(2.0), // 2:1 ratio
            ..Default::default()
        };
        let res = apply_crop_rotate(&img, &settings);

        assert_eq!(res.width(), 100);
        assert_eq!(res.height(), 50); // Should be cropped to height 50
    }

    #[test]
    fn test_apply_crop_rect() {
        let img = create_test_image(100, 100, [255, 0, 0, 255]);
        let settings = CropSettings {
            rect: Some(CropRect {
                x: 0.25,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            }),
            ..Default::default()
        };
        let res = apply_crop_rotate(&img, &settings);

        assert_eq!(res.width(), 50);
        assert_eq!(res.height(), 50);
    }

    #[test]
    fn test_apply_crop_rect_out_of_bounds() {
        let img = create_test_image(100, 100, [255, 0, 0, 255]);
        let settings = CropSettings {
            rect: Some(CropRect {
                x: 0.8,
                y: 0.8,
                width: 0.5,  // Should be clamped to 0.2
                height: 0.5, // Should be clamped to 0.2
            }),
            ..Default::default()
        };
        let res = apply_crop_rotate(&img, &settings);

        assert_eq!(res.width(), 20); // 100 * 0.2
        assert_eq!(res.height(), 20);
    }

    #[test]
    fn test_apply_geometry_no_panic() {
        let img = create_test_image(50, 50, [0, 255, 0, 255]);
        let settings = GeometrySettings {
            vertical: Some(0.5),
            horizontal: Some(-0.2),
            ..Default::default()
        };
        let res = apply_geometry(&img, &settings);
        assert_eq!(res.width(), 50);
        assert_eq!(res.height(), 50);
    }

    #[test]
    fn test_flip_horizontal() {
        // Create an image where left side is red, right side is blue
        let width = 10;
        let height = 10;
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                if x < width / 2 {
                    img.put_pixel(x, y, Rgba([255, 0, 0, 255]));
                } else {
                    img.put_pixel(x, y, Rgba([0, 0, 255, 255]));
                }
            }
        }

        let settings = GeometrySettings {
            flip_horizontal: Some(true),
            ..Default::default()
        };
        let res = apply_geometry(&img, &settings);

        // Check if flipped: Left should be blue, Right should be red
        let left_px = res.get_pixel(0, 0);
        let right_px = res.get_pixel(width - 1, 0);

        assert_eq!(left_px[0], 0); // Blue component is at index 2, Red at 0
        assert_eq!(left_px[2], 255);
        assert_eq!(right_px[0], 255);
        assert_eq!(right_px[2], 0);
    }

    #[test]
    fn test_flip_vertical() {
        // Top red, Bottom blue
        let width = 10;
        let height = 10;
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                if y < height / 2 {
                    img.put_pixel(x, y, Rgba([255, 0, 0, 255]));
                } else {
                    img.put_pixel(x, y, Rgba([0, 0, 255, 255]));
                }
            }
        }

        let settings = GeometrySettings {
            flip_vertical: Some(true),
            ..Default::default()
        };
        let res = apply_geometry(&img, &settings);

        // Top should be blue, Bottom should be red
        let top_px = res.get_pixel(0, 0);
        let bottom_px = res.get_pixel(0, height - 1);

        assert_eq!(top_px[0], 0);
        assert_eq!(top_px[2], 255);
        assert_eq!(bottom_px[0], 255);
        assert_eq!(bottom_px[2], 0);
    }

    #[test]
    fn test_flip_and_geometry() {
        // If we flip AND apply geometry, it should work without panic.
        // Verifying exact pixel values with perspective + flip is hard,
        // so we check structural properties or basic color preservation.
        let img = create_test_image(20, 20, [100, 100, 100, 255]);
        let settings = GeometrySettings {
            vertical: Some(0.1),
            flip_horizontal: Some(true),
            ..Default::default()
        };
        let res = apply_geometry(&img, &settings);
        assert_eq!(res.width(), 20);
        assert_eq!(res.height(), 20);

        // Check center pixel is preserved (approx)
        let cx = 10;
        let cy = 10;
        let px = res.get_pixel(cx, cy);
        assert!(px[0] > 90 && px[0] < 110);
    }
    #[test]
    fn test_compute_histogram() {
        // R=255, G=0, B=100
        let data = vec![255, 0, 100, 255, 255, 0, 100, 255]; // 2 pixels
        let hist = compute_histogram(&data);

        assert_eq!(hist.len(), 768);
        assert_eq!(hist[255], 2); // Red bin 255
        assert_eq!(hist[256], 2); // Green bin 0
        assert_eq!(hist[512 + 100], 2); // Blue bin 100
        assert_eq!(hist[0], 0); // Red bin 0 should be 0
    }

    #[test]
    fn test_apply_denoise() {
        // Create 3x3 image with a center outlier
        let mut img = create_test_image(3, 3, [100, 100, 100, 255]);
        // Set center pixel to bright
        img.put_pixel(1, 1, Rgba([200, 100, 100, 255]));

        let settings = DenoiseSettings {
            luminance: 1.0, // Strong bilateral
            color: 0.0,
        };
        apply_denoise_in_place(&mut img, &settings);

        let center = img.get_pixel(1, 1);
        // Bilateral should preserve edge if sigma_r is small, but if sigma_r is large (luminance=1.0)
        // it should smooth it towards neighbors.
        // Neighbors are 100. Center is 200.
        // With high luminance denoise, center should drop significantly towards 100.
        // Let's assert it changed significantly
        assert!(center[0] < 195);
    }

    #[test]
    fn test_spline_identity() {
        // Curve points: (0,0), (0.5, 0.5), (1,1)
        let points = vec![
            crate::CurvePoint { x: 0.0, y: 0.0 },
            crate::CurvePoint { x: 0.5, y: 0.5 },
            crate::CurvePoint { x: 1.0, y: 1.0 },
        ];
        let lut = generate_curve_lut(&points);
        assert_eq!(lut.len(), 256);
        // Check few points. Index 128 is ~0.5.
        // 128 / 255 = 0.5019...
        assert!((lut[0] - 0.0).abs() < 1e-5);
        assert!((lut[255] - 1.0).abs() < 1e-5);
        assert!((lut[128] - (128.0 / 255.0)).abs() < 1e-5);
    }

    #[test]
    fn test_spline_nonlinear() {
        // Curve that boosts shadows: (0,0), (0.25, 0.5), (1,1)
        let points = vec![
            crate::CurvePoint { x: 0.0, y: 0.0 },
            crate::CurvePoint { x: 0.25, y: 0.5 },
            crate::CurvePoint { x: 1.0, y: 1.0 },
        ];
        let lut = generate_curve_lut(&points);
        // At 0.25 (index ~64), value should be ~0.5
        let idx = (0.25 * 255.0) as usize;
        assert!(lut[idx] > 0.45 && lut[idx] < 0.55);
    }

    #[test]
    fn test_apply_curves() {
        let mut img = create_test_image(10, 10, [64, 64, 64, 255]);
        // Master curve that darkens: (0,0), (1, 0.5)
        let settings = CurvesSettings {
            intensity: 1.0,
            master: Some(ChannelCurve {
                points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.5 }],
            }),
            ..Default::default()
        };
        curve_tables(&settings).apply(&mut img);
        let px = img.get_pixel(0, 0);
        // 64 -> ~32
        assert!(px[0] < 40);
        assert!(px[1] < 40);
        assert!(px[2] < 40);
    }

    #[test]
    fn test_apply_curves_intensity() {
        let mut img = create_test_image(1, 1, [100, 100, 100, 255]);
        // Curve that would map 100 to ~200
        let settings = CurvesSettings {
            intensity: 0.5,
            master: Some(ChannelCurve {
                points: vec![
                    CurvePoint { x: 0.0, y: 0.0 },
                    CurvePoint { x: 1.0, y: 1.0 },
                    CurvePoint { x: 0.392, y: 0.784 }, // 100/255 -> 200/255 approx
                ],
            }),
            ..Default::default()
        };
        curve_tables(&settings).apply(&mut img);
        let px = img.get_pixel(0, 0);
        // Original: 100, Full curve: 200. Intensity 0.5 -> 150.
        assert!(px[0] > 140 && px[0] < 160);
    }

    #[test]
    fn test_rgb_hsl_conversion() {
        let rgb = [1.0, 0.0, 0.0]; // Red
        let hsl = rgb_to_hsl(rgb);
        assert!((hsl[0] - 0.0).abs() < 1e-5);
        assert!((hsl[1] - 1.0).abs() < 1e-5);
        assert!((hsl[2] - 0.5).abs() < 1e-5);

        let rgb_back = hsl_to_rgb(hsl);
        assert!((rgb_back[0] - 1.0).abs() < 1e-5);
        assert!((rgb_back[1] - 0.0).abs() < 1e-5);
        assert!((rgb_back[2] - 0.0).abs() < 1e-5);
    }

    fn saturated(color: [u8; 3], saturation: f32, vibrance: f32) -> [u8; 3] {
        let [r, g, b] = color;
        let mut img = RgbaImage::from_pixel(3, 2, Rgba([r, g, b, 77]));
        let settings = ColorSettings {
            saturation: Some(saturation),
            vibrance: Some(vibrance),
            ..Default::default()
        };
        apply_saturation_in_place(&mut img, &settings);
        let [r, g, b, alpha] = img.get_pixel(2, 1).0;
        assert_eq!(alpha, 77);
        [r, g, b]
    }

    #[test]
    fn saturation_keeps_grays_and_brightness() {
        for level in 0..=255 {
            assert_eq!(saturated([level; 3], 1.0, 1.0), [level; 3]);
            assert_eq!(saturated([level, 90, 200], 0.0, 0.0), [level, 90, 200]);
        }
        let [r, g, b] = saturated([200, 100, 50], -1.0, 0.0);
        assert_eq!([r, g, b], [118; 3]);
        // Twice the distance from the gray of 117.7.
        assert_eq!(saturated([150, 110, 100], 1.0, 0.0), [182, 102, 82]);
    }

    #[test]
    fn vibrance_changes_pale_colors_more() {
        let spread = |[r, _, b]: [u8; 3]| r as f32 - b as f32;
        let gain = |color| spread(saturated(color, 0.0, 0.5)) / spread(color);
        let (pale, strong) = (gain([130, 120, 110]), gain([220, 90, 20]));
        assert!(pale > 1.4, "{pale}");
        assert!(strong < 1.15, "{strong}");
        assert!(spread(saturated([130, 120, 110], 0.0, -0.5)) < 12.0);
    }

    #[test]
    fn test_apply_hsl_red_saturation() {
        let mut img = create_test_image(1, 1, [255, 0, 0, 255]); // Pure Red
        let mut settings = HslSettings::default();
        settings.red.saturation = 0.5; // Boost saturation (even though already 1.0, test rounding/clamping)

        // Let's test desaturation instead to be sure
        settings.red.saturation = -1.0;
        apply_hsl_in_place(&mut img, &settings);
        let px = img.get_pixel(0, 0);
        // Red is at hue 0. Should be gray now.
        assert!(px[0] == px[1] && px[1] == px[2]);
        assert!(px[0] > 120 && px[0] < 130); // 0.5 luminance -> ~127
    }

    #[test]
    fn test_apply_hsl_green_luminance() {
        let mut img = create_test_image(1, 1, [0, 255, 0, 255]); // Pure Green
        let mut settings = HslSettings::default();
        settings.green.luminance = -0.5; // Darken
        apply_hsl_in_place(&mut img, &settings);
        let px = img.get_pixel(0, 0);
        // Should be darker green
        assert!(px[1] < 200);
        assert!(px[0] == 0);
        assert!(px[2] == 0);
    }
    #[test]
    fn test_apply_split_toning() {
        let mut img = create_test_image(1, 1, [128, 128, 128, 255]); // Mid gray
        let settings = SplitToningSettings {
            shadow_hue: 200.0, // Teal
            shadow_sat: 0.5,
            highlight_hue: 30.0, // Orange
            highlight_sat: 0.5,
            balance: 0.0,
        };
        apply_split_toning_in_place(&mut img, &settings);
        let px = img.get_pixel(0, 0);

        // Mid gray should be affected by both (or neutral if masks are 0 at midpoint,
        // but our masks overlap mid).
        // Let's just verify it changed.
        assert!(px[0] != 128 || px[1] != 128 || px[2] != 128);
    }

    #[test]
    fn test_apply_vignette() {
        // Create white image
        let width = 100;
        let height = 100;
        let mut img = create_test_image(width, height, [255, 255, 255, 255]);

        let settings = VignetteSettings {
            amount: -1.0, // Full darkness
            midpoint: 0.5,
            roundness: 0.0, // Oval
            feather: 0.5,
        };

        apply_vignette_in_place(&mut img, &settings, 0, 0, width, height);

        let center = img.get_pixel(width / 2, height / 2);
        let corner = img.get_pixel(0, 0);

        // Center should be largely unaffected (white)
        assert!(center[0] > 240);

        // Corner should be significantly darkened
        assert!(corner[0] < 100);

        // Verify output is grayish (keeps saturation balance on white image)
        assert_eq!(corner[0], corner[1]);
        assert_eq!(corner[1], corner[2]);
    }
    #[test]
    fn test_apply_sharpen() {
        // Create a blurry image or just an edge.
        // Let's create a step function (edge).
        let width = 10;
        let height = 10;
        let mut img = create_test_image(width, height, [100, 100, 100, 255]);
        // Right half bright
        for y in 0..height {
            for x in width / 2..width {
                img.put_pixel(x, y, Rgba([200, 200, 200, 255]));
            }
        }

        let settings = SharpenSettings {
            amount: 1.0,
            radius: 1.0,
            threshold: 0.0,
            masking: 0.0,
        };

        // Sharpening should increase contrast at the edge.
        // The pixel just to the left of the edge (x=4) should get darker (100 -> <100)
        // The pixel just to the right of the edge (x=5) should get brighter (200 -> >200)

        // Before: x=4 is 100. x=5 is 200.
        apply_sharpen_in_place(&mut img, &settings);

        let p_left = img.get_pixel(4, 5);
        let p_right = img.get_pixel(5, 5);

        assert!(p_left[0] < 100);
        assert!(p_right[0] > 200);
    }

    #[test]
    fn test_apply_lens_distortion() {
        let width = 100;
        let height = 100;
        let mut img = create_test_image(width, height, [255, 255, 255, 255]);

        // Draw a straight line at x=50 (width 3: 49, 50, 51)
        for y in 0..height {
            img.put_pixel(49, y, Rgba([0, 0, 0, 255]));
            img.put_pixel(50, y, Rgba([0, 0, 0, 255]));
            img.put_pixel(51, y, Rgba([0, 0, 0, 255]));
        }

        let settings = LensDistortionSettings { k1: 0.5, k2: 0.0 };

        let res = apply_lens_distortion(&img, &settings);

        // Center should stay at 50 (cx=0.5 -> x=50).
        let center_px = res.get_pixel(50, 50);
        assert_eq!(center_px[0], 0); // Should be black

        // Point not at center (x=25) should look different (shifted).
        // Vertical line at x=25.
        let mut img_vert = create_test_image(width, height, [255, 255, 255, 255]);
        for y in 0..height {
            img_vert.put_pixel(25, y, Rgba([0, 0, 0, 255]));
        }

        let res_vert = apply_lens_distortion(&img_vert, &settings);

        // At center y=50, the line shifts inwards?
        // u=0.25 maps to src_u=0.242.
        // So Res(25) looks at Src(24). Src(24) is white.
        // Src(25) is black.
        // So Res(25) is white.
        // The black line effectively moved to x=26 (where src_u maps to 0.25).
        assert!(res_vert.get_pixel(25, 50)[0] > 100); // Moved away
    }
    #[test]
    fn test_apply_clarity() {
        // Clarity boosts local contrast.
        // Similar to sharpen but large radius.
        let width = 20;
        let height = 20;
        let mut img = create_test_image(width, height, [100, 100, 100, 255]);
        // Center bright spot
        for y in 5..15 {
            for x in 5..15 {
                img.put_pixel(x, y, Rgba([150, 150, 150, 255]));
            }
        }

        let settings = ClaritySettings { amount: 0.5 };
        let radius = Radii::new(img.width(), img.height()).clarity;
        apply_local_contrast::<false>(&mut img, settings.amount, radius);

        // Center pixel (10,10) is 150. Surround is 100.
        // Blur will average them (e.g. 125).
        // Difference = 150 - 125 = +25.
        // New = 150 + 25*0.5 = 162.5.
        // So center should get brighter.
        let center = img.get_pixel(10, 10);
        assert!(center[0] > 150);

        // Verify it doesn't effect uniform area much?
        // Fast box blur might have edge effects but internal uniform area should be close to uniform blur = pixel.
        // so diff = 0.
        // But our test image is small, so radius might cover everything.
    }

    #[test]
    fn test_apply_dehaze() {
        // Create an image with haze (elevated dark channel)
        // e.g. RGB(200, 200, 210) - kinda whitish/grayish
        let mut img = create_test_image(1, 1, [200, 200, 210, 255]);

        let settings = DehazeSettings { amount: 0.5 };
        apply_dehaze_in_place(&mut img, &settings);

        let px = img.get_pixel(0, 0);

        // Dark channel of [200, 200, 210] is 200 (approx 0.78).
        // Transm = 1.0 - 0.5 * 0.78 = 0.61.
        // Recover: (0.78 - 1.0) / 0.61 + 1.0 = -0.22 / 0.61 + 1.0 = -0.36 + 1.0 = 0.64 -> 163.
        // So values should drop (contrast stretching downward).
        assert!(px[0] < 200);
        assert!(px[1] < 200);
        assert!(px[2] < 210);
    }

    fn gradient(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        (x * 7 % 256) as u8,
                        (y * 5 % 256) as u8,
                        ((x + y) % 256) as u8,
                        255,
                    ]
                })
            })
            .collect()
    }

    #[test]
    fn tiled_render_without_adjustments_is_lossless() {
        let data = gradient(700, 530);
        let (out, w, h) =
            final_render_tiled(&data, 700, 530, &QuickFixAdjustments::default(), None).unwrap();
        assert_eq!((w, h), (700, 530));
        assert!(out == data);
    }

    #[test]
    fn tiled_render_matches_the_preview() {
        let data = gradient(700, 530);
        let adjustments = QuickFixAdjustments {
            crop: Some(CropSettings {
                aspect_ratio: Some(1.0),
                ..Default::default()
            }),
            exposure: Some(ExposureSettings {
                exposure: Some(0.4),
                contrast: Some(1.1),
                ..Default::default()
            }),
            grain: Some(GrainSettings {
                amount: 0.3,
                size: "medium".into(),
                seed: Some(7),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (tiled, w, h) = final_render_tiled(&data, 700, 530, &adjustments, None).unwrap();
        let (preview, pw, ph, _) =
            process_frame_internal(&data.clone(), 700, 530, &adjustments, None).unwrap();
        assert_eq!((w, h), (530, 530));
        assert_eq!((w, h), (pw, ph));
        assert!(tiled == preview);
    }

    #[test]
    fn tiled_neighbourhood_effects_have_no_seams() {
        let data = gradient(700, 530);
        let adjustments = QuickFixAdjustments {
            clarity: Some(ClaritySettings { amount: 0.6 }),
            sharpen: Some(SharpenSettings {
                amount: 0.5,
                radius: 1.5,
                threshold: 0.0,
                masking: 0.0,
            }),
            ..Default::default()
        };
        let (tiled, _, _) = final_render_tiled(&data, 700, 530, &adjustments, None).unwrap();
        let (preview, _, _, _) =
            process_frame_internal(&data.clone(), 700, 530, &adjustments, None).unwrap();
        let worst = tiled
            .iter()
            .zip(&preview)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(worst <= Some(1), "{worst:?}");
    }

    #[test]
    fn tiled_flip_keeps_pixels_aligned() {
        let data = gradient(600, 40);
        let adjustments = QuickFixAdjustments {
            geometry: Some(GeometrySettings {
                flip_horizontal: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out, _, _) = final_render_tiled(&data, 600, 40, &adjustments, None).unwrap();
        for x in 0..600usize {
            let mirrored = 599 - x;
            assert!(
                (out[x * 4] as i32 - data[mirrored * 4] as i32).abs() <= 1,
                "x={x}"
            );
        }
    }

    #[test]
    fn crop_region_supports_ratio_and_rect() {
        let ratio = CropSettings {
            aspect_ratio: Some(1.0),
            ..Default::default()
        };
        assert_eq!(crop_region(300, 200, &ratio), (50, 0, 200, 200));
        assert_eq!(crop_region(200, 300, &ratio), (0, 50, 200, 200));
        let rect = CropSettings {
            rect: Some(CropRect {
                x: 0.5,
                y: 0.25,
                width: 0.9,
                height: 0.5,
            }),
            ..Default::default()
        };
        assert_eq!(crop_region(100, 100, &rect), (50, 25, 50, 50));
        assert_eq!(
            crop_region(100, 80, &CropSettings::default()),
            (0, 0, 100, 80)
        );
    }

    #[test]
    fn crop_accepts_both_spellings_of_aspect_ratio() {
        for json in [r#"{"aspect_ratio":1.5}"#, r#"{"aspectRatio":1.5}"#] {
            let crop: CropSettings = serde_json::from_str(json).unwrap();
            assert_eq!(crop.aspect_ratio, Some(1.5));
        }
    }

    #[test]
    fn tiled_geometry_matches_the_preview() {
        let data = gradient(300, 200);
        let adjustments = QuickFixAdjustments {
            crop: Some(CropSettings {
                rotation: Some(3.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (tiled, _, _) = final_render_tiled(&data, 300, 200, &adjustments, None).unwrap();
        let (preview, _, _, _) =
            process_frame_internal(&data.clone(), 300, 200, &adjustments, None).unwrap();
        let center = (100 * 300 + 150) * 4;
        for i in center..center + 40 {
            assert!(tiled[i].abs_diff(preview[i]) <= 1);
        }
    }

    #[test]
    fn tiled_half_turn_rotates() {
        let data = gradient(60, 40);
        let adjustments = QuickFixAdjustments {
            crop: Some(CropSettings {
                rotation: Some(180.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out, _, _) = final_render_tiled(&data, 60, 40, &adjustments, None).unwrap();
        let last = data.len() - 4;
        assert!(out[0].abs_diff(data[last]) <= 1 && out[1].abs_diff(data[last + 1]) <= 1);
    }

    /// The plain 5x5 formula the optimised filter must match.
    fn denoise_reference(img: &mut RgbaImage, settings: &DenoiseSettings) {
        if settings.luminance <= 0.0 && settings.color <= 0.0 {
            return;
        }

        let (width, height) = img.dimensions();
        let source = img.clone(); // Need source for reading neighbors

        for y in 0..height {
            for x in 0..width {
                let cx = x as i32;
                let cy = y as i32;

                let center_px = source.get_pixel(x, y);
                let center_rgb = [
                    center_px[0] as f32,
                    center_px[1] as f32,
                    center_px[2] as f32,
                ];
                let center_yuv = rgb_to_yuv(center_rgb);

                let mut final_y = 0.0;
                let mut weight_y = 0.0;

                let mut final_u = 0.0;
                let mut final_v = 0.0;
                let mut weight_c = 0.0;

                // Kernel size 5x5 (radius 2)
                let radius = 2;
                // Sigma parameters (approximate shader logic)
                let sigma_s = 2.0;
                let sigma_r = 0.4 * settings.luminance.max(0.001) * 255.0; // Scale to 0..255 range

                for j in -radius..=radius {
                    for i in -radius..=radius {
                        let nx = cx + i;
                        let ny = cy + j;

                        // Clamped lookup
                        let px = if nx >= 0 && nx < width as i32 && ny >= 0 && ny < height as i32 {
                            source.get_pixel(nx as u32, ny as u32)
                        } else {
                            // Clamp to edge
                            let cnx = nx.max(0).min(width as i32 - 1);
                            let cny = ny.max(0).min(height as i32 - 1);
                            source.get_pixel(cnx as u32, cny as u32)
                        };

                        let rgb = [px[0] as f32, px[1] as f32, px[2] as f32];
                        let yuv = rgb_to_yuv(rgb);

                        let dist_sq = (i * i + j * j) as f32;
                        let w_spatial = (-(dist_sq) / (2.0 * sigma_s * sigma_s)).exp();

                        // Luminance: Bilateral
                        if settings.luminance > 0.0 {
                            let diff = (yuv[0] - center_yuv[0]).abs();
                            let w_range = (-(diff * diff) / (2.0 * sigma_r * sigma_r)).exp();
                            let w = w_spatial * w_range;
                            final_y += yuv[0] * w;
                            weight_y += w;
                        }

                        // Color: Spatial only
                        if settings.color > 0.0 {
                            final_u += yuv[1] * w_spatial;
                            final_v += yuv[2] * w_spatial;
                            weight_c += w_spatial;
                        }
                    }
                }

                let out_y = if settings.luminance > 0.0 && weight_y > 0.0 {
                    final_y / weight_y
                } else {
                    center_yuv[0]
                };

                let out_u = if settings.color > 0.0 && weight_c > 0.0 {
                    final_u / weight_c
                } else {
                    center_yuv[1]
                };

                let out_v = if settings.color > 0.0 && weight_c > 0.0 {
                    final_v / weight_c
                } else {
                    center_yuv[2]
                };

                let out_rgb = yuv_to_rgb([out_y, out_u, out_v]);
                let res_px = Rgba([
                    clamp_u8(out_rgb[0]),
                    clamp_u8(out_rgb[1]),
                    clamp_u8(out_rgb[2]),
                    center_px[3],
                ]);
                img.put_pixel(x, y, res_px);
            }
        }
    }

    #[test]
    fn test_denoise_matches_the_plain_formula() {
        let img = RgbaImage::from_fn(37, 23, |x, y| {
            let noise = ((x * 7919 + y * 104729) % 61) as u8;
            let edge = if x > 18 { 120 } else { 20 };
            Rgba([edge + noise, 60 + noise / 2, 200 - noise, 200])
        });
        for (luminance, color) in [(0.4, 0.4), (0.05, 0.0), (0.0, 0.7), (1.0, 1.0)] {
            let settings = DenoiseSettings { luminance, color };
            let mut expected = img.clone();
            denoise_reference(&mut expected, &settings);
            let mut actual = img.clone();
            apply_denoise_in_place(&mut actual, &settings);
            for (a, e) in actual.as_raw().iter().zip(expected.as_raw()) {
                assert!(a.abs_diff(*e) <= 1, "{a} vs {e} at {luminance}/{color}");
            }
        }
    }

    #[test]
    fn box_mean_rounds_down_like_an_integer_division() {
        for count in [17usize, 45, 111, 201] {
            let mean = BoxMean::new(count);
            for sum in 0..=255 * count as u32 {
                assert_eq!(mean.of(sum as u16) as u32, sum / count as u32);
            }
        }
    }

    #[test]
    fn sharpen_uses_the_same_blur_as_the_image_crate() {
        let source = RgbaImage::from_raw(97, 61, gradient(97, 61)).unwrap();
        for radius in [0.1, 0.5, 1.0, 1.3, 2.7, 40.0] {
            let blurred = image::imageops::blur(&source, radius);
            // With this amount the result is the photo minus its blur.
            let mut sharpened = source.clone();
            let settings = SharpenSettings {
                amount: 1.0,
                radius,
                threshold: 0.0,
                masking: 0.0,
            };
            apply_sharpen_in_place(&mut sharpened, &settings);
            for ((new, old), blur) in sharpened.iter().zip(source.iter()).zip(blurred.iter()) {
                let expected = (2 * *old as i32 - *blur as i32).clamp(0, 255);
                assert!((*new as i32 - expected).abs() <= 1);
            }
        }
    }

    #[test]
    fn grain_depends_on_the_seed_only() {
        let first = unit_noise(1);
        let other = unit_noise(2);
        assert_ne!(first, other);
        assert_eq!(first, unit_noise(1));
    }

    #[test]
    fn kept_steps_do_not_change_the_result() {
        let (first, mut second) = (gradient(90, 60), gradient(90, 60));
        second[1000] ^= 1;
        let mut pipeline = PreviewPipeline::default();
        for json in [
            r#"{"crop":{"rotation":4.0},"exposure":{"exposure":0.3}}"#,
            r#"{"crop":{"rotation":4.0},"exposure":{"exposure":0.6}}"#,
            r#"{"crop":{"rotation":4.0},"denoise":{"luminance":0.5,"color":0.2}}"#,
            r#"{"denoise":{"luminance":0.5,"color":0.2}}"#,
            r#"{"denoise":{"luminance":0.4,"color":0.2},"grain":{"amount":0.2,"size":"fine"}}"#,
            r#"{"crop":{"rotation":5.0},"geometry":{"vertical":0.2}}"#,
            r#"{"exposure":{"exposure":0.6}}"#,
            r#"{"crop":{"rotation":4.0},"exposure":{"exposure":0.3}}"#,
        ] {
            let adjustments: QuickFixAdjustments = serde_json::from_str(json).unwrap();
            for data in [&first, &second, &first] {
                let kept = pipeline.process(data, 90, 60, &adjustments, None).unwrap();
                let plain = process_frame_internal(data, 90, 60, &adjustments, None).unwrap();
                assert_eq!(kept, plain, "{json}");
            }
            assert!(pipeline.kept.len() <= PreviewPipeline::KEPT_IMAGES);
        }
    }

    /// Repairs, an image as a mask, and layers of all kinds on a turned and cropped photo.
    const EVERYTHING: &str = r#"{
        "crop":{"rotation":4.0,"rect":{"x":0.1,"y":0.1,"width":0.7,"height":0.75}},
        "geometry":{"horizontal":0.1,"flipHorizontal":true},
        "distortion":{"k1":0.05,"k2":0.0},
        "exposure":{"exposure":0.2},
        "retouch":[
            {"type":"heal","strokes":[{"points":[0.4,0.4,0.5,0.45],"radius":0.03}],"offset":[0.2,0.1]},
            {"type":"patch","image":"patch","rect":[0.6,0.5,0.1,0.2]}],
        "layers":[
            {"adjustments":{"exposure":{"exposure":-0.8},"clarity":{"amount":0.4}},
             "mask":[{"type":"linear","from":[0.5,0.2],"to":[0.5,0.7]},
                     {"type":"luma","min":0.2,"max":0.9,"feather":0.1,"op":"intersect"}]},
            {"opacity":0.6,"adjustments":{"color":{"saturation":0.5},"sharpen":{"amount":0.5,"radius":1.5,"threshold":0}},
             "mask":[{"type":"image","image":"subject"},
                     {"type":"brush","strokes":[{"points":[0.3,0.3,0.7,0.6],"radius":0.05,"hardness":0.5}],"op":"subtract"}]},
            {"adjustments":{"color":{"temperature":0.4}},
             "mask":[{"type":"radial","center":[0.5,0.5],"radius":[0.2,0.1],"angle":30,"feather":0.6,"invert":true}]}]
    }"#;

    fn named_images() -> Images {
        let patch = RgbaImage::from_pixel(30, 40, Rgba([200, 40, 90, 200]));
        let subject = RgbaImage::from_fn(70, 53, |x, y| {
            Rgba([if x > 20 && y > 20 { 255 } else { 0 }, 0, 0, 255])
        });
        [("patch", patch), ("subject", subject)]
            .map(|(name, image)| (name.to_string(), Arc::new(image)))
            .into()
    }

    #[test]
    fn a_turned_photo_without_a_frame_has_the_same_corners_in_preview_and_export() {
        let (width, height) = (90, 60);
        let data = gradient(width, height);
        for json in [
            r#"{"crop":{"rotation":4.0}}"#,
            r#"{"crop":{"rotation":-12.5}}"#,
            r#"{"crop":{"rotation":4.0,"aspect_ratio":1.0}}"#,
            r#"{"crop":{"rotation":8.0,"rect":{"x":0.0,"y":0.0,"width":0.5,"height":0.5}}}"#,
        ] {
            let adjustments: QuickFixAdjustments = serde_json::from_str(json).unwrap();
            let (export, w, h) =
                final_render_tiled(&data, width, height, &adjustments, None).unwrap();
            let (preview, pw, ph, _) =
                process_frame_internal(&data, width, height, &adjustments, None).unwrap();
            assert_eq!((w, h), (pw, ph), "{json}");
            let empty = |frame: &[u8]| frame.chunks_exact(4).filter(|p| p[3] == 0).count();
            assert!(empty(&export) > 0, "{json}");
            // A pixel on the edge can be on either side of it by rounding.
            let different = export
                .chunks_exact(4)
                .zip(preview.chunks_exact(4))
                .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 1))
                .count();
            assert!(different <= 2, "{json}: {different} pixels");
        }
    }

    #[test]
    fn layers_and_repairs_look_the_same_in_preview_and_export() {
        let (width, height) = (700, 530);
        // The export samples a photo once and the preview once per step, which only gives
        // the same result without fine details.
        let data: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .flat_map(|(x, y)| [(x / 4) as u8, (y / 3) as u8, 60 + ((x + y) / 10) as u8, 255])
            .collect();
        let adjustments: QuickFixAdjustments = serde_json::from_str(EVERYTHING).unwrap();
        assert_eq!(adjustments.image_names(), ["patch", "subject"]);
        let images = named_images();
        let (tiled, w, h) =
            final_render_with_images(&data, width, height, &adjustments, None, &images).unwrap();
        let mut pipeline = PreviewPipeline::default();
        for (name, image) in &images {
            pipeline.set_image(name, image.as_ref().clone());
        }
        let (preview, pw, ph, _) = pipeline
            .process(&data, width, height, &adjustments, None)
            .unwrap();
        assert_eq!((w, h), (pw, ph));
        // Single pixels differ at the hard edges of the patch and the image.
        let different = tiled
            .iter()
            .zip(&preview)
            .filter(|(a, b)| a.abs_diff(**b) > 4);
        let share = different.count() as f32 / tiled.len() as f32;
        assert!(share < 0.004, "{share}");
    }

    #[test]
    fn kept_masks_do_not_change_the_result() {
        let data = gradient(120, 90);
        let mut pipeline = PreviewPipeline::default();
        let json = |exposure: f32, y: f32, saturation: f32| {
            format!(
                r#"{{"exposure":{{"exposure":{exposure}}},"layers":[
                {{"adjustments":{{"color":{{"saturation":{saturation}}}}},
                  "mask":[{{"type":"luma","min":0.3,"max":1}},
                          {{"op":"subtract","type":"radial","center":[0.5,{y}],"radius":[0.2,0.2]}}]}}]}}"#
            )
        };
        for (exposure, y, saturation) in [
            (0.0, 0.5, 0.5),
            (0.4, 0.5, 0.5),
            (0.4, 0.2, 0.5),
            (0.4, 0.2, -1.0),
            (0.0, 0.5, 0.5),
        ] {
            let adjustments = serde_json::from_str(&json(exposure, y, saturation)).unwrap();
            let kept = pipeline
                .process(&data, 120, 90, &adjustments, None)
                .unwrap();
            let plain = process_frame_internal(&data, 120, 90, &adjustments, None).unwrap();
            assert_eq!(kept, plain);
        }
        assert_eq!(pipeline.masks.len(), 2);
    }

    #[test]
    fn a_full_layer_is_like_an_adjustment_of_the_photo() {
        let data = gradient(90, 60);
        let render = |json: &str| {
            let adjustments = serde_json::from_str(json).unwrap();
            process_frame_internal(&data, 90, 60, &adjustments, None)
                .unwrap()
                .0
        };
        let effect = r#"{"exposure":{"exposure":0.5},"hsl":{"red":{"hue":0.2,"saturation":0.3,"luminance":0.1}}}"#;
        let layer = |rest: &str| {
            render(&format!(
                r#"{{"layers":[{{"adjustments":{effect}{rest}}}]}}"#
            ))
        };
        assert_eq!(layer(""), render(effect));
        assert_eq!(layer(r#","enabled":false"#), data);
        assert_eq!(layer(r#","opacity":0"#), data);
        assert_eq!(
            layer(r#","mask":[{"type":"image","image":"missing"}]"#),
            data
        );
    }

    #[test]
    fn the_mask_of_a_layer_has_the_size_of_the_cropped_photo() {
        let data = gradient(100, 80);
        let adjustments: QuickFixAdjustments = serde_json::from_str(
            r#"{"crop":{"rect":{"x":0.5,"y":0,"width":0.5,"height":1}},
                "layers":[{"mask":[{"type":"linear","from":[0.749,0],"to":[0.751,0]}]}]}"#,
        )
        .unwrap();
        let mut pipeline = PreviewPipeline::default();
        let (mask, w, h) = pipeline
            .layer_mask(&data, 100, 80, &adjustments, 0)
            .unwrap();
        assert_eq!((w, h, mask[10], mask[40]), (50, 80, 255, 0));
        assert!(pipeline
            .layer_mask(&data, 100, 80, &adjustments, 1)
            .is_err());
    }

    #[test]
    fn hsl_conversion_survives_a_round_trip() {
        for r in (0..=255u32).step_by(15) {
            for g in (0..=255u32).step_by(15) {
                for b in (0..=255u32).step_by(15) {
                    let rgb = [r, g, b].map(|value| value as f32 / 255.0);
                    let back = hsl_to_rgb(rgb_to_hsl(rgb));
                    for c in 0..3 {
                        assert!((rgb[c] - back[c]).abs() < 1e-3, "{rgb:?} {back:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn blocks_do_not_depend_on_the_width_and_keep_alpha() {
        let settings: QuickFixAdjustments = serde_json::from_str(
            r#"{"color":{"saturation":0.3,"vibrance":-0.4},"hsl":{"red":{"hue":0.5,"saturation":0.4,"luminance":0.1},"blue":{"hue":-1.0,"saturation":-0.5,"luminance":0.2}},
                "splitToning":{"shadowHue":220,"shadowSat":0.4,"highlightHue":40,"highlightSat":0.3,"balance":0.1},
                "dehaze":{"amount":0.5}}"#,
        )
        .unwrap();
        let pixels: Vec<u8> = (0..19u32)
            .flat_map(|i| [i * 13 % 256, i * 47 % 256, i * 91 % 256, i * 14 % 256])
            .map(|value| value as u8)
            .collect();
        let (row, ..) = process_frame_internal(&pixels, 19, 1, &settings, None).unwrap();
        let (column, ..) = process_frame_internal(&pixels, 1, 19, &settings, None).unwrap();
        assert_eq!(row, column);
        for (old, new) in pixels.as_chunks::<4>().0.iter().zip(row.as_chunks::<4>().0) {
            assert_eq!(old[3], new[3]);
        }
    }

    #[test]
    fn clarity_and_sharpen_keep_alpha() {
        let settings: QuickFixAdjustments = serde_json::from_str(
            r#"{"clarity":{"amount":0.7},"sharpen":{"amount":0.8,"radius":1.5,"threshold":0.0}}"#,
        )
        .unwrap();
        let mut pixels = gradient(40, 30);
        for (i, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[3] = (i % 256) as u8;
        }
        let (result, ..) = process_frame_internal(&pixels, 40, 30, &settings, None).unwrap();
        for (old, new) in pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(result.as_chunks::<4>().0)
        {
            assert_eq!(old[3], new[3]);
        }
    }
}
