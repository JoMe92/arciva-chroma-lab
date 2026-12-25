//! Masks: which parts of a photo a layer changes, and how much.
//!
//! All positions are fractions of the width and height of the photo before geometry and
//! crop, and all lengths are fractions of its long edge. So a mask stays on its subject
//! when the photo is cropped or straightened, and fits every size of the photo.

use crate::geometry::SourceMap;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Long edge of drawn masks. It does not depend on the size of the photo, so that a
/// preview and an export have the same edges.
const DRAWN_EDGE: u32 = 2048;

fn one() -> f32 {
    1.0
}

/// How a part changes the mask of the parts before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum MaskOp {
    #[default]
    Add,
    Subtract,
    Intersect,
}

/// A line drawn with a round brush.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Stroke {
    /// `x, y, x, y, …`
    pub points: Vec<f32>,
    /// Radius of the brush.
    pub radius: f32,
    /// From 0, soft from the center on, to 1, a sharp edge.
    #[serde(default)]
    pub hardness: f32,
    #[serde(default = "one")]
    pub opacity: f32,
    /// Takes away what earlier strokes painted.
    #[serde(default)]
    pub erase: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum MaskShape {
    /// Everything before `from`, nothing after `to`.
    Linear {
        from: [f32; 2],
        to: [f32; 2],
    },
    /// The inside of an ellipse.
    Radial {
        center: [f32; 2],
        radius: [f32; 2],
        /// Degrees, clockwise.
        #[serde(default)]
        angle: f32,
        /// Share of the radius over which the mask fades out.
        #[serde(default)]
        feather: f32,
    },
    Brush {
        strokes: Vec<Stroke>,
    },
    /// The brightness of an image of the whole photo, for example of a found object.
    Image {
        image: String,
        /// Quarters of a full turn, clockwise, since the image was made.
        #[serde(default)]
        quarters: u8,
        /// Softens the edge.
        #[serde(default)]
        feather: f32,
    },
    /// Pixels by their brightness before all adjustments, from 0 to 1.
    Luma {
        min: f32,
        max: f32,
        #[serde(default)]
        feather: f32,
    },
    /// Pixels whose color before all adjustments is similar to `color`.
    Color {
        color: [f32; 3],
        tolerance: f32,
        #[serde(default)]
        feather: f32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskPart {
    #[serde(default)]
    pub op: MaskOp,
    #[serde(default)]
    pub invert: bool,
    #[serde(flatten)]
    pub shape: MaskShape,
}

/// Images that adjustments refer to by name.
pub type Images = HashMap<String, Arc<RgbaImage>>;

/// An image for [`Images`] from RGBA pixels. None if their number does not fit, or if
/// there are none.
pub fn named_image(width: u32, height: u32, rgba: Vec<u8>) -> Option<Arc<RgbaImage>> {
    if width == 0 || height == 0 {
        return None;
    }
    RgbaImage::from_raw(width, height, rgba).map(Arc::new)
}

#[inline(always)]
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 below `from`, 0 above `from + width`, with a soft change in between.
#[inline(always)]
fn fade(value: f32, from: f32, width: f32) -> f32 {
    if value <= from {
        1.0
    } else {
        smooth(1.0 - (value - from) / width.max(1e-6))
    }
}

/// A part of a frame in pixels: left, top, width and height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Stroke {
    fn pixels(&self, width: u32, height: u32) -> (Vec<[f32; 2]>, f32) {
        let points = self.points.as_chunks::<2>().0.iter();
        let points = points
            .map(|p| [p[0] * width as f32, p[1] * height as f32])
            .collect();
        (points, (self.radius * width.max(height) as f32).max(0.5))
    }
}

/// The part of a frame that strokes can touch.
pub(crate) fn touched(strokes: &[Stroke], width: u32, height: u32, margin: f32) -> Option<Region> {
    let mut low = [f32::MAX; 2];
    let mut high = [f32::MIN; 2];
    for stroke in strokes {
        let (points, radius) = stroke.pixels(width, height);
        for point in points {
            for axis in 0..2 {
                low[axis] = low[axis].min(point[axis] - radius - margin);
                high[axis] = high[axis].max(point[axis] + radius + margin);
            }
        }
    }
    let limit = |value: f32, size: u32| value.clamp(0.0, size as f32) as u32;
    let (x, y) = (limit(low[0].floor(), width), limit(low[1].floor(), height));
    let (right, bottom) = (limit(high[0].ceil(), width), limit(high[1].ceil(), height));
    (right > x && bottom > y).then(|| Region {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

/// Draws strokes over what `cover` already contains. It shows `region` of the frame.
pub(crate) fn draw(
    cover: &mut [u8],
    strokes: &[Stroke],
    (width, height): (u32, u32),
    region: Region,
) {
    for stroke in strokes {
        let Some(area) = touched(std::slice::from_ref(stroke), width, height, 1.0) else {
            continue;
        };
        let left = area.x.max(region.x);
        let top = area.y.max(region.y);
        let right = (area.x + area.width).min(region.x + region.width);
        let bottom = (area.y + area.height).min(region.y + region.height);
        if left >= right || top >= bottom {
            continue;
        }
        let (points, radius) = stroke.pixels(width, height);
        // The nearest point of the line decides, so that crossing itself does not make a
        // stroke stronger.
        let area_width = (right - left) as usize;
        let mut nearest = vec![f32::MAX; area_width * (bottom - top) as usize];
        let reach = radius + 1.0;
        for (index, &from) in points.iter().enumerate() {
            let to = match points.get(index + 1) {
                Some(&to) => to,
                None if index == 0 => from,
                None => break,
            };
            let along = [to[0] - from[0], to[1] - from[1]];
            let length = along[0] * along[0] + along[1] * along[1];
            let range = |axis: usize, low: u32, high: u32| {
                let start = (from[axis].min(to[axis]) - reach).max(low as f32) as u32;
                let end = (from[axis].max(to[axis]) + reach).ceil().max(0.0) as u32;
                (start.min(high), end.min(high))
            };
            let (x0, x1) = range(0, left, right);
            let (y0, y1) = range(1, top, bottom);
            for y in y0..y1 {
                let row = (y - top) as usize * area_width;
                let dy = y as f32 + 0.5 - from[1];
                for x in x0..x1 {
                    let dx = x as f32 + 0.5 - from[0];
                    let t = if length > 0.0 {
                        ((dx * along[0] + dy * along[1]) / length).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let (ex, ey) = (dx - t * along[0], dy - t * along[1]);
                    let value = &mut nearest[row + (x - left) as usize];
                    *value = value.min(ex * ex + ey * ey);
                }
            }
        }
        // At least one pixel wide, so that sharp edges are not jagged.
        let core = radius * stroke.hardness.clamp(0.0, 1.0);
        let soft = (radius - core).max(1.0);
        let core = (radius - soft).max(0.0);
        let opacity = stroke.opacity.clamp(0.0, 1.0);
        for y in top..bottom {
            let row = &nearest[(y - top) as usize * area_width..][..area_width];
            let start =
                (y - region.y) as usize * region.width as usize + (left - region.x) as usize;
            for (value, &distance) in cover[start..start + area_width].iter_mut().zip(row) {
                if distance >= reach * reach {
                    continue;
                }
                let paint = fade(distance.sqrt(), core, soft) * opacity;
                let old = *value as f32;
                let target = if stroke.erase { 0.0 } else { 255.0 };
                *value = (old + (target - old) * paint + 0.5) as u8;
            }
        }
    }
}

/// A gray image of the whole photo.
#[derive(Debug, Clone)]
pub(crate) struct Drawing {
    width: u32,
    height: u32,
    values: Vec<u8>,
}

impl Drawing {
    fn empty(photo_width: u32, photo_height: u32) -> Self {
        let scale = DRAWN_EDGE as f32 / photo_width.max(photo_height) as f32;
        let side = |value: u32| ((value as f32 * scale).round() as u32).max(1);
        let (width, height) = (side(photo_width), side(photo_height));
        Self {
            width,
            height,
            values: vec![0; width as usize * height as usize],
        }
    }

    fn draw(&mut self, strokes: &[Stroke]) {
        let size = (self.width, self.height);
        let region = Region {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        };
        draw(&mut self.values, strokes, size, region);
    }

    fn from_image(image: &RgbaImage, quarters: u8, feather: f32) -> Self {
        let turned = turned(image, quarters);
        let mut values: Vec<u8> = turned.pixels().map(|pixel| pixel.0[0]).collect();
        let (width, height) = turned.dimensions();
        let radius = (feather.clamp(0.0, 0.2) * width.max(height) as f32) as usize;
        if radius > 0 {
            // Two box blurs in a row look round.
            for _ in 0..2 {
                values = box_blur(&values, width as usize, height as usize, radius.div_ceil(2));
            }
        }
        Self {
            width,
            height,
            values,
        }
    }

    /// The value at a position given in fractions, from 0 to 1.
    #[inline(always)]
    fn at(&self, u: f32, v: f32) -> f32 {
        let x = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let y = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let y1 = (y0 + 1).min(self.height as usize - 1);
        let stride = self.width as usize;
        let value = |x: usize, y: usize| self.values[y * stride + x] as f32;
        let above = value(x0, y0) + (value(x1, y0) - value(x0, y0)) * fx;
        let below = value(x0, y1) + (value(x1, y1) - value(x0, y1)) * fx;
        (above + (below - above) * fy) / 255.0
    }
}

pub(crate) fn turned(image: &RgbaImage, quarters: u8) -> std::borrow::Cow<'_, RgbaImage> {
    use std::borrow::Cow;
    match quarters % 4 {
        1 => Cow::Owned(image::imageops::rotate90(image)),
        2 => Cow::Owned(image::imageops::rotate180(image)),
        3 => Cow::Owned(image::imageops::rotate270(image)),
        _ => Cow::Borrowed(image),
    }
}

/// Mean of the surrounding square. The edge values repeat outside of the image.
fn box_blur(values: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    let line = |out: &mut dyn FnMut(usize, u8), get: &dyn Fn(usize) -> u8, length: usize| {
        let at = |i: isize| get(i.clamp(0, length as isize - 1) as usize) as u32;
        let reach = radius as isize;
        let count = 2 * radius as u32 + 1;
        let mut sum: u32 = (-reach..=reach).map(at).sum();
        for i in 0..length {
            out(i, ((sum + count / 2) / count) as u8);
            let i = i as isize;
            sum = sum + at(i + reach + 1) - at(i - reach);
        }
    };
    let mut across = vec![0u8; values.len()];
    for y in 0..height {
        let row = &values[y * width..][..width];
        let target = &mut across[y * width..][..width];
        line(&mut |x, value| target[x] = value, &|x| row[x], width);
    }
    let mut result = vec![0u8; values.len()];
    for x in 0..width {
        line(
            &mut |y, value| result[y * width + x] = value,
            &|y| across[y * width + x],
            height,
        );
    }
    result
}

/// Drawn parts of masks, which take a while to make.
#[derive(Default)]
pub(crate) struct Drawings {
    kept: Vec<(MaskShape, (u32, u32), Arc<Drawing>)>,
    /// All strokes of a brush but the last one, which grows with every step of the
    /// pointer. Only one stroke is painted at a time.
    below: Option<(Vec<Stroke>, (u32, u32), Drawing)>,
}

impl Drawings {
    const KEPT: usize = 24;

    pub fn forget_images(&mut self) {
        self.kept
            .retain(|(shape, _, _)| !matches!(shape, MaskShape::Image { .. }));
    }

    /// `size` is that of the photo before geometry and crop. None for shapes that need no
    /// drawing and for images that are missing.
    fn get(
        &mut self,
        shape: &MaskShape,
        size: (u32, u32),
        images: &Images,
    ) -> Option<Arc<Drawing>> {
        let known = |(kept, kept_size, _): &(MaskShape, (u32, u32), Arc<Drawing>)| {
            kept_size == &size && kept == shape
        };
        if let Some(index) = self.kept.iter().position(known) {
            let entry = self.kept.remove(index);
            let drawing = entry.2.clone();
            self.kept.push(entry);
            return Some(drawing);
        }
        let drawing = match shape {
            MaskShape::Brush { strokes } => self.brush(strokes, size),
            MaskShape::Image {
                image,
                quarters,
                feather,
            } => {
                let image = images.get(image).filter(|image| !image.is_empty())?;
                Drawing::from_image(image, *quarters, *feather)
            }
            _ => return None,
        };
        let drawing = Arc::new(drawing);
        if self.kept.len() == Self::KEPT {
            self.kept.remove(0);
        }
        self.kept.push((shape.clone(), size, drawing.clone()));
        Some(drawing)
    }

    /// Draws strokes over the earlier ones that are kept.
    fn brush(&mut self, strokes: &[Stroke], size: (u32, u32)) -> Drawing {
        let Some((last, below)) = strokes.split_last() else {
            return Drawing::empty(size.0, size.1);
        };
        // The step before this one, when the last stroke was shorter.
        self.kept.retain(|(shape, kept_size, _)| {
            !matches!(shape, MaskShape::Brush { strokes: kept }
                if kept_size == &size && kept.len() == strokes.len() && kept.starts_with(below))
        });
        let is_ready = matches!(&self.below, Some((kept, kept_size, _))
            if kept_size == &size && kept == below);
        if !is_ready {
            self.below = Some((below.to_vec(), size, self.strokes_below(below, size)));
        }
        let mut drawing = match &self.below {
            Some((_, _, drawing)) => drawing.clone(),
            None => Drawing::empty(size.0, size.1),
        };
        drawing.draw(std::slice::from_ref(last));
        drawing
    }

    fn strokes_below(&mut self, strokes: &[Stroke], size: (u32, u32)) -> Drawing {
        let known = |(shape, kept_size, _): &(MaskShape, (u32, u32), Arc<Drawing>)| match shape {
            MaskShape::Brush { strokes: kept }
                if kept_size == &size && strokes.starts_with(kept) =>
            {
                Some(kept.len())
            }
            _ => None,
        };
        let longest = (0..self.kept.len())
            .filter_map(|index| Some((known(&self.kept[index])?, index)))
            .max();
        let (mut drawing, done) = match longest {
            Some((count, index)) => {
                let (_, _, drawing) = self.kept.remove(index);
                (Arc::unwrap_or_clone(drawing), count)
            }
            None => (Drawing::empty(size.0, size.1), 0),
        };
        drawing.draw(&strokes[done..]);
        drawing
    }
}

/// A mask that is ready to be calculated for any part of the photo.
pub(crate) struct Mask<'a> {
    parts: Vec<(&'a MaskPart, Option<Arc<Drawing>>)>,
}

impl<'a> Mask<'a> {
    pub fn new(
        parts: &'a [MaskPart],
        size: (u32, u32),
        images: &Images,
        drawings: &mut Drawings,
    ) -> Self {
        let parts = parts
            .iter()
            .map(|part| (part, drawings.get(&part.shape, size, images)))
            .collect();
        Self { parts }
    }

    /// The mask of the part of the finished frame that `img` shows, from 0 to 255.
    /// `left` and `top` are its position. `img` has no color adjustments yet.
    pub fn values(&self, img: &RgbaImage, map: &SourceMap, left: i32, top: i32) -> Vec<u8> {
        let (width, height) = (img.width() as usize, img.height() as usize);
        // Without a part that adds something first, the mask starts with the whole photo.
        let start = match self.parts.first() {
            Some((part, _)) if part.op == MaskOp::Add => 0.0,
            _ => 1.0,
        };
        let mut result = vec![0u8; width * height];
        if width == 0 {
            return result;
        }
        let needs_position = self.parts.iter().any(|(part, _)| {
            !matches!(part.shape, MaskShape::Luma { .. } | MaskShape::Color { .. })
        });
        let scale = map.long_edge_scale();
        let mut positions = vec![[0.0f32; 2]; width];
        let mut row = vec![0.0f32; width];
        let mut values = vec![0.0f32; width];
        for (y, out) in result.chunks_exact_mut(width).enumerate() {
            if needs_position {
                for (x, position) in positions.iter_mut().enumerate() {
                    *position = map.position(left + x as i32, top + y as i32);
                }
            }
            let pixels = &img.as_raw()[y * width * 4..][..width * 4];
            row.fill(start);
            for (part, drawing) in &self.parts {
                shape_values(
                    &part.shape,
                    drawing.as_deref(),
                    &positions,
                    pixels,
                    scale,
                    &mut values,
                );
                for (total, &value) in row.iter_mut().zip(&values) {
                    let value = if part.invert { 1.0 - value } else { value };
                    *total = match part.op {
                        MaskOp::Add => total.max(value),
                        MaskOp::Subtract => *total * (1.0 - value),
                        MaskOp::Intersect => *total * value,
                    };
                }
            }
            for (out, value) in out.iter_mut().zip(&row) {
                *out = (value * 255.0 + 0.5) as u8;
            }
        }
        result
    }
}

fn brightness(pixel: &[u8; 4]) -> f32 {
    (0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32) / 255.0
}

fn shape_values(
    shape: &MaskShape,
    drawing: Option<&Drawing>,
    positions: &[[f32; 2]],
    pixels: &[u8],
    scale: [f32; 2],
    out: &mut [f32],
) {
    let pixels = pixels.as_chunks::<4>().0.iter();
    match shape {
        MaskShape::Linear { from, to } => {
            let along = [(to[0] - from[0]) * scale[0], (to[1] - from[1]) * scale[1]];
            let length = (along[0] * along[0] + along[1] * along[1]).max(1e-12);
            for (out, [u, v]) in out.iter_mut().zip(positions) {
                let dx = (u - from[0]) * scale[0];
                let dy = (v - from[1]) * scale[1];
                *out = 1.0 - smooth((dx * along[0] + dy * along[1]) / length);
            }
        }
        MaskShape::Radial {
            center,
            radius,
            angle,
            feather,
        } => {
            let (sin, cos) = angle.to_radians().sin_cos();
            let feather = feather.clamp(0.0, 1.0);
            let (rx, ry) = (radius[0].max(1e-4), radius[1].max(1e-4));
            for (out, [u, v]) in out.iter_mut().zip(positions) {
                let dx = (u - center[0]) * scale[0];
                let dy = (v - center[1]) * scale[1];
                let x = (dx * cos + dy * sin) / rx;
                let y = (-dx * sin + dy * cos) / ry;
                *out = fade((x * x + y * y).sqrt(), 1.0 - feather, feather.max(0.005));
            }
        }
        MaskShape::Brush { .. } | MaskShape::Image { .. } => match drawing {
            Some(drawing) => {
                for (out, [u, v]) in out.iter_mut().zip(positions) {
                    *out = drawing.at(*u, *v);
                }
            }
            None => out.fill(0.0),
        },
        MaskShape::Luma { min, max, feather } => {
            for (out, pixel) in out.iter_mut().zip(pixels) {
                let value = brightness(pixel);
                *out = fade(value, *max, *feather) * fade(-value, -min, *feather);
            }
        }
        MaskShape::Color {
            color,
            tolerance,
            feather,
        } => {
            let wanted = color.map(|value| value * 255.0);
            let wanted_y = 0.2126 * wanted[0] + 0.7152 * wanted[1] + 0.0722 * wanted[2];
            for (out, pixel) in out.iter_mut().zip(pixels) {
                let y = brightness(pixel) * 255.0;
                let dy = (y - wanted_y) / 255.0;
                let red = ((pixel[0] as f32 - y) - (wanted[0] - wanted_y)) / 255.0;
                let blue = ((pixel[2] as f32 - y) - (wanted[2] - wanted_y)) / 255.0;
                // Shadows on a colored area belong to it, so brightness counts less.
                let distance = (red * red + blue * blue + 0.06 * dy * dy).sqrt();
                *out = fade(distance, *tolerance, *feather);
            }
        }
    }
}

/// Moves the edge of a roughly drawn mask to the edges in the photo (a guided filter).
///
/// `rgba` and `mask` have the same size. `radius` is how far an edge can move.
pub fn refine(rgba: &[u8], mask: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    // On WebAssembly, the product can exceed `usize`.
    let fits = width.checked_mul(height).is_some_and(|pixels| {
        pixels > 0 && mask.len() == pixels && Some(rgba.len()) == pixels.checked_mul(4)
    });
    if !fits || radius == 0 {
        return mask.to_vec();
    }
    // The window never needs to be larger than the photo.
    let radius = radius.min(width.max(height));
    let guide: Vec<f32> = rgba.as_chunks::<4>().0.iter().map(brightness).collect();
    let mask: Vec<f32> = mask.iter().map(|value| *value as f32 / 255.0).collect();
    let mean = |values: &[f32]| box_mean(values, width, height, radius);
    let product =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a * b).collect() };
    let guide_mean = mean(&guide);
    let mask_mean = mean(&mask);
    let both = mean(&product(&guide, &mask));
    let square = mean(&product(&guide, &guide));
    let mut slope = vec![0.0f32; guide.len()];
    let mut offset = vec![0.0f32; guide.len()];
    for i in 0..guide.len() {
        let variance = square[i] - guide_mean[i] * guide_mean[i];
        slope[i] = (both[i] - guide_mean[i] * mask_mean[i]) / (variance + 1e-3);
        offset[i] = mask_mean[i] - slope[i] * guide_mean[i];
    }
    let (slope, offset) = (mean(&slope), mean(&offset));
    let values = slope.iter().zip(&offset).zip(&guide);
    values
        .map(|((slope, offset), guide)| {
            // Without the faint veil that the filter leaves on both sides.
            let value = (slope * guide + offset - 0.1) / 0.8;
            (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        })
        .collect()
}

fn box_mean(values: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let mut across = vec![0.0f32; values.len()];
    for y in 0..height {
        let row = &values[y * width..][..width];
        let mut sum: f64 = row[..radius.min(width)].iter().map(|v| *v as f64).sum();
        for x in 0..width {
            if x + radius < width {
                sum += row[x + radius] as f64;
            }
            if x > radius {
                sum -= row[x - radius - 1] as f64;
            }
            let count = (x + radius).min(width - 1) - x.saturating_sub(radius) + 1;
            across[y * width + x] = (sum / count as f64) as f32;
        }
    }
    let mut result = vec![0.0f32; values.len()];
    let mut sums = vec![0.0f64; width];
    let row = |y: usize| &across[y * width..][..width];
    for y in 0..radius.min(height) {
        sums.iter_mut()
            .zip(row(y))
            .for_each(|(sum, v)| *sum += *v as f64);
    }
    for y in 0..height {
        if y + radius < height {
            sums.iter_mut()
                .zip(row(y + radius))
                .for_each(|(sum, v)| *sum += *v as f64);
        }
        if y > radius {
            sums.iter_mut()
                .zip(row(y - radius - 1))
                .for_each(|(sum, v)| *sum -= *v as f64);
        }
        let count = ((y + radius).min(height - 1) - y.saturating_sub(radius) + 1) as f64;
        for (out, sum) in result[y * width..][..width].iter_mut().zip(&sums) {
            *out = (*sum / count) as f32;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuickFixAdjustments;

    fn photo(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_pixel(width, height, image::Rgba([128, 128, 128, 255]))
    }

    fn mask_of(json: &str, img: &RgbaImage) -> Vec<u8> {
        let parts: Vec<MaskPart> = serde_json::from_str(json).unwrap();
        let map = SourceMap::new(img.width(), img.height(), &QuickFixAdjustments::default());
        Mask::new(
            &parts,
            img.dimensions(),
            &Images::new(),
            &mut Drawings::default(),
        )
        .values(img, &map, 0, 0)
    }

    #[test]
    fn no_parts_mean_the_whole_photo() {
        assert!(mask_of("[]", &photo(8, 8)).iter().all(|v| *v == 255));
    }

    #[test]
    fn a_linear_gradient_fades_between_its_ends() {
        let mask = mask_of(
            r#"[{"type":"linear","from":[0.25,0.5],"to":[0.75,0.5]}]"#,
            &photo(100, 10),
        );
        assert_eq!((mask[0], mask[20], mask[80]), (255, 255, 0));
        assert!((mask[50] as i32 - 126).abs() < 6, "{}", mask[50]);
    }

    #[test]
    fn a_circle_is_round_in_a_wide_photo() {
        let mask = mask_of(
            r#"[{"type":"radial","center":[0.5,0.5],"radius":[0.2,0.2]}]"#,
            &photo(100, 50),
        );
        let at = |x: usize, y: usize| mask[y * 100 + x];
        assert_eq!((at(50, 25), at(68, 25), at(73, 25)), (255, 255, 0));
        assert_eq!((at(50, 43), at(50, 47)), (255, 0));
    }

    #[test]
    fn parts_are_combined_in_their_order() {
        let circle = r#""type":"radial","center":[0.5,0.5],"radius":[0.2,0.2]"#;
        let left = r#""type":"linear","from":[0.499,0.5],"to":[0.501,0.5]"#;
        let img = photo(100, 100);
        let at = |mask: &[u8], x: usize| mask[50 * 100 + x];
        let mask = mask_of(
            &format!(r#"[{{{circle}}},{{"op":"subtract",{left}}}]"#),
            &img,
        );
        assert_eq!((at(&mask, 40), at(&mask, 60), at(&mask, 90)), (0, 255, 0));
        let mask = mask_of(
            &format!(r#"[{{{circle}}},{{"op":"intersect",{left}}}]"#),
            &img,
        );
        assert_eq!((at(&mask, 40), at(&mask, 60)), (255, 0));
        let mask = mask_of(&format!(r#"[{{"op":"subtract",{circle}}}]"#), &img);
        assert_eq!((at(&mask, 10), at(&mask, 50)), (255, 0));
        let mask = mask_of(&format!(r#"[{{"invert":true,{circle}}}]"#), &img);
        assert_eq!((at(&mask, 10), at(&mask, 50)), (255, 0));
    }

    #[test]
    fn strokes_paint_and_erase() {
        let mask = mask_of(
            r#"[{"type":"brush","strokes":[
                {"points":[0.1,0.5,0.9,0.5],"radius":0.1,"hardness":1},
                {"points":[0.5,0.5],"radius":0.1,"hardness":1,"erase":true},
                {"points":[0.2,0.1],"radius":0.05,"hardness":1,"opacity":0.5}]}]"#,
            &photo(200, 200),
        );
        let at = |x: usize, y: usize| mask[y * 200 + x];
        assert_eq!((at(40, 100), at(100, 100), at(160, 100)), (255, 0, 255));
        assert_eq!(at(40, 150), 0);
        assert!((at(40, 20) as i32 - 128).abs() <= 2);
    }

    #[test]
    fn one_more_stroke_gives_the_same_as_all_at_once() {
        let stroke = |x: f32| Stroke {
            points: vec![x, 0.2, x + 0.1, 0.8],
            radius: 0.08,
            hardness: 0.3,
            opacity: 0.7,
            erase: false,
        };
        let shape = |count: usize| MaskShape::Brush {
            strokes: (0..count).map(|i| stroke(0.2 + 0.1 * i as f32)).collect(),
        };
        let mut drawings = Drawings::default();
        for count in 1..4 {
            drawings.get(&shape(count), (300, 200), &Images::new());
        }
        let step_by_step = drawings.get(&shape(3), (300, 200), &Images::new()).unwrap();
        let at_once = Drawings::default()
            .get(&shape(3), (300, 200), &Images::new())
            .unwrap();
        assert_eq!(step_by_step.values, at_once.values);
        assert_eq!(drawings.kept.len(), 1);
    }

    #[test]
    fn a_growing_stroke_does_not_draw_the_earlier_ones_again() {
        let size = (300, 200);
        let stroke = |points: Vec<f32>| Stroke {
            points,
            radius: 0.08,
            hardness: 0.3,
            opacity: 0.7,
            erase: false,
        };
        let earlier = [
            stroke(vec![0.2, 0.2, 0.3, 0.8]),
            stroke(vec![0.6, 0.2, 0.5, 0.8]),
        ];
        let step = |points: Vec<f32>| {
            let mut strokes = earlier.to_vec();
            strokes.push(stroke(points));
            MaskShape::Brush { strokes }
        };
        let mut drawings = Drawings::default();
        drawings.get(&step(vec![0.1, 0.5]), size, &Images::new());
        // Whoever starts from this again shows it. Drawing the strokes would not.
        let (_, _, below) = drawings.below.as_mut().unwrap();
        below.values[0] = 77;
        let mut points = vec![0.1, 0.5];
        for x in 2..6 {
            points.extend([0.1 * x as f32, 0.5]);
            let drawing = drawings.get(&step(points.clone()), size, &Images::new());
            assert_eq!(drawing.unwrap().values[0], 77);
        }
        // Steps that are over are not kept.
        assert_eq!(drawings.kept.len(), 1);

        // Another photo and other strokes start anew.
        let other = drawings.get(&step(points.clone()), (200, 300), &Images::new());
        assert_eq!(other.unwrap().values[0], 0);
        let mut grown = Drawings::default();
        for end in [2, 4, points.len()] {
            grown.get(&step(points[..end].to_vec()), size, &Images::new());
        }
        let grown = grown.get(&step(points.clone()), size, &Images::new());
        let at_once = Drawings::default().get(&step(points), size, &Images::new());
        assert_eq!(grown.unwrap().values, at_once.unwrap().values);
    }

    #[test]
    fn brightness_and_color_choose_pixels() {
        let mut img = photo(3, 1);
        img.put_pixel(0, 0, image::Rgba([20, 20, 20, 255]));
        img.put_pixel(2, 0, image::Rgba([30, 60, 220, 255]));
        let mask = mask_of(
            r#"[{"type":"luma","min":0.4,"max":1.0,"feather":0.05}]"#,
            &img,
        );
        assert_eq!(mask, [0, 255, 0]);
        let mask = mask_of(
            r#"[{"type":"color","color":[0.1,0.2,0.8],"tolerance":0.15,"feather":0.05}]"#,
            &img,
        );
        assert_eq!(mask, [0, 0, 255]);
    }

    #[test]
    fn a_missing_image_masks_nothing() {
        let mask = mask_of(r#"[{"type":"image","image":"gone"}]"#, &photo(4, 4));
        assert!(mask.iter().all(|value| *value == 0));
    }

    #[test]
    fn images_follow_when_the_photo_is_turned() {
        // Left half white. Clockwise, the left edge becomes the top one.
        let half = RgbaImage::from_fn(40, 20, |x, _| {
            image::Rgba([if x < 20 { 255 } else { 0 }, 0, 0, 255])
        });
        let images = Images::from([("half".to_string(), Arc::new(half))]);
        let shape = MaskShape::Image {
            image: "half".into(),
            quarters: 1,
            feather: 0.0,
        };
        let drawing = Drawings::default().get(&shape, (20, 40), &images).unwrap();
        assert_eq!((drawing.at(0.5, 0.1), drawing.at(0.5, 0.9)), (1.0, 0.0));
    }

    #[test]
    fn refining_moves_an_edge_to_the_photo() {
        // The photo changes at 50, the mask already at 46.
        let (width, height) = (100, 40);
        let rgba: Vec<u8> = (0..width * height)
            .map(|i| if i % width < 50 { 220 } else { 30 })
            .flat_map(|value| [value, value, value, 255])
            .collect();
        let mask: Vec<u8> = (0..width * height)
            .map(|i| if i % width < 46 { 255 } else { 0 })
            .collect();
        let refined = refine(&rgba, &mask, width, height, 12);
        let at = |x: usize| refined[20 * width + x];
        assert!(at(48) > 150, "{}", at(48));
        assert!(at(51) < 60, "{}", at(51));
        assert_eq!((at(5), at(95)), (255, 0));
    }
}
