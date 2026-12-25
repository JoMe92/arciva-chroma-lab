//! Repairing single places of a photo: clone, heal, and pictures that replace a part.
//!
//! This happens before everything else, so that a repair stays the same when colors,
//! geometry or crop change. Positions are as in [`crate::masks`].

use crate::masks::{draw, touched, turned, Images, Region, Stroke};
use image::RgbaImage;
use serde::{Deserialize, Serialize};

fn one() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Repair {
    /// The place to repair.
    pub strokes: Vec<Stroke>,
    /// From the place to its source, as fractions of width and height.
    pub offset: [f32; 2],
    #[serde(default = "one")]
    pub opacity: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Retouch {
    /// An exact copy of the source.
    Clone(Repair),
    /// The structure of the source with the color and brightness around the place.
    Heal(Repair),
    /// An image instead of a part of the photo, for example without an object.
    Patch {
        image: String,
        /// `x, y, width, height`
        rect: [f32; 4],
        /// Quarters of a full turn, clockwise, since the image was made.
        #[serde(default)]
        quarters: u8,
        #[serde(default = "one")]
        opacity: f32,
    },
}

/// Applies all steps in their order. Patches whose image is missing are left out.
pub(crate) fn apply(img: &mut RgbaImage, steps: &[Retouch], images: &Images) {
    for step in steps {
        match step {
            Retouch::Clone(repair) => apply_repair(img, repair, false),
            Retouch::Heal(repair) => apply_repair(img, repair, true),
            Retouch::Patch {
                image,
                rect,
                quarters,
                opacity,
            } => {
                if let Some(image) = images.get(image) {
                    apply_patch(img, &turned(image, *quarters), *rect, *opacity);
                }
            }
        }
    }
}

fn apply_repair(img: &mut RgbaImage, repair: &Repair, heal: bool) {
    let (width, height) = img.dimensions();
    // Healing needs to know the surroundings.
    let margin = if heal {
        (width.max(height) as f32 / 400.0).max(3.0)
    } else {
        1.0
    };
    let Some(region) = touched(&repair.strokes, width, height, margin) else {
        return;
    };
    let mut cover = vec![0u8; region.width as usize * region.height as usize];
    draw(&mut cover, &repair.strokes, (width, height), region);

    let shift_x = (repair.offset[0] * width as f32).round() as i32;
    let shift_y = (repair.offset[1] * height as f32).round() as i32;
    let source = RgbaImage::from_fn(region.width, region.height, |x, y| {
        let limit = |value: i32, size: u32| value.clamp(0, size as i32 - 1) as u32;
        *img.get_pixel(
            limit(((region.x + x) as i32).saturating_add(shift_x), width),
            limit(((region.y + y) as i32).saturating_add(shift_y), height),
        )
    });
    let correction = heal.then(|| surroundings(img, &source, &cover, region));

    let opacity = repair.opacity.clamp(0.0, 1.0) / 255.0;
    for (index, (&cover, source)) in cover.iter().zip(source.pixels()).enumerate() {
        if cover == 0 {
            continue;
        }
        let index = index as u32;
        let pixel = img.get_pixel_mut(
            region.x + index % region.width,
            region.y + index / region.width,
        );
        let share = cover as f32 * opacity;
        for c in 0..3 {
            let mut value = source.0[c] as f32;
            if let Some(correction) = &correction {
                value = (value + correction[index as usize][c]).clamp(0.0, 255.0);
            }
            let old = pixel.0[c] as f32;
            pixel.0[c] = (old + (value - old) * share + 0.5) as u8;
        }
    }
}

/// How much brighter each channel is around the place than around the source, spread
/// smoothly over the place.
fn surroundings(
    img: &RgbaImage,
    source: &RgbaImage,
    cover: &[u8],
    region: Region,
) -> Vec<[f32; 3]> {
    let differences = source
        .enumerate_pixels()
        .zip(cover)
        .map(|((x, y, source), &cover)| {
            if cover > 0 {
                return [0.0; 4];
            }
            let target = img.get_pixel(region.x + x, region.y + y);
            let difference = |c: usize| target.0[c] as f32 - source.0[c] as f32;
            [difference(0), difference(1), difference(2), 1.0]
        });
    let mut values = differences.collect::<Vec<_>>();
    fill(&mut values, region.width as usize, region.height as usize);
    values.into_iter().map(|[r, g, b, _]| [r, g, b]).collect()
}

/// Fills the values whose weight, the last number, is 0 from those around them.
///
/// Small versions of the picture give a first guess, which is then smoothed on every
/// size. This comes close to a solution of the Laplace equation in a fraction of the time.
fn fill(values: &mut [[f32; 4]], width: usize, height: usize) {
    if values.iter().all(|value| value[3] > 0.0) {
        return;
    }
    if width <= 1 && height <= 1 {
        values[0][3] = 1.0;
        return;
    }
    let (small_width, small_height) = (width.div_ceil(2), height.div_ceil(2));
    let mut small = vec![[0.0f32; 4]; small_width * small_height];
    for y in 0..height {
        for x in 0..width {
            let value = values[y * width + x];
            if value[3] > 0.0 {
                let target = &mut small[y / 2 * small_width + x / 2];
                (0..4).for_each(|c| target[c] += value[c]);
            }
        }
    }
    for value in &mut small {
        if value[3] > 0.0 {
            let weight = value[3];
            value.iter_mut().for_each(|v| *v /= weight);
        }
    }
    fill(&mut small, small_width, small_height);

    let unknown: Vec<usize> = (0..values.len()).filter(|&i| values[i][3] == 0.0).collect();
    for &index in &unknown {
        let position = |i: usize, size: usize| {
            let at = ((i as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (size - 1) as f32);
            let low = at as usize;
            (low, (low + 1).min(size - 1), at - low as f32)
        };
        let (x0, x1, fx) = position(index % width, small_width);
        let (y0, y1, fy) = position(index / width, small_height);
        for c in 0..3 {
            let at = |x: usize, y: usize| small[y * small_width + x][c];
            let above = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
            let below = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
            values[index][c] = above + (below - above) * fy;
        }
        values[index][3] = 1.0;
    }
    for _ in 0..6 {
        for &index in &unknown {
            let (x, y) = (index % width, index / width);
            let mut sum = [0.0f32; 3];
            let mut count = 0.0;
            let mut add = |value: [f32; 4]| {
                (0..3).for_each(|c| sum[c] += value[c]);
                count += 1.0;
            };
            if x > 0 {
                add(values[index - 1]);
            }
            if x + 1 < width {
                add(values[index + 1]);
            }
            if y > 0 {
                add(values[index - width]);
            }
            if y + 1 < height {
                add(values[index + width]);
            }
            (0..3).for_each(|c| values[index][c] = sum[c] / count);
        }
    }
}

fn apply_patch(img: &mut RgbaImage, patch: &RgbaImage, rect: [f32; 4], opacity: f32) {
    let (width, height) = img.dimensions();
    let edge = |value: f32, size: u32| (value.clamp(0.0, 1.0) * size as f32).round() as u32;
    let (left, right) = (edge(rect[0], width), edge(rect[0] + rect[2], width));
    let (top, bottom) = (edge(rect[1], height), edge(rect[1] + rect[3], height));
    if right <= left || bottom <= top || patch.width() == 0 || patch.height() == 0 {
        return;
    }
    let size = (right - left, bottom - top);
    let resized;
    let patch = if patch.dimensions() == size {
        patch
    } else {
        let filter = image::imageops::FilterType::CatmullRom;
        resized = image::imageops::resize(patch, size.0, size.1, filter);
        &resized
    };
    let opacity = opacity.clamp(0.0, 1.0) / 255.0;
    for (x, y, new) in patch.enumerate_pixels() {
        let share = new.0[3] as f32 * opacity;
        let pixel = img.get_pixel_mut(left + x, top + y);
        for c in 0..3 {
            let old = pixel.0[c] as f32;
            pixel.0[c] = (old + (new.0[c] as f32 - old) * share + 0.5) as u8;
        }
    }
}

/// Long edge of the repaired place while a source is searched.
const SEARCH_EDGE: f32 = 32.0;

/// A place that looks like the surroundings of what `strokes` cover, as `offset` for a
/// [`Repair`]. None if the photo has no room for it.
pub fn find_source(img: &RgbaImage, strokes: &[Stroke]) -> Option<[f32; 2]> {
    let (width, height) = img.dimensions();
    let place = touched(strokes, width, height, 0.0)?;
    let scale = (SEARCH_EDGE / place.width.max(place.height) as f32).min(1.0);
    let small;
    let img = if scale < 1.0 {
        let side = |value: u32| ((value as f32 * scale).round() as u32).max(1);
        let filter = image::imageops::FilterType::Triangle;
        small = image::imageops::resize(img, side(width), side(height), filter);
        &small
    } else {
        img
    };
    let (width, height) = img.dimensions();
    let ring = 4.0;
    let region = touched(strokes, width, height, ring)?;
    let mut cover = vec![0u8; region.width as usize * region.height as usize];
    draw(&mut cover, strokes, (width, height), region);

    let color = |x: i32, y: i32| {
        let pixel = img.get_pixel(x as u32, y as u32).0;
        [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32]
    };
    // Pixels around the place, and those it covers.
    let (mut around, mut inside) = (Vec::new(), Vec::new());
    for (index, &cover) in cover.iter().enumerate() {
        let x = (region.x + index as u32 % region.width) as i32;
        let y = (region.y + index as u32 / region.width) as i32;
        if cover == 0 {
            around.push((x, y, color(x, y)));
        } else {
            inside.push((x, y));
        }
    }
    if around.is_empty() || inside.is_empty() {
        return None;
    }
    let mean = |values: &mut dyn Iterator<Item = [f32; 3]>| {
        let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
        for value in values {
            (0..3).for_each(|c| sum[c] += value[c]);
            count += 1.0;
        }
        sum.map(|value| value / count)
    };
    let spread = |values: &mut dyn Iterator<Item = [f32; 3]>, mean: [f32; 3]| {
        let (mut sum, mut count) = (0.0f32, 0.0f32);
        for value in values {
            sum += (0..3).map(|c| (value[c] - mean[c]).powi(2)).sum::<f32>();
            count += 1.0;
        }
        sum / count
    };
    let around_mean = mean(&mut around.iter().map(|p| p.2));
    let around_spread = spread(&mut around.iter().map(|p| p.2), around_mean);

    let size = region.width.max(region.height) as f32;
    let step = (size / 6.0).max(1.0) as usize;
    let reach = (size * 4.0) as i32;
    let mut best: Option<(f32, i32, i32)> = None;
    for dy in (-reach..=reach).step_by(step) {
        for dx in (-reach..=reach).step_by(step) {
            let (left, top) = (region.x as i32 + dx, region.y as i32 + dy);
            let fits = left >= 0
                && top >= 0
                && left + region.width as i32 <= width as i32
                && top + region.height as i32 <= height as i32;
            // The object to remove must not be its own source.
            let overlaps = dx.unsigned_abs() < region.width && dy.unsigned_abs() < region.height;
            if !fits || overlaps {
                continue;
            }
            let edge = around
                .iter()
                .map(|&(x, y, wanted)| {
                    let found = color(x + dx, y + dy);
                    (0..3).map(|c| (found[c] - wanted[c]).powi(2)).sum::<f32>()
                })
                .sum::<f32>()
                / around.len() as f32;
            let mut covered = inside.iter().map(|&(x, y)| color(x + dx, y + dy));
            let covered_mean = mean(&mut covered.clone());
            // Something that stands out there would be copied as well.
            let extra = (spread(&mut covered, covered_mean) - around_spread).max(0.0);
            let distance = ((dx * dx + dy * dy) as f32).sqrt() / size;
            let score = (edge + extra + 4.0) * (1.0 + 0.05 * distance);
            if best.is_none_or(|(lowest, _, _)| score < lowest) {
                best = Some((score, dx, dy));
            }
        }
    }
    best.map(|(_, dx, dy)| [dx as f32 / width as f32, dy as f32 / height as f32])
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use std::sync::Arc;

    fn stroke(x: f32, y: f32, radius: f32) -> Stroke {
        Stroke {
            points: vec![x, y],
            radius,
            hardness: 1.0,
            opacity: 1.0,
            erase: false,
        }
    }

    /// A soft gradient with fine stripes and a dark spot in the middle.
    fn wall(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_fn(width, height, |x, y| {
            let (dx, dy) = (
                x as f32 - width as f32 / 2.0,
                y as f32 - height as f32 / 2.0,
            );
            if (dx * dx + dy * dy).sqrt() < width as f32 * 0.03 {
                return Rgba([10, 10, 10, 255]);
            }
            let value = 80.0 + 100.0 * x as f32 / width as f32 + (y % 4) as f32 * 3.0;
            Rgba([value as u8, (value * 0.8) as u8, (value * 0.6) as u8, 255])
        })
    }

    #[test]
    fn clone_copies_exactly() {
        let before = wall(200, 200);
        let mut img = before.clone();
        let repair = Repair {
            strokes: vec![stroke(0.5, 0.5, 0.05)],
            offset: [0.2, 0.0],
            opacity: 1.0,
        };
        apply(&mut img, &[Retouch::Clone(repair)], &Images::new());
        assert_eq!(img.get_pixel(100, 100), before.get_pixel(140, 100));
        assert_eq!(img.get_pixel(150, 100), before.get_pixel(150, 100));
    }

    #[test]
    fn heal_fits_the_brightness_around_the_place() {
        for size in [200, 900] {
            let mut img = wall(size, size);
            // The source is 40 levels brighter.
            let repair = Repair {
                strokes: vec![stroke(0.5, 0.5, 0.05)],
                offset: [0.4, 0.0],
                opacity: 1.0,
            };
            apply(&mut img, &[Retouch::Heal(repair)], &Images::new());
            for (x, y) in [(0.5, 0.5), (0.47, 0.5), (0.53, 0.48)] {
                let (x, y) = ((x * size as f32) as u32, (y * size as f32) as u32);
                let wanted = 80.0 + 100.0 * x as f32 / size as f32 + (y % 4) as f32 * 3.0;
                let found = img.get_pixel(x, y).0[0] as f32;
                assert!((found - wanted).abs() < 8.0, "{size}: {found} {wanted}");
            }
        }
    }

    #[test]
    fn a_source_looks_like_the_surroundings() {
        // A wall above, grass below, and a spot close to the border on the wall.
        let img = RgbaImage::from_fn(300, 200, |x, y| {
            let (dx, dy) = (x as f32 - 150.0, y as f32 - 80.0);
            if (dx * dx + dy * dy).sqrt() < 8.0 {
                Rgba([0, 0, 0, 255])
            } else if y < 100 {
                Rgba([200, 190, 180, 255])
            } else {
                Rgba([40, 120, 30, 255])
            }
        });
        let [dx, dy] = find_source(&img, &[stroke(0.5, 0.4, 0.035)]).unwrap();
        let (x, y) = (150.0 + dx * 300.0, 80.0 + dy * 200.0);
        assert!(y < 90.0, "{x} {y}");
        assert!((dx * 300.0).hypot(dy * 200.0) > 18.0);
    }

    #[test]
    fn no_source_without_room() {
        assert!(find_source(&wall(50, 50), &[stroke(0.5, 0.5, 0.45)]).is_none());
    }

    #[test]
    fn a_patch_replaces_its_part_as_much_as_it_is_opaque() {
        let mut img = RgbaImage::from_pixel(100, 100, Rgba([100, 100, 100, 255]));
        let patch = RgbaImage::from_fn(20, 20, |x, _| {
            Rgba([200, 200, 200, if x < 10 { 255 } else { 0 }])
        });
        let images = Images::from([("a".to_string(), Arc::new(patch))]);
        let step = |image: &str, quarters| Retouch::Patch {
            image: image.into(),
            rect: [0.2, 0.2, 0.4, 0.4],
            quarters,
            opacity: 1.0,
        };
        apply(&mut img, &[step("a", 0), step("missing", 0)], &images);
        let red = |img: &RgbaImage, x, y| img.get_pixel(x, y).0[0];
        assert_eq!(
            (red(&img, 25, 40), red(&img, 55, 40), red(&img, 10, 40)),
            (200, 100, 100)
        );
        let mut img = RgbaImage::from_pixel(100, 100, Rgba([100, 100, 100, 255]));
        apply(&mut img, &[step("a", 1)], &images);
        assert_eq!((red(&img, 40, 25), red(&img, 40, 55)), (200, 100));
    }

    #[test]
    fn repairs_at_the_edge_do_not_panic() {
        let mut img = wall(60, 40);
        for (x, y) in [(0.0, 0.0), (1.0, 1.0), (1.5, 0.5), (-0.3, 0.2)] {
            let repair = Repair {
                strokes: vec![stroke(x, y, 0.2)],
                offset: [0.9, -0.9],
                opacity: 0.5,
            };
            apply(&mut img, &[Retouch::Heal(repair)], &Images::new());
        }
        let whole = Repair {
            strokes: vec![stroke(0.5, 0.5, 2.0)],
            offset: [0.1, 0.0],
            opacity: 1.0,
        };
        apply(&mut img, &[Retouch::Heal(whole)], &Images::new());
    }
}
