//! Tools that change brightness and colors pixel by pixel, and those for fringes.

use crate::operations::{clamp, fmax, fmin, hsl_to_rgb, map_blocks, rgb_to_hsl, BLOCK};
use crate::{BlackWhiteSettings, ColorGradingSettings, DefringeSettings, PointColor};
use image::RgbaImage;

/// The result is rounded down afterwards.
const ROUND: f32 = 0.5 / 255.0;

#[inline(always)]
fn luminance(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// From 0 at `from` to 1 at `to`.
#[inline(always)]
fn smooth(from: f32, to: f32, value: f32) -> f32 {
    let t = clamp((value - from) / (to - from), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance of two hues on the color wheel, at most 0.5.
#[inline(always)]
fn hue_distance(a: f32, b: f32) -> f32 {
    let distance = (a - b).abs();
    fmin(distance, 1.0 - distance)
}

/// Changes the brightness by a curve of 256 values and keeps the color.
pub(crate) fn apply_luminance_curve(img: &mut RgbaImage, curve: &[f32], intensity: f32) {
    let differences: Vec<f32> = curve
        .iter()
        .enumerate()
        .map(|(i, value)| (value - i as f32 / 255.0) * intensity)
        .collect();
    let at = |index: usize| differences[index.min(255)];
    map_blocks(img, |_, _, [r, g, b]| {
        for i in 0..BLOCK {
            let position = clamp(luminance(r[i], g[i], b[i]), 0.0, 1.0) * 255.0;
            let index = position as i32 as usize;
            let part = position - index as f32;
            let change = at(index) * (1.0 - part) + at(index + 1) * part + ROUND;
            r[i] += change;
            g[i] += change;
            b[i] += change;
        }
    });
}

/// Changes only colors that are similar to chosen ones.
pub(crate) fn apply_point_colors(img: &mut RgbaImage, points: &[PointColor]) {
    struct Ready {
        color: [f32; 3],
        /// Colors change completely within half of these distances.
        ranges: [f32; 3],
        shift: [f32; 3],
        uniformity: f32,
    }
    let points: Vec<Ready> = points
        .iter()
        .filter(|point| point.changes())
        .map(|point| Ready {
            color: [
                (point.hue / 360.0).rem_euclid(1.0),
                clamp(point.saturation, 0.0, 1.0),
                clamp(point.luminance, 0.0, 1.0),
            ],
            ranges: [
                clamp(point.hue_range / 360.0, 0.005, 1.0),
                clamp(point.saturation_range, 0.02, 2.0),
                clamp(point.luminance_range, 0.02, 2.0),
            ],
            shift: [
                clamp(point.hue_shift, -1.0, 1.0) * (30.0 / 360.0),
                clamp(point.saturation_shift, -1.0, 1.0),
                clamp(point.luminance_shift, -1.0, 1.0) * 0.25,
            ],
            uniformity: clamp(point.uniformity, 0.0, 1.0),
        })
        .collect();
    if points.is_empty() {
        return;
    }
    map_blocks(img, |_, _, [r, g, b]| {
        let mut colors = [[0.0f32; 3]; BLOCK];
        for i in 0..BLOCK {
            colors[i] = rgb_to_hsl([r[i], g[i], b[i]]);
        }
        let before = colors;
        for point in &points {
            for (new, old) in colors.iter_mut().zip(&before) {
                let distances = [
                    hue_distance(old[0], point.color[0]),
                    (old[1] - point.color[1]).abs(),
                    (old[2] - point.color[2]).abs(),
                ];
                // The hue of a gray is only noise.
                let chroma = old[1] * (1.0 - (2.0 * old[2] - 1.0).abs());
                let mut weight = smooth(0.0, 0.05, chroma);
                for (distance, range) in distances.iter().zip(&point.ranges) {
                    weight *= 1.0 - smooth(range * 0.5, *range, *distance);
                }
                // The shorter way around the color wheel.
                let away = point.color[0] - old[0];
                let away = away - (away + 0.5).floor();
                let even = weight * point.uniformity;
                new[0] += away * even + point.shift[0] * weight;
                new[1] += (point.color[1] - old[1]) * even + old[1] * point.shift[1] * weight;
                new[2] += (point.color[2] - old[2]) * even + point.shift[2] * weight;
            }
        }
        for i in 0..BLOCK {
            // Colors that nothing changed stay exactly as they are.
            if colors[i] != before[i] {
                let hue = colors[i][0] - colors[i][0].floor();
                let [_, s, l] = colors[i].map(|value| clamp(value, 0.0, 1.0));
                [r[i], g[i], b[i]] = hsl_to_rgb([hue, s, l]);
            }
            r[i] += ROUND;
            g[i] += ROUND;
            b[i] += ROUND;
        }
    });
}

/// Turns the photo into shades of gray. Every color can become brighter or darker.
pub(crate) fn apply_black_white(img: &mut RgbaImage, settings: &BlackWhiteSettings) {
    let ranges = [
        (0.0, settings.red),
        (30.0, settings.orange),
        (60.0, settings.yellow),
        (120.0, settings.green),
        (180.0, settings.aqua),
        (240.0, settings.blue),
        (270.0, settings.purple),
        (300.0, settings.magenta),
        // The wheel is closed.
        (360.0, settings.red),
    ];
    map_blocks(img, |_, _, [r, g, b]| {
        for i in 0..BLOCK {
            let gray = luminance(r[i], g[i], b[i]);
            let strongest = fmax(fmax(r[i], g[i]), b[i]);
            let chroma = strongest - fmin(fmin(r[i], g[i]), b[i]);
            let hue = rgb_to_hsl([r[i], g[i], b[i]])[0] * 360.0;
            let mut change = 0.0;
            for pair in ranges.windows(2) {
                let [(from, first), (to, second)] = [pair[0], pair[1]];
                if hue >= from && hue <= to {
                    change = first + (second - first) * smooth(from, to, hue);
                }
            }
            let value = gray + chroma * clamp(change, -1.0, 1.0) * 0.5 + ROUND;
            (r[i], g[i], b[i]) = (value, value, value);
        }
    });
}

/// Colors and brightness of shadows, midtones and highlights.
pub(crate) fn apply_color_grading(img: &mut RgbaImage, settings: &ColorGradingSettings) {
    let wheels = [
        &settings.shadows,
        &settings.midtones,
        &settings.highlights,
        &settings.global,
    ];
    if wheels
        .iter()
        .all(|wheel| wheel.saturation == 0.0 && wheel.luminance == 0.0)
    {
        return;
    }
    // What is added to a pixel. The color alone does not change its brightness.
    let tints = wheels.map(|wheel| {
        let hue = (wheel.hue / 360.0).rem_euclid(1.0);
        let [r, g, b] = hsl_to_rgb([hue, 1.0, 0.5]);
        let gray = luminance(r, g, b);
        let strength = clamp(wheel.saturation, 0.0, 1.0) * 0.3;
        [r, g, b].map(|value| (value - gray) * strength)
    });
    let lights = wheels.map(|wheel| clamp(wheel.luminance, -1.0, 1.0) * 0.25);

    let middle = 0.5 + clamp(settings.balance, -1.0, 1.0) * 0.25;
    let width = 0.05 + clamp(settings.blending, 0.0, 1.0) * 0.25;
    let (dark, bright) = (middle - 0.2, middle + 0.2);
    map_blocks(img, |_, _, [r, g, b]| {
        for i in 0..BLOCK {
            let gray = luminance(r[i], g[i], b[i]);
            let shadows = 1.0 - smooth(dark - width, dark + width, gray);
            let highlights = smooth(bright - width, bright + width, gray);
            let midtones = fmax(1.0 - shadows - highlights, 0.0);
            // Black and white have no color.
            let end = (2.0 * gray - 1.0) * (2.0 * gray - 1.0);
            let colorful = fmax(1.0 - end * end, 0.0);
            let weights = [shadows, midtones, highlights, 1.0];
            for w in 0..4 {
                let light = lights[w] * weights[w];
                let color = weights[w] * colorful;
                r[i] += tints[w][0] * color + light;
                g[i] += tints[w][1] * color + light;
                b[i] += tints[w][2] * color + light;
            }
            r[i] += ROUND;
            g[i] += ROUND;
            b[i] += ROUND;
        }
    });
}

/// For each pixel the least and the greatest brightness in a square around it.
fn extremes(values: &[u8], width: usize, height: usize, radius: usize) -> (Vec<u8>, Vec<u8>) {
    let mut low = values.to_vec();
    let mut high = values.to_vec();
    let rows = values.chunks_exact(width);
    let targets = low
        .chunks_exact_mut(width)
        .zip(high.chunks_exact_mut(width));
    for (row, (low, high)) in rows.zip(targets) {
        for step in 1..=radius.min(width.saturating_sub(1)) {
            for x in 0..width - step {
                low[x] = low[x].min(row[x + step]);
                high[x] = high[x].max(row[x + step]);
                low[x + step] = low[x + step].min(row[x]);
                high[x + step] = high[x + step].max(row[x]);
            }
        }
    }
    let (flat_low, flat_high) = (low.clone(), high.clone());
    for y in 0..height {
        for other in y.saturating_sub(radius)..(y + radius + 1).min(height) {
            let from = other * width;
            let to = y * width;
            for x in 0..width {
                low[to + x] = low[to + x].min(flat_low[from + x]);
                high[to + x] = high[to + x].max(flat_high[from + x]);
            }
        }
    }
    (low, high)
}

/// Takes the color out of purple and green fringes. Only pixels next to a strong
/// change of brightness count as fringes, so flowers and leaves keep their color.
pub(crate) fn apply_defringe(img: &mut RgbaImage, settings: &DefringeSettings, radius: u32) {
    let purple = clamp(settings.purple, 0.0, 1.0);
    let green = clamp(settings.green, 0.0, 1.0);
    let (width, height) = (img.width() as usize, img.height() as usize);
    if (purple == 0.0 && green == 0.0) || width == 0 || height == 0 {
        return;
    }
    let brightness: Vec<u8> = img
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| ((54 * p[0] as u32 + 183 * p[1] as u32 + 19 * p[2] as u32) >> 8) as u8)
        .collect();
    let (low, high) = extremes(&brightness, width, height, radius as usize);
    let pixels = img.as_chunks_mut::<4>().0.iter_mut();
    for (pixel, (low, high)) in pixels.zip(low.iter().zip(&high)) {
        let edge = smooth(50.0, 130.0, (high - low) as f32);
        let strongest = pixel[0].max(pixel[1]).max(pixel[2]);
        if edge == 0.0 || strongest == pixel[0].min(pixel[1]).min(pixel[2]) {
            continue;
        }
        let color = [pixel[0], pixel[1], pixel[2]].map(|value| value as f32 / 255.0);
        let hue = rgb_to_hsl(color)[0] * 360.0;
        // Blue-violet to pink, and yellow-green to blue-green.
        let fringe = |center: f32, reach: f32, amount: f32| {
            amount * (1.0 - smooth(reach * 0.6, reach, (hue - center).abs()))
        };
        let share = edge * fmax(fringe(282.0, 60.0, purple), fringe(125.0, 60.0, green));
        let gray = luminance(color[0], color[1], color[2]);
        for (value, old) in pixel.iter_mut().zip(color) {
            *value = ((old + (gray - old) * share) * 255.0 + 0.5) as u8;
        }
    }
}

/// How much of an edge every pixel is, from 0 to 1. Only edges stronger than `masking`
/// demands count. Looks at [`EDGE_REACH`] pixels around.
pub(crate) fn edge_shares(img: &RgbaImage, masking: f32) -> Vec<f32> {
    let (width, height) = (img.width() as usize, img.height() as usize);
    let light: Vec<f32> = img
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| luminance(p[0] as f32, p[1] as f32, p[2] as f32))
        .collect();
    let near = |position: usize, step: isize, length: usize| {
        position.saturating_add_signed(step).min(length - 1)
    };
    let mut strength = vec![0.0f32; light.len()];
    for y in 0..height {
        let rows = [-1, 0, 1].map(|step| &light[near(y, step, height) * width..][..width]);
        for x in 0..width {
            let [left, right] = [near(x, -1, width), near(x, 1, width)];
            let column = |x: usize| rows[0][x] + 2.0 * rows[1][x] + rows[2][x];
            let row = |r: usize| rows[r][left] + 2.0 * rows[r][x] + rows[r][right];
            let across = column(right) - column(left);
            let down = row(2) - row(0);
            strength[y * width + x] = (across * across + down * down).sqrt() / 8.0;
        }
    }
    // A single noisy pixel is no edge, and the area next to an edge belongs to it.
    let line = |values: &[f32], stride: usize, position: usize, x: usize, length: usize| {
        (-2isize..=2)
            .map(|step| {
                let other = near(x, step, length) as isize - x as isize;
                values[(position as isize + other * stride as isize) as usize]
            })
            .sum::<f32>()
            / 5.0
    };
    let across: Vec<f32> = (0..strength.len())
        .map(|i| line(&strength, 1, i, i % width, width))
        .collect();
    let limit = clamp(masking, 0.0, 1.0) * 14.0;
    (0..strength.len())
        .map(|i| {
            smooth(
                limit * 0.5,
                limit + 0.01,
                line(&across, width, i, i / width, height),
            )
        })
        .collect()
}

pub(crate) const EDGE_REACH: i32 = 3;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operations::{final_render_tiled, process_frame_internal};
    use crate::QuickFixAdjustments;
    use image::Rgba;

    fn adjustments(json: &str) -> QuickFixAdjustments {
        serde_json::from_str(json).unwrap()
    }

    /// Colors after these adjustments.
    fn after(json: &str, colors: &[[u8; 3]]) -> Vec<[u8; 3]> {
        let data: Vec<u8> = colors
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect();
        let (data, ..) =
            process_frame_internal(&data, colors.len() as u32, 1, &adjustments(json), None)
                .unwrap();
        let pixels = data.as_chunks::<4>().0.iter();
        pixels.map(|p| [p[0], p[1], p[2]]).collect()
    }

    fn grays() -> Vec<[u8; 3]> {
        (0..=255).map(|v| [v, v, v]).collect()
    }

    const COLORS: [[u8; 3]; 6] = [
        [200, 40, 40],
        [40, 160, 60],
        [50, 80, 210],
        [220, 170, 140],
        [128, 128, 128],
        [255, 255, 255],
    ];

    #[test]
    fn neutral_settings_change_nothing() {
        for json in [
            r#"{"exposure":{"whites":0,"blacks":0,"brightness":0}}"#,
            r#"{"levels":{}}"#,
            r#"{"levels":{"master":{"black":0,"white":1,"gamma":1}}}"#,
            r#"{"curves":{"intensity":1,"luminance":{"points":[{"x":0,"y":0},{"x":1,"y":1}]}}}"#,
            r#"{"colorGrading":{}}"#,
            r#"{"pointColors":[]}"#,
            r#"{"blackWhite":{"enabled":false,"red":1}}"#,
            r#"{"pointColors":[{"hue":0,"saturation":0.6,"luminance":0.5}]}"#,
            r#"{"texture":{"amount":0}}"#,
            r#"{"defringe":{"purple":0,"green":0}}"#,
        ] {
            assert_eq!(after(json, &COLORS), COLORS, "{json}");
            assert_eq!(after(json, &grays()), grays(), "{json}");
        }
    }

    #[test]
    fn whites_and_blacks_move_the_ends_only() {
        let grays = grays();
        for (json, end) in [
            (r#"{"exposure":{"whites":1}}"#, 230),
            (r#"{"exposure":{"whites":-1}}"#, 230),
            (r#"{"exposure":{"blacks":1}}"#, 25),
            (r#"{"exposure":{"blacks":-1}}"#, 25),
        ] {
            let result = after(json, &grays);
            let change = |i: usize| (result[i][0] as i32 - i as i32).abs();
            assert!(change(end) > 12, "{json}: {}", change(end));
            assert!(change(128) < 10, "{json}: {}", change(128));
            assert!(change(255 - end) < 2, "{json}: {}", change(255 - end));
            assert!(result.is_sorted(), "{json} turns tones around");
        }
    }

    #[test]
    fn brightness_keeps_black_and_white() {
        let result = after(r#"{"exposure":{"brightness":0.5}}"#, &grays());
        assert_eq!((result[0][0], result[255][0]), (0, 255));
        assert!(result[128][0] > 150);
    }

    #[test]
    fn levels_set_the_ends_and_the_middle() {
        let json = r#"{"levels":{"master":{"black":0.2,"white":0.8,"gamma":1},
            "red":{"outBlack":0.5}}}"#;
        let result = after(json, &grays());
        assert_eq!(result[51], [128, 0, 0]);
        assert_eq!(result[204], [255, 255, 255]);
        let brighter = after(r#"{"levels":{"master":{"gamma":2}}}"#, &grays());
        assert_eq!(brighter[64][0], 128);
        // Settings that make no sense are no reason to crash.
        after(
            r#"{"levels":{"master":{"black":1,"white":0,"gamma":0}}}"#,
            &COLORS,
        );
    }

    #[test]
    fn negatives_become_photos() {
        // Orange film: the ends differ for each channel.
        let film = r#""red":{"base":0.8,"dense":0.4},"green":{"base":0.6,"dense":0.2},
            "blue":{"base":0.4,"dense":0.1}"#;
        let json = format!(r#"{{"negative":{{{film}}}}}"#);
        let scan = [[204, 153, 102], [102, 51, 25], [255, 255, 255], [0, 0, 0]];
        let result = after(&json, &scan);
        assert_eq!(result[0], [0; 3]);
        assert!(result[1].iter().all(|v| *v >= 253), "{:?}", result[1]);
        assert_eq!((result[2], result[3]), ([0; 3], [255; 3]));
        // Halfway between the densities, not between the values.
        let middle = [0.32_f32, 0.12, 0.04].map(|v| (v.sqrt() * 255.0).round() as u8);
        assert!(after(&json, &[middle])[0]
            .iter()
            .all(|v| v.abs_diff(128) <= 2));
        assert!(after(&json, &grays()).iter().rev().is_sorted());

        // The other adjustments work on the photo, so more exposure is brighter.
        let json = format!(r#"{{"negative":{{{film}}},"exposure":{{"exposure":0.5}}}}"#);
        assert!(after(&json, &[middle])[0].iter().all(|v| *v > 150));

        // Settings that make no sense are no reason to crash.
        for range in [
            r#"{"base":0,"dense":1,"gamma":0}"#,
            r#"{"base":-1,"dense":-1}"#,
            r#"{"base":0.5,"dense":0.5}"#,
        ] {
            after(&format!(r#"{{"negative":{{"red":{range}}}}}"#), &grays());
        }
    }

    #[test]
    fn luminance_curve_keeps_the_color() {
        let json = r#"{"curves":{"intensity":1,"luminance":{"points":
            [{"x":0,"y":0},{"x":0.5,"y":0.65},{"x":1,"y":1}]}}}"#;
        let [r, g, b] = after(json, &[[140, 110, 90]])[0].map(|v| v as i32);
        assert!(g > 130);
        assert!((r - g - 30).abs() <= 1 && (g - b - 20).abs() <= 1);
    }

    #[test]
    fn black_and_white_mixes_colors() {
        let plain = after(r#"{"blackWhite":{}}"#, &COLORS);
        for color in &plain {
            assert!(color[0] == color[1] && color[1] == color[2]);
        }
        assert_eq!(plain[4..], COLORS[4..]);
        let mixed = after(r#"{"blackWhite":{"red":1,"blue":-1}}"#, &COLORS);
        assert!(mixed[0][0] > plain[0][0] + 50);
        assert!(mixed[2][0] + 40 < plain[2][0]);
        assert_eq!(mixed[1], plain[1]);
        assert_eq!(mixed[4..], COLORS[4..]);
    }

    #[test]
    fn grading_tints_its_part_and_keeps_the_brightness() {
        let json = r#"{"colorGrading":{"shadows":{"hue":220,"saturation":0.6},"blending":0.5}}"#;
        let result = after(json, &grays());
        assert!(result[40][2] > result[40][0] + 15);
        assert_eq!(result[230], [230; 3]);
        assert_eq!((result[0], result[255]), ([0; 3], [255; 3]));
        let [r, g, b] = result[60].map(|v| v as f32);
        assert!((luminance(r, g, b) - 60.0).abs() < 2.0);

        let json = r#"{"colorGrading":{"midtones":{"luminance":1},"blending":0}}"#;
        let result = after(json, &grays());
        assert!(result[128][0] > 180);
        assert_eq!((result[20], result[240]), ([20; 3], [240; 3]));
    }

    #[test]
    fn point_color_changes_only_similar_colors() {
        // The hue, saturation and lightness of the second color.
        let json = r#"{"pointColors":[{"hue":130,"saturation":0.6,"luminance":0.392,
            "hueShift":1,"saturationShift":0.3}]}"#;
        let result = after(json, &COLORS);
        for i in [0, 2, 3, 4, 5] {
            assert_eq!(result[i], COLORS[i]);
        }
        assert!(result[1][2] > 90, "{:?}", result[1]);
    }

    #[test]
    fn uniform_skin() {
        let skin = [[220, 170, 140], [226, 160, 138], [208, 172, 140]];
        let json = r#"{"pointColors":[{"hue":22.5,"saturation":0.53,"luminance":0.706,
            "uniformity":1}]}"#;
        let spread = |colors: &[[u8; 3]]| -> i32 {
            let first = colors[0].map(|v| v as i32);
            let others = colors.iter().flat_map(|c| c.iter().zip(first));
            others.map(|(v, f)| (*v as i32 - f).abs()).max().unwrap()
        };
        assert!(spread(&after(json, &skin)) <= 2);
        assert!(spread(&skin) > 10);
    }

    /// A dark branch in front of a bright sky with purple fringes, and a purple area.
    fn branch() -> RgbaImage {
        RgbaImage::from_fn(120, 60, |x, _| match x {
            0..=28 | 42..=69 => Rgba([235, 238, 240, 255]),
            29..=30 | 40..=41 => Rgba([150, 90, 200, 255]),
            31..=39 => Rgba([20, 20, 22, 255]),
            _ => Rgba([140, 90, 190, 255]),
        })
    }

    #[test]
    fn fringes_lose_their_color_and_flowers_do_not() {
        let mut img = branch();
        apply_defringe(
            &mut img,
            &DefringeSettings {
                purple: 1.0,
                green: 0.0,
            },
            2,
        );
        let color = |x| {
            let p = img.get_pixel(x, 30).0;
            p[..3].iter().max().unwrap() - p[..3].iter().min().unwrap()
        };
        assert!(color(29) < 5 && color(41) < 5);
        assert_eq!(img.get_pixel(100, 30).0, [140, 90, 190, 255]);
    }

    #[test]
    fn masked_sharpening_leaves_noise_alone() {
        // Noise on the left, an edge on the right.
        let img = RgbaImage::from_fn(200, 60, |x, y| {
            let noise = ((x * 7 + y * 13) % 5) as u8;
            let v = if x < 150 { 100 + noise } else { 200 };
            Rgba([v, v, v, 255])
        });
        let render = |masking: f32| {
            let json = format!(
                r#"{{"sharpen":{{"amount":1,"radius":1,"threshold":0,"masking":{masking}}}}}"#
            );
            process_frame_internal(img.as_raw(), 200, 60, &adjustments(&json), None)
                .unwrap()
                .0
        };
        let (all, masked) = (render(0.0), render(0.6));
        let at = |data: &[u8], x: usize| data[(30 * 200 + x) * 4];
        let flat = (30 * 200 + 20) * 4..(30 * 200 + 120) * 4;
        assert_ne!(all[flat.clone()], img.as_raw()[flat.clone()]);
        assert_eq!(masked[flat.clone()], img.as_raw()[flat]);
        assert!(at(&masked, 150) > 205);
    }

    #[test]
    fn texture_changes_fine_structure() {
        let img = RgbaImage::from_fn(400, 400, |x, y| {
            let v = if (x / 2 + y / 2) % 2 == 0 { 110 } else { 140 };
            Rgba([v, v, v, 255])
        });
        let contrast = |amount: f32| {
            let json = format!(r#"{{"texture":{{"amount":{amount}}}}}"#);
            let (data, ..) =
                process_frame_internal(img.as_raw(), 400, 400, &adjustments(&json), None).unwrap();
            let row = &data[200 * 400 * 4 + 400..][..400];
            row.iter().step_by(4).max().unwrap() - row.iter().step_by(4).min().unwrap()
        };
        assert!(contrast(1.0) > 40, "{}", contrast(1.0));
        assert!(contrast(-1.0) < 20, "{}", contrast(-1.0));
    }

    #[test]
    fn texture_keeps_edges() {
        let img = RgbaImage::from_fn(100, 40, |x, _| {
            let v = if x < 50 { 40 } else { 200 };
            Rgba([v, v, v, 255])
        });
        let settings = adjustments(r#"{"texture":{"amount":-1}}"#);
        let (data, ..) = process_frame_internal(img.as_raw(), 100, 40, &settings, None).unwrap();
        let changes = data.iter().zip(img.as_raw()).map(|(a, b)| a.abs_diff(*b));
        assert!(changes.max().unwrap() < 12);
    }

    #[test]
    fn export_looks_like_the_preview() {
        // Larger than a tile.
        let (width, height) = (1100, 700);
        let img = RgbaImage::from_fn(width, height, |x, y| {
            let edge = if (x / 90 + y / 70) % 3 == 0 { 70 } else { 0 };
            Rgba([
                (x * 180 / width) as u8 + edge,
                (y * 180 / height) as u8 + edge,
                ((x * 3 + y * 5) % 180) as u8 + edge,
                255,
            ])
        });
        for json in [
            r#"{"defringe":{"purple":1,"green":1}}"#,
            r#"{"texture":{"amount":0.7}}"#,
            r#"{"sharpen":{"amount":1,"radius":1.2,"threshold":0,"masking":0.5}}"#,
            r#"{"layers":[{"adjustments":{"texture":{"amount":-0.6},"blackWhite":{"blue":1},
                "sharpen":{"amount":1,"radius":1,"threshold":0,"masking":0.4}}}]}"#,
        ] {
            let settings = adjustments(json);
            let preview = process_frame_internal(img.as_raw(), width, height, &settings, None);
            let export = final_render_tiled(img.as_raw(), width, height, &settings, None);
            let (preview, export) = (preview.unwrap().0, export.unwrap().0);
            // The outermost pixels depend on how the border of the photo is continued.
            for y in 6..height as usize - 6 {
                let row = (y * width as usize + 6) * 4..((y + 1) * width as usize - 6) * 4;
                assert!(preview[row.clone()] == export[row], "{json}, row {y}");
            }
        }
    }
}
