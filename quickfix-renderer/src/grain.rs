//! Film grain from a library of profiles.
//!
//! Each profile has a pattern that is calculated once: opaque grains are thrown on a piece
//! of film at random and may overlap, which is the boolean model of Newson, Delon and
//! Galerne, "Realistic Film Grain Rendering" (IPOL 2017). This is an implementation of its
//! own that draws the grains instead of asking for each point which grain covers it.
//!
//! A render puts the pattern on the film, whose long side is that of the uncropped photo.
//! A pixel is the mean of the pattern over its area on the film. So fine grain fades away
//! in a small picture, as if a large one was made smaller, instead of becoming coarser.
//! Cells with random parts of the pattern, also mirrored, turned and inverted, hide that it
//! repeats. The gray grain has two layers of them, so no place looks exactly like another.
//!
//! All pixels of a photo have the same size on the film. So a large photo gets a [`Tile`]:
//! the pattern in pixels, from which its cells are copied.
use crate::operations::{clamp, clamp_u8, fmin};
use crate::{GrainPhoto, GrainSettings};
use image::RgbaImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::f32::consts::FRAC_1_SQRT_2;
use std::f64::consts::FRAC_PI_2;
use std::sync::{Arc, Mutex};

/// The kind of film, for groups in a menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrainGroup {
    BlackWhite,
    Negative,
    Slide,
    Cine,
}

impl GrainGroup {
    /// As in `GRAIN_PROFILES` of the npm package.
    pub fn id(self) -> &'static str {
        match self {
            Self::BlackWhite => "blackWhite",
            Self::Negative => "negative",
            Self::Slide => "slide",
            Self::Cine => "cine",
        }
    }
}

/// One film of the library. The numbers are made to look like films of its kind, and are
/// not measured from a product.
#[derive(Debug, Clone, Copy)]
pub struct GrainProfile {
    pub id: &'static str,
    pub group: GrainGroup,
    /// The share of independent colors if the settings name none. Film has little of them.
    pub color: f32,
    /// Whether `format` makes sense. Super 8 is a format itself.
    pub formats: bool,
    /// Long side of the small format, in mm.
    film: f32,
    /// Usual diameter of the grains, in µm.
    diameter: f32,
    /// How much the diameters differ.
    spread: f32,
    /// Length of a grain compared with its width.
    aspect: f32,
    /// Layers of grains on top of each other in the pattern, which the gray grain has twice.
    /// More of them look more even.
    layers: u32,
    /// How far grains blur into each other, compared with their diameter.
    blur: f32,
    /// Share of the large, uneven clumps at a roughness of 0.5.
    clumps: f32,
    /// Standard deviation in a photo with 6000 pixels, out of 255, for an amount of 1.
    strength: f32,
    /// The tone with the strongest grain.
    peak: f32,
}

impl GrainProfile {
    pub fn find(id: &str) -> Option<&'static Self> {
        GRAIN_PROFILES.iter().find(|profile| profile.id == id)
    }
}

/// Shared by the profiles below.
///
/// Scans of film have noise that is even down to coarse structures, and neighbors farther
/// than about 15 µm are independent. Large grains count with the fourth power of their
/// diameter, so already a small spread or share of clumps makes clouds.
const BLACK_WHITE: GrainProfile = GrainProfile {
    id: "",
    group: GrainGroup::BlackWhite,
    color: 0.0,
    formats: true,
    film: 36.0,
    diameter: 9.0,
    spread: 0.25,
    aspect: 1.0,
    layers: 3,
    blur: 0.2,
    clumps: 0.05,
    strength: 28.0,
    peak: 0.5,
};
const NEGATIVE: GrainProfile = GrainProfile {
    group: GrainGroup::Negative,
    color: 0.2,
    spread: 0.2,
    aspect: 1.15,
    // Clouds of dye instead of silver.
    layers: 3,
    blur: 0.25,
    clumps: 0.05,
    peak: 0.45,
    ..BLACK_WHITE
};
const SLIDE: GrainProfile = GrainProfile {
    group: GrainGroup::Slide,
    color: 0.15,
    clumps: 0.0,
    peak: 0.36,
    ..NEGATIVE
};
const CINE: GrainProfile = GrainProfile {
    group: GrainGroup::Cine,
    film: 24.9,
    peak: 0.42,
    ..NEGATIVE
};
/// Flat crystals, which are even in size.
const MODERN: GrainProfile = GrainProfile {
    spread: 0.1,
    aspect: 1.6,
    layers: 5,
    clumps: 0.0,
    ..BLACK_WHITE
};

/// All profiles, in the order of a menu.
pub const GRAIN_PROFILES: &[GrainProfile] = &[
    GrainProfile {
        id: "bw-fine-50",
        diameter: 5.0,
        strength: 10.0,
        ..BLACK_WHITE
    },
    GrainProfile {
        id: "bw-classic-400",
        ..BLACK_WHITE
    },
    GrainProfile {
        id: "bw-modern-100",
        diameter: 5.5,
        strength: 11.0,
        ..MODERN
    },
    GrainProfile {
        id: "bw-modern-400",
        diameter: 8.0,
        strength: 20.0,
        ..MODERN
    },
    GrainProfile {
        id: "bw-pushed-1600",
        diameter: 10.0,
        spread: 0.28,
        clumps: 0.1,
        strength: 38.0,
        ..BLACK_WHITE
    },
    GrainProfile {
        id: "bw-pushed-3200",
        diameter: 11.0,
        spread: 0.3,
        clumps: 0.15,
        strength: 48.0,
        ..BLACK_WHITE
    },
    GrainProfile {
        id: "neg-portrait-160",
        diameter: 5.5,
        strength: 11.0,
        ..NEGATIVE
    },
    GrainProfile {
        id: "neg-portrait-400",
        diameter: 6.5,
        strength: 16.0,
        ..NEGATIVE
    },
    GrainProfile {
        id: "neg-everyday-200",
        diameter: 7.0,
        spread: 0.25,
        strength: 18.0,
        ..NEGATIVE
    },
    GrainProfile {
        id: "neg-lowlight-800",
        color: 0.25,
        diameter: 8.0,
        spread: 0.25,
        strength: 26.0,
        ..NEGATIVE
    },
    GrainProfile {
        id: "slide-50",
        diameter: 4.5,
        strength: 7.0,
        ..SLIDE
    },
    GrainProfile {
        id: "slide-100",
        diameter: 5.0,
        strength: 9.0,
        ..SLIDE
    },
    GrainProfile {
        id: "cine-50d",
        diameter: 5.0,
        strength: 9.0,
        ..CINE
    },
    GrainProfile {
        id: "cine-250d",
        diameter: 6.0,
        strength: 14.0,
        ..CINE
    },
    GrainProfile {
        id: "cine-500t",
        diameter: 7.0,
        strength: 21.0,
        ..CINE
    },
    GrainProfile {
        id: "cine-super16",
        film: 12.5,
        formats: false,
        color: 0.15,
        diameter: 5.5,
        strength: 24.0,
        ..CINE
    },
    GrainProfile {
        id: "cine-super8",
        film: 5.8,
        formats: false,
        // Smaller than on the other films, or 6000 pixels would show it blurred.
        color: 0.15,
        diameter: 4.0,
        aspect: 1.0,
        blur: 0.15,
        strength: 32.0,
        ..CINE
    },
];

/// Points on each side of a pattern, which repeats after them.
const SIZE: usize = 1024;
/// Points along the diameter of a usual grain.
const DIAMETER: f32 = 4.0;
/// Halves of the pattern, down to a single point.
const LEVELS: usize = SIZE.ilog2() as usize + 1;
/// Points on each side of a cell with one part of the pattern.
const CELL: i64 = 256;
/// Points over which one cell fades into the next.
const FADE: i64 = 16;
/// The most points that count for a pixel in one direction.
const TAPS: usize = 8;
/// Size of the grains that blue has of its own, compared with the gray ones.
const COLOR_SIZE: f64 = 1.6;

/// Draws layers of grains that each cover half of the film. A point is the sum of them.
fn throw_grains(rng: &mut ChaCha8Rng, diameter: f32, profile: &GrainProfile) -> Vec<f32> {
    // Each point has 2x2 bits in each layer.
    const FINE: usize = 2;
    const SIDE: usize = SIZE * FINE;
    const WORDS: usize = SIDE / 64;
    const COVERED: f32 = 0.5;
    let radius = diameter * FINE as f32 / 2.0;
    let spread = profile.spread;
    // The mean of the squared radii, which are distributed log-normally.
    let area = std::f32::consts::PI * radius * radius * (2.0 * spread * spread).exp();
    let count = -(1.0 - COVERED).ln() * (SIDE * SIDE) as f32 / area;
    let mut points = vec![0.0f32; SIZE * SIZE];
    for _ in 0..profile.layers {
        let mut film = vec![0u64; SIDE * WORDS];
        let mut fill = |y: i64, from: i64, to: i64| {
            let row = y.rem_euclid(SIDE as i64) as usize * WORDS;
            let mut x = from;
            while x <= to {
                let at = x.rem_euclid(SIDE as i64) as usize;
                let bits = (64 - at % 64).min((to - x + 1) as usize);
                film[row + at / 64] |= (u64::MAX >> (64 - bits)) << (at % 64);
                x += bits as i64;
            }
        };

        for _ in 0..count as usize {
            let size: f32 = StandardNormal.sample(rng);
            let r = radius * fmin((spread * size).exp(), 4.0);
            let (long, short) = (r * profile.aspect.sqrt(), r / profile.aspect.sqrt());
            let (sin, cos) = (rng.gen::<f32>() * std::f32::consts::PI).sin_cos();
            let (cx, cy) = (
                rng.gen::<f32>() * SIDE as f32,
                rng.gen::<f32>() * SIDE as f32,
            );
            // The ellipse a x² + 2 b x y + c y² = 1.
            let (l, s) = (1.0 / (long * long), 1.0 / (short * short));
            let a = cos * cos * l + sin * sin * s;
            let b = sin * cos * (l - s);
            let c = sin * sin * l + cos * cos * s;
            let reach = (a / (a * c - b * b)).sqrt();
            for y in (cy - reach).ceil() as i64..=(cy + reach).floor() as i64 {
                let dy = y as f32 - cy;
                let root = (b * dy) * (b * dy) - a * (c * dy * dy - 1.0);
                if root >= 0.0 {
                    let (middle, half) = (cx - b * dy / a, root.sqrt() / a);
                    let (from, to) = ((middle - half).ceil(), (middle + half).floor());
                    fill(y, from as i64, to as i64);
                }
            }
        }

        for (y, row) in points.chunks_exact_mut(SIZE).enumerate() {
            let lines = film[y * FINE * WORDS..].split_at(WORDS);
            for (x, point) in row.iter_mut().enumerate() {
                let (word, bit) = (x * FINE / 64, x * FINE % 64);
                let bits = (lines.0[word] >> bit & 3) | (lines.1[word] >> bit & 3) << 2;
                *point += bits.count_ones() as f32;
            }
        }
    }
    points
}

/// Blurs a pattern that repeats at its edges, and gives it a mean of 0 and a deviation of 1.
fn soften(points: &mut Vec<f32>, sigma: f32) {
    let reach = (sigma * 3.0).ceil() as usize;
    let mut weights: Vec<f32> = (0..=reach)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let sum = weights[0] + 2.0 * weights[1..].iter().sum::<f32>();
    weights.iter_mut().for_each(|weight| *weight /= sum);

    let add = |out: &mut [f32], values: &[f32], weight: f32| {
        for (out, value) in out.iter_mut().zip(values) {
            *out += value * weight;
        }
    };
    let mut wide = vec![0.0f32; SIZE + 2 * reach];
    for row in points.chunks_exact_mut(SIZE) {
        wide[reach..reach + SIZE].copy_from_slice(row);
        wide[..reach].copy_from_slice(&row[SIZE - reach..]);
        wide[reach + SIZE..].copy_from_slice(&row[..reach]);
        row.fill(0.0);
        for (i, weight) in weights.iter().enumerate() {
            add(row, &wide[reach + i..], *weight);
            if i > 0 {
                add(row, &wide[reach - i..], *weight);
            }
        }
    }
    let mut out = vec![0.0f32; SIZE * SIZE];
    for (y, row) in out.chunks_exact_mut(SIZE).enumerate() {
        for (i, weight) in weights.iter().enumerate() {
            add(row, &points[(y + i) % SIZE * SIZE..][..SIZE], *weight);
            if i > 0 {
                add(
                    row,
                    &points[(y + SIZE - i) % SIZE * SIZE..][..SIZE],
                    *weight,
                );
            }
        }
    }
    normalize(&mut out);
    *points = out;
}

fn deviation(values: &[f32]) -> (f32, f32) {
    // In f64, because the sums are large.
    let count = values.len() as f64;
    let mean = values.iter().map(|v| *v as f64).sum::<f64>() / count;
    let square = |v: &f32| (*v as f64 - mean) * (*v as f64 - mean);
    let variance = values.iter().map(square).sum::<f64>() / count;
    (mean as f32, variance.sqrt() as f32)
}

fn normalize(values: &mut [f32]) {
    let (mean, deviation) = deviation(values);
    for value in values {
        *value = (*value - mean) / deviation;
    }
}

/// The grains of a profile and its clumps, in steps of 1/24 of their deviation.
type Parts = [Vec<i8>; 2];

/// A profile with its roughness, in full size and in halves of it.
struct Pattern {
    levels: Vec<Vec<f32>>,
    /// What makes the deviation of both layers of gray and of colored grain 1 in a photo with 6000 pixels.
    strength: [f32; 2],
}

/// Kept for all profiles, 2 MB for each one that was used.
fn parts(index: usize) -> Arc<Parts> {
    static KNOWN: Mutex<[Option<Arc<Parts>>; GRAIN_PROFILES.len()]> =
        Mutex::new([const { None }; GRAIN_PROFILES.len()]);
    let known = || KNOWN.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(parts) = &known()[index] {
        return parts.clone();
    }
    // Not locked meanwhile: a thread that waits in `join` can start another render.
    let profile = &GRAIN_PROFILES[index];
    let part = |clumps: bool| {
        let mut rng = ChaCha8Rng::seed_from_u64(index as u64 * 2 + clumps as u64);
        let (diameter, blur) = if clumps {
            (3.0 * DIAMETER, profile.blur.max(0.2))
        } else {
            (DIAMETER, profile.blur)
        };
        let mut points = throw_grains(&mut rng, diameter, profile);
        soften(&mut points, diameter * blur);
        let steps = points.iter().map(|v| (v * 24.0).round() as i8);
        steps.collect::<Vec<i8>>()
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (grains, clumps) = rayon::join(|| part(false), || part(true));
    #[cfg(target_arch = "wasm32")]
    let (grains, clumps) = (part(false), part(true));
    known()[index]
        .get_or_insert_with(|| Arc::new([grains, clumps]))
        .clone()
}

/// The last tiles are kept as well, for all parts of a photo and their sliders.
fn tile(
    key: (usize, f32, f64),
    pattern: &Pattern,
    strength: f32,
    pixels: f64,
) -> Option<Arc<Tile>> {
    type Known = Vec<((usize, f32, f64), Arc<Tile>)>;
    static LAST: Mutex<Known> = Mutex::new(Vec::new());
    // Gray and color of one photo.
    const KEPT: usize = 2;
    let size = Tile::size(key.2, pixels)?;
    let last = || LAST.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(entry) = last().iter().find(|entry| entry.0 == key) {
        return Some(entry.1.clone());
    }
    // Not locked meanwhile, like the parts.
    let made = Arc::new(Tile::new(pattern, key.2, strength, size));
    let mut last = last();
    if last.len() == KEPT {
        last.remove(0);
    }
    last.push((key, made.clone()));
    Some(made)
}

/// The last ones are kept, because a slider of the strength does not change them.
fn pattern(index: usize, roughness: f32) -> Arc<Pattern> {
    type Known = Vec<(usize, u32, Arc<Pattern>)>;
    static LAST: Mutex<Known> = Mutex::new(Vec::new());
    const KEPT: usize = 2;
    let key = (index, roughness.to_bits());
    let find = |known: &Known| {
        let found = known.iter().find(|entry| (entry.0, entry.1) == key);
        found.map(|entry| entry.2.clone())
    };
    // Not locked while it is calculated, like the parts.
    if let Some(known) = find(&LAST.lock().unwrap_or_else(|error| error.into_inner())) {
        return known;
    }
    let made = Arc::new(Pattern::new(index, roughness));
    let mut last = LAST.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(known) = find(&last) {
        return known;
    }
    if last.len() == KEPT {
        last.remove(0);
    }
    last.push((key.0, key.1, made.clone()));
    made
}

impl Pattern {
    fn new(index: usize, roughness: f32) -> Self {
        let profile = &GRAIN_PROFILES[index];
        let parts = parts(index);
        // The film's own share at 0.5, and clearly rough at 1.
        let more = clamp(2.0 * roughness - 1.0, 0.0, 1.0) * 0.45;
        let clumps = 2.0 * roughness * profile.clumps + more;
        let grains = (1.0 - clumps * clumps).sqrt();
        let points = parts[0].iter().zip(&parts[1]);
        let mut levels = vec![points
            .map(|(a, b)| *a as f32 * grains + *b as f32 * clumps)
            .collect::<Vec<f32>>()];
        for level in 1..LEVELS {
            let (side, larger) = (SIZE >> level, &levels[level - 1]);
            let mut half = Vec::with_capacity(side * side);
            for rows in larger.chunks_exact(side * 4) {
                let (top, bottom) = rows.split_at(side * 2);
                let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
                half.extend(pairs.map(|(a, b)| (a[0] + a[1] + b[0] + b[1]) * 0.25));
            }
            levels.push(half);
        }
        let mut pattern = Self {
            levels,
            strength: [1.0; 2],
        };

        // The strength of a profile is that in a photo with 6000 pixels.
        const SAMPLE: usize = 256;
        let step = profile.film as f64 * 1000.0 / 6000.0 / (profile.diameter / DIAMETER) as f64;
        pattern.strength = [step, step / COLOR_SIZE].map(|step| {
            let level = level(step);
            let taps: Vec<_> = (0..SAMPLE)
                .map(|pixel| Taps::new(pixel as f64 * step, step, level, 1.0))
                .collect();
            let mut sample = vec![0.0; SAMPLE * SAMPLE];
            pattern.add(&mut sample, SAMPLE, &taps, &taps, level);
            1.0 / deviation(&sample).1
        });
        // Two layers of gray are as strong as one.
        pattern.strength[0] *= FRAC_1_SQRT_2;
        pattern
    }

    /// Adds the grain of the pixels `[x, y, width, height]` of a frame to `out`.
    fn add_to(&self, out: &mut [f32], film: &Film, part: [u32; 4], seed: u64) {
        let [left, top, width, height] = part;
        let level = level(film.step);
        for row in film.cells(film.y, top, height) {
            for column in film.cells(film.x, left, width) {
                let piece = Piece::new(seed, &column, &row);
                let taps = |span: &Span, offset: f64, side: usize, sign: f32| {
                    let taps = |pixel| {
                        let start = film.start(span, offset, pixel);
                        let share = film.share(start) * sign;
                        Taps::new(piece.start(side, start, film.step), film.step, level, share)
                    };
                    (span.start..span.end).map(taps).collect::<Vec<_>>()
                };
                let sign = if piece.inverted { -1.0 } else { 1.0 };
                let from =
                    (row.start - top) as usize * width as usize + (column.start - left) as usize;
                self.add(
                    &mut out[from..],
                    width as usize,
                    &taps(&column, film.x, 0, sign),
                    &taps(&row, film.y, 1, 1.0),
                    level,
                );
            }
        }
    }

    /// Adds pixels to the first columns of `out`, whose rows are `stride` apart.
    fn add(&self, out: &mut [f32], stride: usize, columns: &[Taps], rows: &[Taps], level: usize) {
        let mask = (SIZE >> level) - 1;
        let points = &self.levels[level];
        let (Some(first), Some(last)) = (columns.first(), columns.last()) else {
            return;
        };
        // They run backwards in a mirrored cell.
        let (first, last) = (first.first.min(last.first), first.first.max(last.first));
        let length = (last - first) as usize + TAPS;
        let mut line = Vec::new();
        for (taps, out) in rows.iter().zip(out.chunks_mut(stride)) {
            line.clear();
            line.resize(length, 0.0f32);
            for (i, weight) in taps.weights.iter().enumerate() {
                if *weight == 0.0 {
                    continue;
                }
                let y = (taps.first + i as i64) as usize & mask;
                let source = &points[y * (mask + 1)..][..mask + 1];
                // It repeats at the edge of the pattern.
                let (mut from, mut to) = (first as usize & mask, 0);
                while to < length {
                    let count = (mask + 1 - from).min(length - to);
                    for (sum, value) in line[to..to + count].iter_mut().zip(&source[from..]) {
                        *sum += value * weight;
                    }
                    to += count;
                    from = 0;
                }
            }
            for (out, column) in out.iter_mut().zip(columns) {
                let values = &line[(column.first - first) as usize..][..TAPS];
                let mut sums = [0.0f32; 4];
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = values[i] * column.weights[i] + values[i + 4] * column.weights[i + 4];
                }
                *out += (sums[0] + sums[1] + sums[2] + sums[3]) * taps.share * column.share;
            }
        }
    }
}

/// The half of the pattern that has from three to six points for each pixel, so that the
/// halves are exact enough.
fn level(step: f64) -> usize {
    ((step / 3.0).log2().floor().max(0.0) as usize).min(LEVELS - 1)
}

/// The part of the pattern that a cell has.
struct Piece {
    /// In points.
    shift: [f64; 2],
    mirrored: [bool; 2],
    inverted: bool,
}

impl Piece {
    fn new(seed: u64, column: &Span, row: &Span) -> Self {
        let random = mix_bits(seed, column.cell, row.cell);
        Self {
            shift: [random, random >> 20].map(|bits| (bits % SIZE as u64) as f64),
            mirrored: [60, 61].map(|bit| random >> bit & 1 == 1),
            inverted: random >> 62 & 1 == 1,
        }
    }

    /// Where a pixel begins in the pattern that begins at `start` in the cell. Mirroring
    /// both sides turns the cell.
    fn start(&self, side: usize, start: f64, step: f64) -> f64 {
        let start = if self.mirrored[side] {
            (CELL + FADE) as f64 - start - step
        } else {
            start
        };
        start + self.shift[side]
    }
}

/// Grain in steps of 1/4096 of its deviation.
fn steps(value: f32) -> i16 {
    clamp(value * 4096.0, -32767.0, 32767.0) as i16
}

/// The pattern in pixels of one size, for all parts of it that a cell can have.
struct Tile {
    /// Pixels on each side.
    side: usize,
    /// Places between two pixels at which a cell can begin, in each direction.
    phases: usize,
    /// One picture for each of these places, row by row, in steps of `UNIT`. They are small
    /// so that the pictures stay in the cache.
    pixels: Vec<Vec<i8>>,
}

impl Tile {
    /// `None` if it would not save much for a photo with so many pixels. This depends on
    /// the whole photo alone, so that its parts have the same grain.
    fn size(step: f64, pixels: f64) -> Option<(usize, usize)> {
        // Cells are then at most 0.75 points, a fifth of a grain, from their place.
        let phases = (step / 1.5).ceil();
        let side = ((SIZE as i64 + CELL + FADE) as f64 / step).ceil() + 3.0;
        // No more than 18 MB, however large the photo is.
        let count = (side * phases).powi(2);
        let small = count * 2.0 <= pixels && count <= 9e6;
        small.then_some((side as usize, phases as usize))
    }

    fn new(pattern: &Pattern, step: f64, strength: f32, (side, phases): (usize, usize)) -> Self {
        let level = level(step);
        // One pixel more before the pattern, because a cell can begin within a pixel.
        let taps: Vec<Vec<Taps>> = (0..phases)
            .map(|phase| {
                let start = |pixel| (pixel as f64 - 1.0 + phase as f64 / phases as f64) * step;
                let taps = |pixel| Taps::new(start(pixel), step, level, 1.0);
                (0..side).map(taps).collect()
            })
            .collect();
        let picture = |index: usize| {
            let mut values = vec![0.0f32; side * side];
            let (rows, columns) = (&taps[index / phases], &taps[index % phases]);
            pattern.add(&mut values, side, columns, rows, level);
            let small = |value: &f32| {
                clamp(
                    (value * strength * 4096.0 / UNIT as f32).round(),
                    -127.0,
                    127.0,
                ) as i8
            };
            values.iter().map(small).collect()
        };
        let all = 0..phases * phases;
        #[cfg(not(target_arch = "wasm32"))]
        let pixels = all.into_par_iter().map(picture).collect();
        #[cfg(target_arch = "wasm32")]
        let pixels = all.map(picture).collect();
        Self {
            side,
            phases,
            pixels,
        }
    }

    /// The same as [`Pattern::add_to`].
    fn add_to(&self, out: &mut [i16], film: &Film, part: [u32; 4], seed: u64) {
        let [left, top, width, height] = part;
        let shares = |span: &Span, offset: f64| -> Vec<i32> {
            let share = |pixel| {
                let share = film.share(film.start(span, offset, pixel));
                (share * FULL as f32).round() as i32
            };
            (span.start..span.end).map(share).collect()
        };
        let columns: Vec<_> = film
            .cells(film.x, left, width)
            .map(|span| (shares(&span, film.x), span))
            .collect();
        for row in film.cells(film.y, top, height) {
            let row_shares = shares(&row, film.y);
            for (column_shares, column) in &columns {
                let piece = Piece::new(seed, column, &row);
                // The phase of the cell, and the pixel of the tile for its first one.
                let place = |side: usize, span: &Span, offset: f64| {
                    let start = piece.start(side, film.start(span, offset, span.start), film.step);
                    let at = ((start / film.step + 1.0) * self.phases as f64).round();
                    let at = at.max(0.0) as usize;
                    (at % self.phases, at / self.phases)
                };
                let (phase_x, x) = place(0, column, film.x);
                let (phase_y, y) = place(1, &row, film.y);
                let picture = &self.pixels[phase_y * self.phases + phase_x];
                let count = column_shares.len();
                let faded = |share: &&i32| **share < FULL;
                let begin = column_shares.iter().take_while(faded).count();
                let end = count
                    - column_shares[begin..]
                        .iter()
                        .rev()
                        .take_while(faded)
                        .count();
                for (i, row_share) in row_shares.iter().enumerate() {
                    let from = (row.start - top) as usize + i;
                    let from = from * width as usize + (column.start - left) as usize;
                    let out = &mut out[from..][..count];
                    let y = if piece.mirrored[1] { y - i } else { y + i };
                    let line = &picture[y * self.side..][..self.side];
                    // Pixels between the edges have the full strength.
                    let full = if *row_share < FULL { 0..0 } else { begin..end };
                    let share = if piece.inverted {
                        -row_share
                    } else {
                        *row_share
                    };
                    if piece.mirrored[0] {
                        let source = &line[x + 1 - count..=x];
                        let part = |from, to| source[count - to..count - from].iter().rev();
                        add_line(out, part, column_shares, share, full);
                    } else {
                        let part = |from, to| line[x + from..x + to].iter();
                        add_line(out, part, column_shares, share, full);
                    }
                }
            }
        }
    }
}

/// A step of the pixels of tiles in steps of a [`Field`].
const UNIT: i16 = 170;
/// A share of 1 for the pixels of tiles.
const FULL: i32 = 1 << 15;

/// Adds a line of a cell, whose pixels `source` gives from one place to another. Those in
/// `full` have the whole share.
fn add_line<'a, Pixels: Iterator<Item = &'a i8>>(
    out: &mut [i16],
    source: impl Fn(usize, usize) -> Pixels,
    shares: &[i32],
    row_share: i32,
    full: std::ops::Range<usize>,
) {
    let mut fade = |from: usize, to: usize| {
        let pixels = out[from..to].iter_mut().zip(source(from, to));
        for ((out, value), share) in pixels.zip(&shares[from..to]) {
            let share = (share * (row_share >> 1)) >> 14;
            let value = *value as i32 * UNIT as i32;
            *out = out.saturating_add(((value * share) >> 15) as i16);
        }
    };
    if full.is_empty() {
        return fade(0, shares.len());
    }
    fade(0, full.start);
    fade(full.end, shares.len());
    let pixels = out[full.clone()]
        .iter_mut()
        .zip(source(full.start, full.end));
    let unit = if row_share < 0 { -UNIT } else { UNIT };
    pixels.for_each(|(out, value)| *out = out.saturating_add(*value as i16 * unit));
}

/// Where the pixels of a frame are on the film.
#[derive(Clone, Copy, PartialEq)]
struct Film {
    /// Points of the pattern from one pixel to the next.
    step: f64,
    /// The uncropped photo begins this many pixels before the frame.
    x: f64,
    y: f64,
    /// Points from the first cell to the edge of the photo.
    lag: f64,
}

/// The pixels of a frame that a cell reaches in one direction.
struct Span {
    cell: i64,
    start: u32,
    end: u32,
}

/// What a pixel takes from the pattern in one direction.
struct Taps {
    first: i64,
    weights: [f32; TAPS],
    /// Less than 1 where the cell fades.
    share: f32,
}

impl Film {
    fn cells(&self, offset: f64, start: u32, length: u32) -> impl Iterator<Item = Span> + '_ {
        let end = start + length;
        let point = |pixel: u32| (pixel as f64 + offset + 0.5) * self.step + self.lag;
        let first = ((point(start) - FADE as f64) / CELL as f64).floor() as i64;
        let last = (point(end) / CELL as f64).floor() as i64;
        // The first pixel whose center is not before a point.
        let pixel = move |point: i64| ((point as f64 - self.lag) / self.step - offset - 0.5).ceil();
        (first..=last).filter_map(move |cell| {
            let limit = |point| pixel(point).clamp(start as f64, end as f64) as u32;
            let (start, end) = (limit(cell * CELL), limit((cell + 1) * CELL + FADE));
            (start < end).then_some(Span { cell, start, end })
        })
    }

    /// The points from the start of a cell to that of a pixel.
    fn start(&self, span: &Span, offset: f64, pixel: u32) -> f64 {
        (pixel as f64 + offset) * self.step + self.lag - (span.cell * CELL) as f64
    }

    /// How much a pixel takes from a cell.
    fn share(&self, start: f64) -> f32 {
        let center = start + self.step / 2.0;
        let share = if center < FADE as f64 {
            (center / FADE as f64 * FRAC_PI_2).sin()
        } else if center > CELL as f64 {
            ((center - CELL as f64) / FADE as f64 * FRAC_PI_2).cos()
        } else {
            1.0
        };
        share as f32
    }
}

impl Taps {
    /// For a pixel from `start` on, in points of the full pattern.
    fn new(start: f64, step: f64, level: usize, share: f32) -> Self {
        let scale = 1.0 / (1u64 << level) as f64;
        // The integral of a triangle around 0, which stands for linear interpolation.
        let triangle = |x: f64| {
            let x = x.clamp(-1.0, 1.0);
            if x < 0.0 {
                (1.0 + x) * (1.0 + x) / 2.0
            } else {
                1.0 - (1.0 - x) * (1.0 - x) / 2.0
            }
        };
        // Points of a half are squares that reach over the edges of a pixel and make fine grain
        // weaker. A slightly narrower pixel makes up for it.
        let edge = if level == 0 { 0.0 } else { 1.0 / 6.0 };
        let (from, to) = (start * scale + edge, (start + step) * scale - edge);
        // The full pattern is interpolated, for photos larger than it.
        let smooth = if level == 0 { 0.5 } else { 0.0 };
        let first = (from - smooth).floor() as i64;
        let weights = std::array::from_fn(|i| {
            let point = (first + i as i64) as f64;
            let part = if level == 0 {
                triangle(to - point - 0.5) - triangle(from - point - 0.5)
            } else {
                to.min(point + 1.0) - from.max(point)
            };
            (part.max(0.0) / (to - from)) as f32
        });
        Self {
            first,
            weights,
            share,
        }
    }
}

/// A random number for a cell.
fn mix_bits(seed: u64, x: i64, y: i64) -> u64 {
    // The finalizer of SplitMix64.
    let mix = |value: u64| {
        let value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let value = (value ^ value >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ value >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ value >> 31
    };
    mix(mix(mix(seed) ^ x as u64) ^ y as u64)
}

/// The grain of a part of a frame, in steps of 1/4096 of its deviation. One plane for gray
/// grain, two more for what red and blue have of their own.
pub(crate) struct Field(Vec<Vec<i16>>);

/// Everything that a [`Field`] depends on.
#[derive(Clone, PartialEq)]
struct FieldKey {
    profile: usize,
    roughness: f32,
    film: Film,
    colored: bool,
    /// Whether it comes from tiles, which are less exact.
    tiled: [bool; 2],
    seed: u64,
    part: [u32; 4],
}

/// The fields of the last frames, for sliders that do not change them.
#[derive(Default)]
pub(crate) struct Fields(Vec<(FieldKey, Arc<Field>)>);

impl Fields {
    /// The full preview, a smaller one while a slider moves, and one more.
    const KEPT: usize = 3;
}

/// The grain of a profile for all parts of a frame.
pub(crate) struct FilmGrain {
    pattern: Arc<Pattern>,
    /// For gray and color, if they save time.
    tiles: [Option<Arc<Tile>>; 2],
    /// For a part that is still empty.
    key: FieldKey,
    /// Shares of the gray grain and of the own one, for red and blue.
    mix: [[f32; 2]; 2],
    /// The deviation for each brightness.
    tones: [f32; 256],
}

impl FilmGrain {
    /// `None` without a known profile. `size` is that of the uncropped photo, and `crop` the
    /// left and top of the frame in it.
    pub(crate) fn new(
        settings: &GrainSettings,
        size: (u32, u32),
        crop: (u32, u32),
    ) -> Option<Self> {
        let id = settings
            .profile
            .as_deref()
            .filter(|_| settings.amount > 0.0)?;
        let index = GRAIN_PROFILES.iter().position(|profile| profile.id == id)?;
        let profile = &GRAIN_PROFILES[index];

        let whole = GrainPhoto {
            width: size.0 as f64,
            height: size.1 as f64,
            x: 0.0,
            y: 0.0,
        };
        let photo = settings.photo.as_ref().unwrap_or(&whole);
        let long_side = photo.width.max(photo.height).max(1.0);
        let format = match settings.format.as_deref() {
            Some("medium") => 70.0 / 36.0,
            Some("large") => 120.0 / 36.0,
            _ => 1.0,
        };
        let scale = clamp(settings.scale.unwrap_or(1.0), 0.5, 2.0);
        // In µm.
        let film = profile.film as f64 * 1000.0 * format;
        let point = (profile.diameter / DIAMETER * scale) as f64;
        let color = clamp(settings.color.unwrap_or(profile.color), 0.0, 1.0);
        let roughness = clamp(settings.roughness.unwrap_or(0.5), 0.0, 1.0);
        // The layer for blue has the coarsest grain, so red differs less from green.
        let mix = [color.powf(1.5), color].map(|share| {
            let (sin, cos) = (share * std::f32::consts::FRAC_PI_2).sin_cos();
            [cos, sin]
        });
        let step = film / long_side / point;
        let pattern = pattern(index, roughness);
        let tile = |step: f64, strength: f32| {
            let pixels = photo.width * photo.height;
            tile((index, roughness, step), &pattern, strength, pixels)
        };
        let tiles = [
            tile(step, pattern.strength[0]),
            (color > 0.0)
                .then(|| tile(step / COLOR_SIZE, pattern.strength[1]))
                .flatten(),
        ];
        Some(Self {
            key: FieldKey {
                profile: index,
                roughness,
                film: Film {
                    step,
                    x: photo.x + crop.0 as f64,
                    y: photo.y + crop.1 as f64,
                    lag: 0.0,
                },
                colored: color > 0.0,
                tiled: [0, 1].map(|i| tiles[i].is_some()),
                seed: settings.seed.unwrap_or(42),
                part: [0; 4],
            },
            mix,
            tones: tones(settings, profile),
            pattern,
            tiles,
        })
    }

    pub(crate) fn field(&self, part: [u32; 4]) -> Field {
        let count = part[2] as usize * part[3] as usize;
        // Each layer has other parts of the pattern.
        let layer = |index: u64, kind: usize, film: Film| {
            let seed = self.key.seed ^ index << 62;
            let mut plane = vec![0i16; count];
            if let Some(tile) = &self.tiles[kind] {
                tile.add_to(&mut plane, &film, part, seed);
                return plane;
            }
            let mut values = vec![0.0f32; count];
            self.pattern.add_to(&mut values, &film, part, seed);
            let strength = self.pattern.strength[kind];
            for (out, value) in plane.iter_mut().zip(&values) {
                *out = steps(value * strength);
            }
            plane
        };
        let film = self.key.film;
        let mut gray = layer(0, 0, film);
        // The cells of the second gray layer begin in the middle of the others.
        let lag = CELL as f64 / 2.0;
        let mut second = layer(1, 0, Film { lag, ..film });
        for (a, b) in gray.iter_mut().zip(&mut second) {
            // The difference is as strong as the sum and independent of it.
            (*a, *b) = (a.saturating_add(*b), a.saturating_sub(*b));
        }
        if !self.key.colored {
            return Field(vec![gray]);
        }
        let step = film.step / COLOR_SIZE;
        let blue = layer(2, 1, Film { step, ..film });
        Field(vec![gray, second, blue])
    }

    /// Like [`FilmGrain::field`], but only calculated if `fields` does not have it.
    pub(crate) fn kept_field(&self, part: [u32; 4], fields: &mut Fields) -> Arc<Field> {
        let key = FieldKey {
            part,
            ..self.key.clone()
        };
        let entry = match fields.0.iter().position(|(known, _)| *known == key) {
            Some(index) => fields.0.remove(index),
            None => {
                if fields.0.len() == Fields::KEPT {
                    fields.0.remove(0);
                }
                (key, Arc::new(self.field(part)))
            }
        };
        let field = entry.1.clone();
        fields.0.push(entry);
        field
    }

    /// Changes the pixels of `img` from `(left, top)` on with a field of this size.
    pub(crate) fn apply(
        &self,
        img: &mut RgbaImage,
        field: &Field,
        left: u32,
        top: u32,
        width: u32,
    ) {
        let (stride, width) = (img.width() as usize * 4, width as usize);
        let [red_mix, blue_mix] = self.mix.map(|mix| mix.map(|share| share / 4096.0));
        let rows = img.chunks_exact_mut(stride).skip(top as usize);
        let planes: Vec<_> = field.0.iter().map(|p| p.chunks_exact(width)).collect();
        // In loops of their own, which the compiler can turn into vectors.
        let mut strengths = vec![0.0f32; width];
        for (y, (row, base)) in rows.zip(planes[0].clone()).enumerate() {
            let row = row[left as usize * 4..][..width * 4].as_chunks_mut::<4>().0;
            for (strength, pixel) in strengths.iter_mut().zip(&*row) {
                let [r, g, b, _] = pixel.map(|value| value as u32);
                *strength = self.tones[((77 * r + 150 * g + 29 * b) >> 8) as usize];
            }
            let changed = |value: u8, grain: f32| clamp_u8(value as f32 + grain + 0.5);
            let pixels = row.iter_mut().zip(base).zip(&strengths);
            if planes.len() == 1 {
                for ((pixel, value), strength) in pixels {
                    let grain = *value as f32 * strength / 4096.0;
                    let [r, g, b, a] = *pixel;
                    *pixel = [changed(r, grain), changed(g, grain), changed(b, grain), a];
                }
                continue;
            }
            // Green has the gray grain alone, so that the brightness changes little with the
            // share of the colors.
            let line = |plane: usize| &field.0[plane][y * width..][..width];
            for (((pixel, value), strength), (red, blue)) in pixels.zip(line(1).iter().zip(line(2)))
            {
                let mixed = |own: i16, [gray, color]: [f32; 2]| {
                    (*value as f32 * gray + own as f32 * color) * strength
                };
                let [r, g, b, a] = *pixel;
                *pixel = [
                    changed(r, mixed(*red, red_mix)),
                    changed(g, *value as f32 * strength / 4096.0),
                    changed(b, mixed(*blue, blue_mix)),
                    a,
                ];
            }
        }
    }
}

/// The deviation for each brightness. It is largest in the middle. Film that is empty or
/// full of grains is even, so black and white have none.
fn tones(settings: &GrainSettings, profile: &GrainProfile) -> [f32; 256] {
    let part = |value: Option<f32>| clamp(value.unwrap_or(1.0), 0.0, 1.0);
    let [shadows, midtones, highlights] =
        [settings.shadows, settings.midtones, settings.highlights].map(part);
    let strength = profile.strength * clamp(settings.amount, 0.0, 1.0);
    let bend = 0.5f32.ln() / profile.peak.ln();
    let smooth = |x: f32| {
        let x = clamp(x, 0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    std::array::from_fn(|i| {
        let tone = i as f32 / 255.0;
        let bent = tone.powf(bend);
        let (dark, bright) = (smooth(1.0 - 2.0 * tone), smooth(2.0 * tone - 1.0));
        let wanted = dark * shadows + bright * highlights + (1.0 - dark - bright) * midtones;
        strength * wanted * (4.0 * bent * (1.0 - bent)).max(0.0).powf(0.6)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operations::{final_render_tiled, process_frame_internal};

    fn settings(json: &str) -> GrainSettings {
        serde_json::from_str(json).unwrap()
    }

    fn film(json: &str, width: u32) -> FilmGrain {
        FilmGrain::new(&settings(json), (width, width * 2 / 3), (0, 0)).unwrap()
    }

    /// The gray grain in units of its deviation.
    fn gray(film: &FilmGrain, part: [u32; 4]) -> Vec<f32> {
        let field = film.field(part);
        field.0[0].iter().map(|v| *v as f32 / 4096.0).collect()
    }

    /// Makes a picture smaller by the mean of each square.
    fn shrink(values: &[f32], width: usize, by: usize) -> Vec<f32> {
        let (columns, rows) = (width / by, values.len() / width / by);
        let mean = |x: usize, y: usize| {
            let row = |dy| &values[(y * by + dy) * width + x * by..][..by];
            (0..by).flat_map(row).sum::<f32>() / (by * by) as f32
        };
        let places = (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y)));
        places.map(|(x, y)| mean(x, y)).collect()
    }

    fn correlation(a: &[f32], b: &[f32]) -> f32 {
        let ((mean_a, dev_a), (mean_b, dev_b)) = (deviation(a), deviation(b));
        let products = a.iter().zip(b).map(|(a, b)| (a - mean_a) * (b - mean_b));
        products.sum::<f32>() / a.len() as f32 / dev_a / dev_b
    }

    #[test]
    fn the_npm_package_lists_the_same_profiles() {
        let script = include_str!("../ts/grain.ts");
        let listed = script
            .lines()
            .filter(|line| line.starts_with("    { id: '"));
        let profiles = GRAIN_PROFILES.iter().map(|profile| {
            format!(
                "    {{ id: '{}', group: '{}', color: {}, formats: {} }},",
                profile.id,
                profile.group.id(),
                profile.color,
                profile.formats
            )
        });
        assert!(listed.eq(profiles));
        let ids = GRAIN_PROFILES.iter().map(|profile| profile.id);
        assert_eq!(
            ids.clone().collect::<std::collections::HashSet<_>>().len(),
            17
        );
        assert!(ids
            .clone()
            .all(|id| GrainProfile::find(id).unwrap().id == id));
    }

    #[test]
    fn a_small_render_is_like_a_large_one_made_smaller() {
        for (json, by) in [
            (r#"{"amount":1,"profile":"bw-classic-400"}"#, 2),
            (r#"{"amount":1,"profile":"bw-classic-400"}"#, 4),
            (r#"{"amount":1,"profile":"neg-portrait-160"}"#, 3),
            (
                r#"{"amount":1,"profile":"bw-pushed-3200","roughness":1}"#,
                8,
            ),
            (r#"{"amount":1,"profile":"cine-super8"}"#, 4),
        ] {
            let (width, height) = (1536, 1536);
            let large = gray(&film(json, 6144), [960, 960, width, height]);
            let large = shrink(&large, width as usize, by as usize);
            let part = [960, 960, width, height].map(|v| v / by);
            let small = gray(&film(json, 6144 / by), part);
            assert_eq!(large.len(), small.len());
            // The same grains at the same place, except for the small steps of tiles.
            let same = correlation(&large, &small);
            assert!(same > 0.95, "{json} {by}: {same}");
            // As strong in fine and in coarse structures.
            let side = (width / by) as usize;
            for coarser in [1, 2, 4] {
                let (_, a) = deviation(&shrink(&large, side, coarser));
                let (_, b) = deviation(&shrink(&small, side, coarser));
                assert!((a / b - 1.0).abs() < 0.06, "{json} {by} {coarser}: {a} {b}");
            }
        }
    }

    #[test]
    fn the_strength_is_that_of_the_profile() {
        for profile in GRAIN_PROFILES {
            let json = format!(r#"{{"amount":1,"profile":"{}"}}"#, profile.id);
            let film = film(&json, 6000);
            let (mean, deviation) = deviation(&gray(&film, [700, 300, 700, 700]));
            // Only 0.7 mm of a small film.
            assert!(mean.abs() < 0.25, "{}: {mean}", profile.id);
            assert!(
                (deviation - 1.0).abs() < 0.12,
                "{}: {deviation}",
                profile.id
            );
            let strongest = film.tones.iter().fold(0.0, |a: f32, b| a.max(*b));
            assert!((strongest / profile.strength - 1.0).abs() < 0.02);
        }
    }

    #[test]
    fn it_neither_repeats_nor_shows_its_cells() {
        // One pixel for each point of the pattern.
        let profile = GrainProfile::find("bw-classic-400").unwrap();
        let points = profile.film * 1000.0 / (profile.diameter / DIAMETER);
        let film = film(r#"{"amount":1,"profile":"bw-classic-400"}"#, points as u32);
        let side = 2048;
        let grain = gray(&film, [0, 0, side as u32, side as u32]);
        for lag in [CELL as usize, SIZE / 2, SIZE] {
            let across: Vec<f32> = grain[lag..].to_vec();
            let same = correlation(&grain[..grain.len() - lag], &across);
            assert!(same.abs() < 0.03, "{lag}: {same}");
            let same = correlation(&grain[..grain.len() - lag * side], &grain[lag * side..]);
            assert!(same.abs() < 0.03, "{lag}: {same}");
        }
        // No place has a copy, not even an inverted one. The pattern alone would have some.
        const PATCH: usize = 24;
        let patch = |x: usize, y: usize| {
            let rows = (y..y + PATCH).map(move |y| y * side + x);
            rows.flat_map(|from| grain[from..][..PATCH].iter().copied())
        };
        for (x, y) in [(100, 100), (400, 300), (650, 500)] {
            let place: Vec<f32> = patch(x, y).collect();
            let own = place.iter().map(|v| v * v).sum::<f32>();
            for (other_x, other_y) in (0..800 * 800usize).map(|i| (i % 800, i / 800)) {
                if other_x.abs_diff(x) + other_y.abs_diff(y) > PATCH {
                    let (product, square) = place
                        .iter()
                        .zip(patch(other_x, other_y))
                        .fold((0.0, 0.0), |sum, (a, b)| (sum.0 + a * b, sum.1 + b * b));
                    let same = product.abs() / (own * square).sqrt();
                    assert!(same < 0.85, "{x} {y} like {other_x} {other_y}: {same}");
                }
            }
        }
        // Columns where cells fade are as strong as the others.
        let strength = |from: usize, to: usize| {
            let faded = |(at, _): &(usize, &f32)| (from..to).contains(&(at % side % CELL as usize));
            let values = grain.iter().enumerate().filter(faded).map(|(_, v)| *v);
            deviation(&values.collect::<Vec<_>>()).1
        };
        let share = strength(2, 14) / strength(40, 100);
        assert!((share - 1.0).abs() < 0.06, "{share}");
    }

    #[test]
    fn a_crop_and_a_part_have_the_grain_of_their_place() {
        let gray = vec![128u8; 900 * 600 * 4];
        let render = |json: &str, width: u32, height: u32| {
            let data = &gray[..(width * height * 4) as usize];
            let adjustments = serde_json::from_str(json).unwrap();
            process_frame_internal(data, width, height, &adjustments, None)
                .unwrap()
                .0
        };
        let grain = r#""grain":{"amount":0.6,"profile":"neg-lowlight-800","seed":9"#;
        let whole = render(&format!("{{{grain}}}}}"), 900, 600);
        let mut part = Vec::new();
        for row in whole.chunks_exact(900 * 4).skip(150).take(300) {
            part.extend_from_slice(&row[90 * 4..][..450 * 4]);
        }
        let crop = r#""crop":{"rect":{"x":0.1,"y":0.25,"width":0.5,"height":0.5}}"#;
        assert!(render(&format!("{{{crop},{grain}}}}}"), 900, 600) == part);
        let photo = r#""photo":{"width":900,"height":600,"x":90,"y":150}"#;
        assert!(render(&format!("{{{grain},{photo}}}}}"), 450, 300) == part);
        assert!(render(&format!("{{{grain}}}}}"), 450, 300) != part);
    }

    #[test]
    fn tiles_have_the_same_grain_in_each_part() {
        let film = film(r#"{"amount":1,"profile":"neg-portrait-400"}"#, 6000);
        assert!(film.tiles.iter().all(Option::is_some));
        let whole = film.field([1000, 700, 900, 600]);
        let part = film.field([1130, 810, 500, 300]);
        for (whole, part) in whole.0.iter().zip(&part.0) {
            for (y, row) in part.chunks_exact(500).enumerate() {
                assert!(row == &whole[(y + 110) * 900 + 130..][..500]);
            }
        }
        // Close to the pattern itself, also where cells fade.
        let exact = FilmGrain {
            tiles: [None, None],
            ..film
        };
        let exact = exact.field([1000, 700, 900, 600]);
        let values = |field: &Field| field.0[0].iter().map(|v| *v as f32).collect::<Vec<_>>();
        let same = correlation(&values(&exact), &values(&whole));
        assert!(same > 0.97, "{same}");
    }

    #[test]
    fn preview_and_export_are_the_same() {
        let (width, height) = (1500u32, 1000u32);
        let photo: Vec<u8> = (0..width * height)
            .flat_map(|i| [(i % width / 6) as u8, (i / width / 4) as u8, 128, 255])
            .collect();
        for grain in [
            r#"{"amount":0.5,"profile":"cine-super16","color":0.7,"scale":1.4}"#,
            r#"{"amount":0.5,"profile":"bw-modern-400","format":"medium","roughness":0.9}"#,
        ] {
            let json = format!(
                r#"{{"crop":{{"rect":{{"x":0.07,"y":0.1,"width":0.9,"height":0.8}}}},"exposure":{{"exposure":0.1}},"grain":{grain}}}"#
            );
            let adjustments = serde_json::from_str(&json).unwrap();
            let (preview, ..) =
                process_frame_internal(&photo, width, height, &adjustments, None).unwrap();
            let (export, ..) =
                final_render_tiled(&photo, width, height, &adjustments, None).unwrap();
            assert!(preview == export);
        }
    }

    /// The deviation of each channel of an even picture.
    fn on(tone: u8, json: &str) -> [f32; 3] {
        let photo = [tone, tone, tone, 77].repeat(300 * 200);
        let adjustments = serde_json::from_str(&format!(r#"{{"grain":{json}}}"#)).unwrap();
        let (pixels, ..) = process_frame_internal(&photo, 300, 200, &adjustments, None).unwrap();
        assert!(pixels.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 77));
        std::array::from_fn(|c| {
            let values = pixels.iter().skip(c).step_by(4).map(|v| *v as f32);
            deviation(&values.collect::<Vec<_>>()).1
        })
    }

    #[test]
    fn grain_is_strongest_in_the_middle() {
        let json =
            |rest: &str| format!(r#"{{"amount":0.6,"profile":"cine-super8","color":0{rest}}}"#);
        let [dark, middle, bright] = [30, 110, 225].map(|tone| on(tone, &json(""))[0]);
        assert!(
            middle > dark * 1.2 && middle > bright * 1.2,
            "{dark} {middle} {bright}"
        );
        assert_eq!([0, 255].map(|tone| on(tone, &json(""))), [[0.0; 3]; 2]);
        // Only the wanted tones.
        let bright = json(r#","shadows":0,"midtones":0"#);
        assert!(on(40, &bright)[0] < 0.2 * on(40, &json(""))[0]);
        assert!(on(230, &bright)[0] > 0.8 * on(230, &json(""))[0]);
        assert_eq!(on(110, r#"{"amount":0,"profile":"cine-super8"}"#), [0.0; 3]);
    }

    #[test]
    fn colors_are_independent_and_as_strong() {
        let planes = |color: f32| {
            let json = format!(r#"{{"amount":1,"profile":"cine-super8","color":{color}}}"#);
            let grain = film(&json, 6000);
            let mut img = RgbaImage::from_pixel(400, 400, image::Rgba([128, 128, 128, 255]));
            grain.apply(&mut img, &grain.field([0, 0, 400, 400]), 0, 0, 400);
            [0, 1, 2].map(|c| img.pixels().map(|p| p.0[c] as f32).collect::<Vec<_>>())
        };
        let [red, green, blue] = planes(0.0);
        assert!(red == green && green == blue);
        let [red, green, blue] = planes(1.0);
        for (a, b) in [(&red, &green), (&green, &blue), (&blue, &red)] {
            assert!(correlation(a, b).abs() < 0.1);
            assert!((deviation(a).1 / deviation(b).1 - 1.0).abs() < 0.1);
        }
        let [red, green, _] = planes(0.35);
        let same = correlation(&red, &green);
        assert!((0.75..0.95).contains(&same), "{same}");
    }

    #[test]
    fn format_scale_and_seed_change_the_grain() {
        let part = [0, 0, 500, 500];
        let strength = |rest: &str| {
            let json = format!(r#"{{"amount":1,"profile":"bw-classic-400"{rest}}}"#);
            deviation(&gray(&film(&json, 2000), part)).1
        };
        // In a small picture, more of a finer grain is averaged out.
        let [large, medium, small] = [
            r#","format":"large""#,
            r#","format":"medium""#,
            r#","format":"small""#,
        ]
        .map(strength);
        assert!(
            large < 0.8 * medium && medium < 0.8 * small,
            "{large} {medium} {small}"
        );
        assert!(strength(r#","scale":0.5"#) < 0.8 * small);
        assert!(strength(r#","scale":2"#) > 1.2 * small);

        let seeded = |seed: u32| {
            let json = format!(r#"{{"amount":1,"profile":"bw-classic-400","seed":{seed}}}"#);
            gray(&film(&json, 2000), part)
        };
        assert!(seeded(1) == seeded(1));
        assert!(correlation(&seeded(1), &seeded(2)).abs() < 0.05);
    }

    #[test]
    fn tiny_and_huge_pictures_work() {
        for (width, height) in [(1, 1), (3, 200), (180, 120)] {
            let json =
                r#"{"grain":{"amount":1,"profile":"slide-50","format":"large","scale":0.5}}"#;
            let adjustments = serde_json::from_str(json).unwrap();
            let photo = vec![128u8; (width * height * 4) as usize];
            let (small, ..) =
                process_frame_internal(&photo, width, height, &adjustments, None).unwrap();
            assert!(small.iter().all(|value| value.abs_diff(128) < 3));
        }
        // Grain that is larger than the pattern is smooth instead of made of squares.
        let huge = film(r#"{"amount":1,"profile":"cine-super8","scale":2}"#, 60000);
        let row = gray(&huge, [30000, 20000, 3000, 1]);
        let step = row.windows(2).map(|pair| (pair[0] - pair[1]).abs());
        assert!(step.fold(0.0, f32::max) < 0.2);
    }

    #[test]
    fn an_unknown_profile_is_the_simple_grain() {
        let render = |json: &str| {
            let photo = vec![128u8; 90 * 60 * 4];
            let adjustments = serde_json::from_str(json).unwrap();
            process_frame_internal(&photo, 90, 60, &adjustments, None)
                .unwrap()
                .0
        };
        let simple = render(r#"{"grain":{"amount":0.5,"size":"medium","seed":3}}"#);
        let json =
            r#"{"grain":{"amount":0.5,"size":"medium","seed":3,"profile":"later","scale":2}}"#;
        assert!(render(json) == simple);
    }
}
