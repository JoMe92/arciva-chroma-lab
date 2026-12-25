//! Drawn photos of a chart, for tests and benchmarks. No real photo is needed for them.

use crate::chart::{Corners, Lattice};
use crate::color::{on_screen, Color};
use crate::reference::{Edition, COLUMNS, PATCHES, ROWS};

/// Numbers that look random and are the same each time.
pub struct Dice(pub u64);

impl Dice {
    pub fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.roll()
    }

    /// Mostly close to 0, with a spread of about 1.
    pub fn noise(&mut self) -> f64 {
        (0..3).map(|_| self.roll()).sum::<f64>() * 2.0 - 3.0
    }
}

#[derive(Debug, Clone)]
pub struct Scene {
    pub width: usize,
    pub height: usize,
    /// Of the width of the photo.
    pub share: f64,
    pub degrees: f64,
    /// How oblique the chart is, as a share of its size.
    pub oblique: f64,
    pub stops: f64,
    pub light: Color,
    pub blur: usize,
    pub noise: f64,
    /// The colors of the patches, encoded.
    pub patches: [Color; PATCHES],
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            width: 1600,
            height: 1067,
            share: 0.25,
            degrees: 2.0,
            oblique: 0.02,
            stops: 0.0,
            light: [1.0; 3],
            blur: 0,
            noise: 0.012,
            patches: Edition::Current.linear().map(on_screen),
        }
    }
}

impl Scene {
    /// Encoded RGB, and where the chart is.
    pub fn draw(&self, dice: &mut Dice) -> (Vec<u8>, Corners) {
        let (w, h) = (self.width as f64, self.height as f64);
        let wide = self.share * w;
        let high = wide * ROWS as f64 / COLUMNS as f64;
        let (sin, cos) = self.degrees.to_radians().sin_cos();
        let mut corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[x, y]| {
            let bend = |dice: &mut Dice| 1.0 + dice.between(-self.oblique, self.oblique);
            let (x, y) = ((x - 0.5) * wide * bend(dice), (y - 0.5) * high * bend(dice));
            [x * cos - y * sin, x * sin + y * cos]
        });
        for (axis, size) in [(0, w), (1, h)] {
            let reach = corners.iter().map(|c| c[axis].abs()).fold(0.0, f64::max) * 1.06;
            let place = if reach * 2.0 < size {
                dice.between(reach, size - reach)
            } else {
                size / 2.0
            };
            for corner in &mut corners {
                corner[axis] += place;
            }
        }
        let shapes: Vec<([f64; 4], Color)> = (0..30)
            .map(|_| {
                let (x, y) = (dice.roll() * w, dice.roll() * h);
                let size = [dice.between(20.0, 250.0), dice.between(20.0, 250.0)];
                let color = [dice.roll(), dice.roll(), dice.roll()];
                ([x, y, x + size[0], y + size[1]], color)
            })
            .collect();
        let bright = self.stops.exp2();
        let light = self.light.map(|v| (v * bright).powf(1.0 / 2.2));
        let lattice = Lattice::new(&corners).expect("a chart");
        let patches = &self.patches;
        let reach = |axis: usize, sign: f64| {
            let values = corners.iter().map(|c| c[axis] * sign);
            (values.fold(f64::MIN, f64::max) + wide * 0.06) * sign
        };
        let (left, right) = (reach(0, -1.0), reach(0, 1.0));
        let (top, bottom) = (reach(1, -1.0), reach(1, 1.0));
        let mut pixels: Vec<Color> = (0..self.width * self.height)
            .map(|i| {
                let (x, y) = ((i % self.width) as f64, (i / self.width) as f64);
                let near = (left..=right).contains(&x) && (top..=bottom).contains(&y);
                let part = |dx: f64, dy: f64| -> Color {
                    let (x, y) = (x + dx, y + dy);
                    let [col, row] = match near {
                        true => lattice.inside([x, y]),
                        false => [-1.0; 2],
                    };
                    if (-0.12..6.12).contains(&col) && (-0.12..4.12).contains(&row) {
                        let (c, r) = (col.clamp(0.0, 5.999), row.clamp(0.0, 3.999));
                        let gap = [col - c.floor() - 0.5, row - r.floor() - 0.5];
                        if gap.iter().all(|g| g.abs() < 0.44) {
                            return patches[r as usize * COLUMNS + c as usize];
                        }
                        return [0.06; 3];
                    }
                    let hit = |s: &&([f64; 4], Color)| {
                        x >= s.0[0] && y >= s.0[1] && x < s.0[2] && y < s.0[3]
                    };
                    let ground = [0.45 + 0.3 * (x / w), 0.4 + 0.2 * (y / h), 0.35];
                    shapes.iter().rev().find(hit).map_or(ground, |s| s.1)
                };
                if !near {
                    let color = part(0.5, 0.5);
                    return std::array::from_fn(|c| (color[c] * light[c]).min(1.0));
                }
                let parts = [
                    part(0.25, 0.25),
                    part(0.75, 0.25),
                    part(0.25, 0.75),
                    part(0.75, 0.75),
                ];
                std::array::from_fn(|c| {
                    let mean = parts.iter().map(|p| p[c]).sum::<f64>() / 4.0;
                    (mean * light[c]).min(1.0)
                })
            })
            .collect();
        for _ in 0..self.blur {
            pixels = softer(&pixels, self.width);
        }
        let bytes = pixels
            .iter()
            .flat_map(|p| {
                p.map(|v| ((v + self.noise * dice.noise()).clamp(0.0, 1.0) * 255.0) as u8)
            })
            .collect();
        (bytes, corners)
    }
}

fn softer(pixels: &[Color], width: usize) -> Vec<Color> {
    let height = pixels.len() / width;
    (0..pixels.len())
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let near = |a: usize, most: usize| [a.saturating_sub(1), a, (a + 1).min(most - 1)];
            let mut sum = [0.0; 3];
            for v in near(y, height) {
                for u in near(x, width) {
                    for c in 0..3 {
                        sum[c] += pixels[v * width + u][c] / 9.0;
                    }
                }
            }
            sum
        })
        .collect()
}
