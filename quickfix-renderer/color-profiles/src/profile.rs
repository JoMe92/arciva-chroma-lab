//! How the linear colors of a photo become a picture.
//!
//! The steps are: exposure and white balance, calibration of the camera, matrix, a tone
//! curve for each channel, corrections that depend on the hue, and toning of gray. As
//! that is too slow for each pixel, it is calculated once for a [`Grid`] of colors.

use crate::color::{decode, encode, product, times, Color, Matrix, IDENTITY, REC2020_TO_SRGB};
use serde::{Deserialize, Serialize};

pub const GRAY: f64 = 0.18;
/// Of the tone curves, around middle gray.
pub const STOPS: [f64; 15] = [
    -9.0, -7.0, -5.5, -4.25, -3.25, -2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25, 3.0, 4.0, 5.5,
];
pub const TERMS: usize = 9;
/// Colors per side of the grid.
const SIDE: usize = 57;

const SRGB_TO_LMS: Matrix = [
    [0.412_221_470_8, 0.536_332_536_3, 0.051_445_992_9],
    [0.211_903_498_2, 0.680_699_545_1, 0.107_396_956_6],
    [0.088_302_461_9, 0.281_718_837_6, 0.629_978_700_5],
];
const LMS_TO_LAB: Matrix = [
    [0.210_454_255_3, 0.793_617_785, -0.004_072_046_8],
    [1.977_998_495_1, -2.428_592_205, 0.450_593_709_9],
    [0.025_904_037_1, 0.782_771_766_2, -0.808_675_766],
];
const LAB_TO_LMS: Matrix = [
    [1.0, 0.396_337_777_4, 0.215_803_757_3],
    [1.0, -0.105_561_345_8, -0.063_854_172_8],
    [1.0, -0.089_484_177_5, -1.291_485_548],
];
const LMS_TO_SRGB: Matrix = [
    [4.076_741_662_1, -3.307_711_591_3, 0.230_969_929_2],
    [-1.268_438_004_6, 2.609_757_401_1, -0.341_319_396_5],
    [-0.004_196_086_3, -0.703_418_614_7, 1.707_614_701],
];

/// The values of a profile. All but the curve may be left out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Look {
    /// Encoded sRGB at [`STOPS`].
    pub curve: [f64; STOPS.len()],
    /// Stops by which red and blue are brighter than green, for films in light they were
    /// not made for.
    #[serde(default)]
    pub cast: [f64; 2],
    /// Shares of the other two channels, so that gray stays gray.
    #[serde(default)]
    pub matrix: [f64; 6],
    /// Only for black and white.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix: Option<Color>,
    #[serde(default)]
    pub chroma: [f64; TERMS],
    #[serde(default)]
    pub chroma_tilt: [f64; TERMS],
    #[serde(default)]
    pub hue: [f64; TERMS],
    #[serde(default)]
    pub hue_tilt: [f64; TERMS],
    #[serde(default)]
    pub light: [f64; TERMS],
    #[serde(default)]
    pub toning: [f64; 6],
}

/// The matrix of six shares. Its rows add up to 1.
pub fn shares([a, b, c, d, e, f]: [f64; 6]) -> Matrix {
    [
        [1.0 - a - b, a, b],
        [c, 1.0 - c - d, d],
        [e, f, 1.0 - e - f],
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// OkLab of linear sRGB.
pub(crate) fn oklab(rgb: Color) -> Color {
    times(&LMS_TO_LAB, times(&SRGB_TO_LMS, rgb).map(f64::cbrt))
}

/// Linear sRGB of OkLab.
pub(crate) fn from_oklab(lab: Color) -> Color {
    times(&LMS_TO_SRGB, times(&LAB_TO_LMS, lab).map(|v| v * v * v))
}

/// 1, cos h, sin h, cos 2h, sin 2h, ...
fn waves(hue: f64) -> [f64; TERMS] {
    let (mut result, (sin, cos)) = ([1.0; TERMS], hue.sin_cos());
    let (mut s, mut c) = (sin, cos);
    for pair in result[1..].as_chunks_mut::<2>().0 {
        (pair[0], pair[1]) = (c, s);
        (s, c) = (s * cos + c * sin, c * cos - s * sin);
    }
    result
}

/// A look that is ready to be applied to many colors.
pub struct Ready<'a> {
    look: &'a Look,
    slopes: [f64; STOPS.len()],
    matrix: Matrix,
}

impl Look {
    /// A tone curve and nothing else, for colors as they are.
    pub fn faithful(curve: [f64; STOPS.len()]) -> Self {
        Self {
            curve,
            cast: [0.0; 2],
            matrix: [0.0; 6],
            mix: None,
            chroma: [0.0; TERMS],
            chroma_tilt: [0.0; TERMS],
            hue: [0.0; TERMS],
            hue_tilt: [0.0; TERMS],
            light: [0.0; TERMS],
            toning: [0.0; 6],
        }
    }

    /// With the `calibration` of the camera, see [`shares`].
    pub fn ready(&self, calibration: Option<[f64; 6]>) -> Ready<'_> {
        let own = match self.mix {
            Some(mix) => [mix; 3],
            None => shares(self.matrix),
        };
        let mut cast = IDENTITY;
        cast[0][0] = self.cast[0].exp2();
        cast[2][2] = self.cast[1].exp2();
        let before = calibration.map_or(IDENTITY, shares);
        Ready {
            look: self,
            slopes: slopes(&self.curve),
            matrix: product(&own, &product(&cast, &before)),
        }
    }

    /// Whether all numbers are usable. Look at those that come from outside.
    pub fn is_valid(&self) -> bool {
        let ranges: [(&[f64], f64); 8] = [
            (&self.cast, 6.0),
            (&self.matrix, 5.0),
            (&self.chroma, 5.0),
            (&self.chroma_tilt, 5.0),
            (&self.hue, 5.0),
            (&self.hue_tilt, 5.0),
            (&self.light, 5.0),
            (&self.toning, 1.0),
        ];
        let within = |values: &[f64], most: f64| values.iter().all(|v| v.abs() <= most);
        ranges.iter().all(|(values, most)| within(values, *most))
            && self.mix.is_none_or(|mix| within(&mix, 5.0))
            && self.curve.iter().all(|v| (0.0..=1.0).contains(v))
            && self.curve.windows(2).all(|pair| pair[0] <= pair[1])
    }
}

/// Slopes of a monotone cubic curve (Fritsch-Carlson, harmonic mean).
fn slopes(curve: &[f64; STOPS.len()]) -> [f64; STOPS.len()] {
    let last = STOPS.len() - 1;
    let h: [f64; STOPS.len() - 1] = std::array::from_fn(|i| STOPS[i + 1] - STOPS[i]);
    let d: [f64; STOPS.len() - 1] = std::array::from_fn(|i| (curve[i + 1] - curve[i]) / h[i]);
    std::array::from_fn(|i| match i {
        0 => d[0],
        _ if i == last => d[last - 1],
        _ if d[i - 1] * d[i] <= 0.0 => 0.0,
        _ => {
            let (w1, w2) = (2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]);
            (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        }
    })
}

impl Ready<'_> {
    /// Encoded brightness of a gray with this linear value.
    pub fn tone(&self, linear: f64) -> f64 {
        let (curve, slopes) = (&self.look.curve, &self.slopes);
        let last = STOPS.len() - 1;
        let s = (linear.max(1e-9) / GRAY).log2();
        let s = s.clamp(STOPS[0], STOPS[last]);
        let i = (1..last).take_while(|&i| STOPS[i] <= s).count();
        let h = STOPS[i + 1] - STOPS[i];
        let t = (s - STOPS[i]) / h;
        let u = 1.0 - t;
        (1.0 + 2.0 * t) * u * u * curve[i]
            + t * u * u * h * slopes[i]
            + t * t * (3.0 - 2.0 * t) * curve[i + 1]
            - t * t * u * h * slopes[i + 1]
    }

    /// OkLab of linear Rec. 2020 in which middle gray is 0.18.
    pub(crate) fn seen(&self, rgb: Color) -> Color {
        let look = self.look;
        let mixed = times(&self.matrix, rgb).map(|v| v.max(0.0));
        let shown = mixed.map(|v| decode(self.tone(v)));
        let [mut light, mut a, mut b] = oklab(times(&REC2020_TO_SRGB, shown));
        if look.mix.is_some() {
            (a, b) = (0.0, 0.0);
        } else {
            let (chroma, hue) = (a.hypot(b), b.atan2(a));
            let (w, tilt) = (waves(hue), 2.0 * light - 1.0);
            let change = dot(&w, &look.chroma) + tilt * dot(&w, &look.chroma_tilt);
            let hue = hue + dot(&w, &look.hue) + tilt * dot(&w, &look.hue_tilt);
            let chroma_shown = chroma * change.clamp(-3.0, 1.5).exp();
            light += chroma * dot(&w, &look.light);
            (a, b) = (chroma_shown * hue.cos(), chroma_shown * hue.sin());
        }
        // Shadows, middle and highlights; black and white stay clean.
        let t = light.clamp(0.0, 1.0);
        let u = 1.0 - t;
        let parts = [
            t * u * u * u * 9.4815,
            6.0 * t * t * u * u * 2.6667,
            t * t * t * u * 9.4815,
        ];
        a += dot(&parts, &look.toning[..3]);
        b += dot(&parts, &look.toning[3..]);
        [light, a, b]
    }

    /// Encoded sRGB. Colors that sRGB does not have get paler instead of changing their
    /// hue.
    pub fn shown(&self, rgb: Color) -> Color {
        let [light, a, b] = self.seen(rgb);
        let light = light.clamp(0.0, 1.0);
        let at = |share: f64| from_oklab([light, a * share, b * share]);
        let fits = |c: &Color| c.iter().all(|v| (-0.0005..=1.0005).contains(v));
        let mut color = at(1.0);
        if !fits(&color) {
            let (mut low, mut high) = (0.0, 1.0);
            for _ in 0..12 {
                let middle = (low + high) / 2.0;
                if fits(&at(middle)) {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            color = at(low);
        }
        color.map(|v| encode(v).clamp(0.0, 1.0))
    }

    /// The linear value of the gray that is shown with this brightness.
    pub fn light_of(&self, shown: f64) -> f64 {
        // The curve always rises, so halving finds it.
        let (mut low, mut high) = (STOPS[0], STOPS[STOPS.len() - 1]);
        for _ in 0..24 {
            let middle = (low + high) / 2.0;
            if self.tone(GRAY * middle.exp2()) < shown {
                low = middle;
            } else {
                high = middle;
            }
        }
        GRAY * low.exp2()
    }
}

/// A look for a grid of colors, whose axes are stops of light.
pub struct Grid(Vec<[f32; 3]>);

/// Where the 65536 values of a channel are on an axis of the grid.
pub type Axis = Vec<f32>;

impl Grid {
    pub fn new(look: &Look, calibration: Option<[f64; 6]>) -> Self {
        let ready = look.ready(calibration);
        let range = STOPS[STOPS.len() - 1] - STOPS[0];
        let level: Vec<f64> = (0..SIDE)
            .map(|i| match i {
                0 => 0.0,
                _ => GRAY * (STOPS[0] + range * i as f64 / (SIDE - 1) as f64).exp2(),
            })
            .collect();
        Self(crate::each(SIDE * SIDE * SIDE, |i| {
            let rgb = [i / SIDE / SIDE, i / SIDE % SIDE, i % SIDE].map(|at| level[at]);
            ready.shown(rgb).map(|v| v as f32)
        }))
    }

    /// `white` is the value that is the white of the sensor. `exposure` are the stops that
    /// make the photo as bright as intended, and `balance` the factors for red, green and
    /// blue that turn gray things gray.
    pub fn axes(white: f64, exposure: f64, balance: Color) -> [Axis; 3] {
        let range = STOPS[STOPS.len() - 1] - STOPS[0];
        balance.map(|factor| {
            let scale = exposure.exp2() * factor / white / GRAY;
            (0..=u16::MAX)
                .map(|v| {
                    let stops = (v as f64 * scale).max(1e-9).log2();
                    (((stops - STOPS[0]) / range).clamp(0.0, 1.0) * (SIDE - 1) as f64) as f32
                })
                .collect()
        })
    }

    /// Encoded sRGB, between the four closest colors of the grid (tetrahedral), so that
    /// gray stays gray.
    #[inline]
    pub fn at(&self, position: [f32; 3]) -> [f32; 3] {
        tetrahedral(&self.0, SIDE, position)
    }
}

/// Reads a cube of `side` colors per axis, the last axis fastest.
#[inline]
pub(crate) fn tetrahedral(cube: &[[f32; 3]], side: usize, position: [f32; 3]) -> [f32; 3] {
    let cell = position.map(|v| (v as usize).min(side - 2));
    let part: [f32; 3] = std::array::from_fn(|i| position[i] - cell[i] as f32);
    let start = (cell[0] * side + cell[1]) * side + cell[2];
    let step = [side * side, side, 1];
    let [r, g, b] = part;
    let [first, second, third] = if r >= g {
        if g >= b {
            [0, 1, 2]
        } else if r >= b {
            [0, 2, 1]
        } else {
            [2, 0, 1]
        }
    } else if b >= g {
        [2, 1, 0]
    } else if b >= r {
        [1, 2, 0]
    } else {
        [1, 0, 2]
    };
    let corners = [
        &cube[start],
        &cube[start + step[first]],
        &cube[start + step[first] + step[second]],
        &cube[start + step[0] + step[1] + step[2]],
    ];
    let weights = [
        1.0 - part[first],
        part[first] - part[second],
        part[second] - part[third],
        part[third],
    ];
    std::array::from_fn(|c| {
        corners[0][c] * weights[0]
            + corners[1][c] * weights[1]
            + corners[2][c] * weights[2]
            + corners[3][c] * weights[3]
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The standard profile of Arciva.
    pub(crate) fn standard() -> Look {
        serde_json::from_str(include_str!("../tests/standard.json")).unwrap()
    }

    fn close(a: Color, b: Color, most: f64) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= most)
    }

    #[test]
    fn calibration_comes_before_the_look() {
        let look = standard();
        let calibration = [0.1, -0.05, 0.02, 0.03, -0.08, 0.04];
        let color = [0.3, 0.2, 0.1];
        let calibrated = times(&shares(calibration), color);
        let a = look.ready(Some(calibration)).shown(color);
        assert!(close(a, look.ready(None).shown(calibrated), 1e-9));
    }

    #[test]
    fn gray_stays_gray() {
        let look = Look::faithful(standard().curve);
        let ready = look.ready(Some([0.3, -0.1, 0.05, 0.1, 0.0, -0.2]));
        for light in [0.01, 0.18, 0.6] {
            let [r, g, b] = ready.shown([light; 3]);
            assert!((r - g).abs() < 2e-3 && (b - g).abs() < 2e-3, "{r} {g} {b}");
            assert!((g - ready.tone(light)).abs() < 2e-3);
            assert!((ready.light_of(ready.tone(light)) / light - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn the_grid_shows_the_same() {
        let look = standard();
        let calibration = Some([0.25, -0.1, 0.05, 0.1, 0.02, -0.15]);
        let (grid, ready) = (Grid::new(&look, calibration), look.ready(calibration));
        let balance = [1.2, 1.0, 0.8];
        let axes = Grid::axes(65535.0, 1.0, balance);
        for rgb in [
            [9000u16, 8000, 6000],
            [2000, 9000, 1500],
            [30000, 6000, 4000],
        ] {
            let position = std::array::from_fn(|i| axes[i][rgb[i] as usize]);
            let exact = ready.shown(std::array::from_fn(|i| {
                rgb[i] as f64 / 65535.0 * 2.0 * balance[i]
            }));
            let shown = grid.at(position).map(f64::from);
            assert!(close(shown, exact, 0.01), "{shown:?} {exact:?}");
        }
    }

    #[test]
    fn a_cast_makes_red_brighter() {
        let look = Look {
            cast: [0.5, -0.5],
            ..Look::faithful(standard().curve)
        };
        let [r, g, b] = look.ready(None).shown([0.18; 3]);
        assert!(r > g + 0.05 && b < g - 0.05);
    }

    #[test]
    fn unusable_values_are_noticed() {
        let mut look = standard();
        assert!(look.is_valid());
        look.curve[3] = f64::NAN;
        assert!(!look.is_valid());
        let mut look = standard();
        look.hue[2] = 1e9;
        assert!(!look.is_valid());
    }
}
