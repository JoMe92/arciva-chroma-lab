//! Lookup tables: reading and writing files, and calculating tables from a profile.
//!
//! All tables take encoded sRGB from 0 to 1 and return the same, whatever the file they
//! came from looks like.

use crate::color::{decode, times, Color, Matrix, SRGB_TO_REC2020};
use crate::profile::{tetrahedral, Look};
use crate::solve::linear;
use std::fmt::Write;

/// Finer tables look the same, but take long to load.
pub const LARGEST: usize = 65;
/// Of files, before they are reduced.
const LARGEST_READ: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    size: usize,
    /// Red changes fastest, as in .cube files.
    colors: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// This is no lookup table, or of a kind that is not supported.
    Unknown,
    /// The file ends early, or has more colors than it says.
    Count,
    /// A line is not readable, or a number is not usable.
    Number,
    TooLarge,
}

/// What a table made of a profile is applied to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// Finished pictures as the standard profile makes them. What it has cut off cannot
    /// come back, so this is close and not exact.
    Picture,
    /// Finished pictures as they are, for profiles that were made from such pictures.
    Direct,
    /// Footage in ACEScct, for video and grading programs.
    AcesCct,
}

const AP1_TO_REC2020: Matrix = [
    [1.025_824_75, -0.020_053_19, -0.005_771_56],
    [-0.002_234_37, 1.004_586_5, -0.002_352_13],
    [-0.005_013_35, -0.025_290_07, 1.030_303_42],
];

impl Table {
    /// The table of a function of encoded sRGB.
    pub fn new(size: usize, color: impl Fn(Color) -> Color + Sync) -> Self {
        assert!((2..=LARGEST_READ).contains(&size));
        let colors = crate::each(size * size * size, |i| {
            let place = [i % size, i / size % size, i / size / size];
            color(place.map(|v| v as f64 / (size - 1) as f64)).map(|v| usable(v) as f32)
        });
        Self { size, colors }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// The colors, of which red changes fastest.
    pub fn colors(&self) -> &[[f32; 3]] {
        &self.colors
    }

    /// Between the four closest colors.
    pub fn at(&self, [r, g, b]: Color) -> Color {
        let scale = (self.size - 1) as f64;
        let place = [b, g, r].map(|v| (usable(v) * scale) as f32);
        tetrahedral(&self.colors, self.size, place).map(f64::from)
    }

    /// With at most `most` colors per side.
    pub fn at_most(self, most: usize) -> Self {
        if self.size <= most {
            return self;
        }
        Self::new(most, |c| self.at(c))
    }

    /// From colors in the order of a .cube file.
    pub fn from_colors(colors: Vec<[f32; 3]>) -> Result<Self, Fault> {
        let size = (colors.len() as f64).cbrt().round() as usize;
        if size < 2 || size.pow(3) != colors.len() {
            return Err(Fault::Count);
        }
        if size > LARGEST_READ {
            return Err(Fault::TooLarge);
        }
        if colors.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Fault::Number);
        }
        let colors = colors.into_iter().map(|c| c.map(|v| v.clamp(0.0, 1.0)));
        Ok(Self {
            size,
            colors: colors.collect(),
        })
    }

    /// The colors as 32 bit floats, little endian, and nothing else.
    pub fn bytes(&self) -> Vec<u8> {
        let values = self.colors.iter().flatten();
        values.flat_map(|v| v.to_le_bytes()).collect()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Fault> {
        if !bytes.len().is_multiple_of(12) {
            return Err(Fault::Count);
        }
        let values = bytes.as_chunks::<4>().0.iter();
        let values: Vec<f32> = values.map(|b| f32::from_le_bytes(*b)).collect();
        Self::from_colors(values.as_chunks::<3>().0.to_vec())
    }

    /// Reads a .cube or .3dl file.
    pub fn from_text(text: &str) -> Result<Self, Fault> {
        let table = match text.contains("LUT_3D_SIZE") || text.contains("LUT_1D_SIZE") {
            true => cube(text)?,
            false => three_dl(text)?,
        };
        Ok(table.at_most(LARGEST))
    }

    /// Reads a HaldCLUT picture, whose colors are encoded values from 0 to 1.
    pub fn from_hald(width: usize, height: usize, pixels: Vec<[f32; 3]>) -> Result<Self, Fault> {
        let level = (width as f64).cbrt().round() as usize;
        if width != height || level < 2 || level.pow(3) != width {
            return Err(Fault::Unknown);
        }
        Ok(Self::from_colors(pixels)?.at_most(LARGEST))
    }

    pub fn cube(&self, title: &str) -> String {
        let title: String = title
            .chars()
            .filter(|c| !c.is_control() && *c != '"')
            .collect();
        let mut text = format!("TITLE \"{title}\"\nLUT_3D_SIZE {}\n", self.size);
        for [r, g, b] in &self.colors {
            // Writing to a string cannot fail.
            let _ = writeln!(text, "{r:.6} {g:.6} {b:.6}");
        }
        text
    }

    /// The table of a profile. `standard` is the profile of the pictures it is meant for,
    /// `stops` make the colors brighter before the profile.
    pub fn of_look(look: &Look, input: Input, standard: &Look, size: usize, stops: f64) -> Self {
        let look = look.ready(None);
        let bright = stops.exp2();
        let shown = |light: Color| look.shown(light.map(|v| v.max(0.0) * bright));
        match input {
            Input::Direct => Self::new(size, |c| shown(times(&SRGB_TO_REC2020, c.map(decode)))),
            Input::AcesCct => {
                Self::new(size, |c| shown(times(&AP1_TO_REC2020, c.map(from_acescct))))
            }
            Input::Picture => {
                let before = standard.ready(None);
                Self::new(size, |c| shown(undone(&before, c)))
            }
        }
    }
}

fn usable(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn from_acescct(v: f64) -> f64 {
    if v <= 0.155_251_141_552_511 {
        (v - 0.072_905_534_195_835_5) / 10.540_237_741_654_5
    } else {
        (v * 17.52 - 9.72).exp2()
    }
}

/// The linear color that this look shows as `goal`.
fn undone(look: &crate::profile::Ready, goal: Color) -> Color {
    // The tone curve alone is a good start. The rest is found in stops.
    let gray = goal.map(|v| look.light_of(v));
    let mut stops = gray.map(|v| v.max(1e-6).log2());
    let light = |stops: &Color| stops.map(f64::exp2);
    // The look before it is limited to sRGB, as nothing can be learned beyond that.
    let miss = |stops: &Color| -> Color {
        let seen = crate::profile::from_oklab(look.seen(light(stops)));
        let shown = seen.map(|v| {
            if v < 0.0 {
                v * 12.92
            } else {
                crate::color::encode(v)
            }
        });
        std::array::from_fn(|c| shown[c] - goal[c])
    };
    let size = |m: &Color| m.iter().map(|v| v * v).sum::<f64>();
    let (mut now, mut damping) = (miss(&stops), 1e-3);
    for _ in 0..12 {
        if size(&now) < 1e-7 {
            break;
        }
        let slopes: [Color; 3] = std::array::from_fn(|i| {
            let mut near = stops;
            near[i] += 1e-4;
            let there = miss(&near);
            std::array::from_fn(|c| (there[c] - now[c]) / 1e-4)
        });
        let dot = |a: &Color, b: &Color| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut better = false;
        for _ in 0..4 {
            let mut a = vec![0.0; 9];
            for i in 0..3 {
                for k in 0..3 {
                    a[i * 3 + k] = dot(&slopes[i], &slopes[k]);
                }
                a[i * 4] += damping;
            }
            let b = slopes.iter().map(|s| dot(s, &now)).collect();
            if let Some(change) = linear(a, b) {
                let tried: Color =
                    std::array::from_fn(|i| (stops[i] - change[i]).clamp(-14.0, 4.0));
                let there = miss(&tried);
                if size(&there) < size(&now) {
                    (stops, now, damping, better) = (tried, there, damping / 5.0, true);
                    break;
                }
            }
            damping *= 8.0;
        }
        if !better {
            break;
        }
    }
    light(&stops)
}

fn numbers(line: &str) -> Option<Vec<f64>> {
    let read = |v: &str| v.parse::<f64>().ok().filter(|v| v.is_finite());
    line.split_whitespace().map(read).collect()
}

/// Reads .cube files with a table, a curve per channel, or a curve before a table.
fn cube(text: &str) -> Result<Table, Fault> {
    let (mut curve, mut side) = (0usize, 0usize);
    let (mut low, mut high) = ([0.0; 3], [1.0; 3]);
    let (mut curve_range, mut side_range) = (None, None);
    let mut colors: Vec<Color> = Vec::new();
    for line in text.lines() {
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let values = || numbers(rest).ok_or(Fault::Number);
        let three = || -> Result<Color, Fault> { values()?.try_into().map_err(|_| Fault::Number) };
        let two = || -> Result<[f64; 2], Fault> { values()?.try_into().map_err(|_| Fault::Number) };
        let count = |most: usize| match rest.trim().parse::<usize>() {
            Ok(n) if n > most => Err(Fault::TooLarge),
            Ok(n) if n >= 2 => Ok(n),
            _ => Err(Fault::Number),
        };
        match word {
            "TITLE" => {}
            "LUT_1D_SIZE" => curve = count(65536)?,
            "LUT_3D_SIZE" => side = count(LARGEST_READ)?,
            "DOMAIN_MIN" => low = three()?,
            "DOMAIN_MAX" => high = three()?,
            "LUT_1D_INPUT_RANGE" => curve_range = Some(two()?),
            "LUT_3D_INPUT_RANGE" => side_range = Some(two()?),
            // Some programs add words of their own.
            _ if word.starts_with(|c: char| c.is_ascii_alphabetic()) => {}
            _ => {
                let color = numbers(line).and_then(|v| v.try_into().ok());
                colors.push(color.ok_or(Fault::Number)?);
                if colors.len() > curve + side.pow(3) {
                    return Err(Fault::Count);
                }
            }
        }
    }
    if colors.len() != curve + side.pow(3) || colors.is_empty() {
        return Err(Fault::Count);
    }
    let range = |own: Option<[f64; 2]>| own.map_or((low, high), |[a, b]| ([a; 3], [b; 3]));
    let share = |c: Color, (low, high): (Color, Color)| -> Color {
        std::array::from_fn(|i| usable((c[i] - low[i]) / (high[i] - low[i])))
    };
    let (curve_range, side_range) = (range(curve_range), range(side_range));
    if [curve_range, side_range]
        .iter()
        .any(|(a, b)| (0..3).any(|i| b[i] <= a[i]))
    {
        return Err(Fault::Number);
    }
    let table = colors.split_off(curve);
    let curved = |c: Color| -> Color {
        if curve == 0 {
            return c;
        }
        let c = share(c, curve_range);
        std::array::from_fn(|i| {
            let place = c[i] * (curve - 1) as f64;
            let cell = (place as usize).min(curve - 2);
            let part = place - cell as f64;
            colors[cell][i] * (1.0 - part) + colors[cell + 1][i] * part
        })
    };
    if side == 0 {
        return Ok(Table::new(LARGEST, curved));
    }
    let plain = Table::from_colors(table.iter().map(|c| c.map(|v| v as f32)).collect())?;
    if curve == 0 && side_range == ([0.0; 3], [1.0; 3]) {
        return Ok(plain);
    }
    // A curve needs more steps than the table behind it.
    let size = if curve > 0 {
        LARGEST
    } else {
        side.min(LARGEST)
    };
    Ok(Table::new(size, |c| plain.at(share(curved(c), side_range))))
}

/// Reads .3dl files. Their numbers are whole, and blue changes fastest.
fn three_dl(text: &str) -> Result<Table, Fault> {
    let mut mesh: Vec<f64> = Vec::new();
    let mut bits = None;
    let mut colors: Vec<Color> = Vec::new();
    for line in text.lines() {
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with(['#', '<']) {
            continue;
        }
        if line.starts_with(|c: char| c.is_ascii_alphabetic()) {
            let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            if word.eq_ignore_ascii_case("mesh") {
                bits = numbers(rest).and_then(|v| v.get(1).copied());
            }
            continue;
        }
        let values = numbers(line).ok_or(Fault::Unknown)?;
        match <[f64; 3]>::try_from(values) {
            Ok(color) => colors.push(color),
            Err(values) if mesh.is_empty() && colors.is_empty() => mesh = values,
            Err(_) => return Err(Fault::Unknown),
        }
        if colors.len() > LARGEST_READ.pow(3) {
            return Err(Fault::TooLarge);
        }
    }
    let side = |count: usize| (count as f64).cbrt().round() as usize;
    // Three steps look like a color.
    if mesh.is_empty() && colors.len() == 28 {
        mesh = colors.remove(0).to_vec();
    }
    let size = side(colors.len());
    if size < 2 {
        return Err(Fault::Unknown);
    }
    if size.pow(3) != colors.len() {
        return Err(Fault::Count);
    }
    let last = mesh.last().copied().unwrap_or(0.0);
    let even = |(i, v): (usize, &f64)| (v / last - i as f64 / (mesh.len() - 1) as f64).abs() < 0.02;
    if !mesh.is_empty() && (mesh.len() != size || !mesh.iter().enumerate().all(even)) {
        return Err(Fault::Unknown);
    }
    let most = colors.iter().flatten().copied().fold(0.0, f64::max);
    let white = match bits.filter(|b| (8.0..=16.0).contains(b)) {
        Some(bits) => bits.exp2() - 1.0,
        // Bright tables do not have to reach white, but come close to it.
        None => [1.0, 255.0, 1023.0, 4095.0, 16383.0, 65535.0]
            .into_iter()
            .find(|w| most <= w * 1.001)
            .ok_or(Fault::Number)?,
    };
    let sorted = (0..colors.len()).map(|i| {
        let (r, g, b) = (i % size, i / size % size, i / size / size);
        colors[(r * size + g) * size + b].map(|v| (v / white) as f32)
    });
    Table::from_colors(sorted.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::tests::standard;

    fn close(a: Color, b: Color, most: f64) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= most)
    }

    const COLOR: Color = [0.7, 0.4, 0.2];

    #[test]
    fn a_table_survives_its_file() {
        let table = Table::new(9, |[r, g, b]| [r * r, g, 1.0 - b]);
        let text = table.cube("My \"look\"\n");
        assert!(text.starts_with("TITLE \"My look\"\nLUT_3D_SIZE 9\n"));
        let read = Table::from_text(&text).unwrap();
        assert!(close(read.at(COLOR), table.at(COLOR), 1e-5));
        assert!(close(table.at([0.5, 0.25, 0.0]), [0.25, 0.25, 1.0], 1e-6));
        assert_eq!(Table::from_bytes(&table.bytes()).unwrap(), table);
    }

    #[test]
    fn curves_and_ranges_are_read() {
        let curve = "LUT_1D_SIZE 3\n0 0 0\n0.25 0.5 0.5\n1 1 0.5\n";
        let table = Table::from_text(curve).unwrap();
        assert!(close(table.at([0.5, 0.5, 1.0]), [0.25, 0.5, 0.5], 1e-5));

        let cube = |head: &str| {
            let mut text = format!("# made by hand\r\n{head}\r\nLUT_3D_SIZE 2\r\n");
            for i in 0..8 {
                text += &format!("{} {} {}\r\n", i & 1, i >> 1 & 1, i >> 2);
            }
            Table::from_text(&text)
        };
        assert!(close(cube("").unwrap().at(COLOR), COLOR, 1e-6));
        let wide = cube("DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2").unwrap();
        assert!(close(wide.at([1.0; 3]), [0.5; 3], 1e-6));
        let both = "LUT_3D_INPUT_RANGE 0.0 1.0\nLUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE 0 1";
        // The curve comes first in the file, so that this one has too few colors.
        assert_eq!(cube(both), Err(Fault::Count));
    }

    #[test]
    fn a_curve_before_a_table_is_read() {
        let mut text = "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n1 1 1\n0 0 0\n".to_string();
        for i in 0..8 {
            text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2);
        }
        let table = Table::from_text(&text).unwrap();
        assert!(close(table.at(COLOR), COLOR.map(|v| 1.0 - v), 1e-5));
    }

    #[test]
    fn whole_numbers_are_read() {
        let mut text = "0 512 1023\n".to_string();
        for i in 0..27 {
            let v = [i / 9, i / 3 % 3, i % 3].map(|v| [0, 2048, 4095][v]);
            text += &format!("{} {} {}\n", v[0], v[1], v[2]);
        }
        let table = Table::from_text(&text).unwrap();
        assert!(close(table.at(COLOR), COLOR, 1e-3), "{:?}", table.at(COLOR));
    }

    #[test]
    fn a_picture_is_read() {
        let pixel = |i: usize| [i % 4, i / 4 % 4, i / 16].map(|v| v as f32 / 3.0);
        let table = Table::from_hald(8, 8, (0..64).map(pixel).collect()).unwrap();
        assert!(close(table.at(COLOR), COLOR, 1e-5));
        let photo = Table::from_hald(10, 8, vec![[0.0; 3]; 80]);
        assert_eq!(photo, Err(Fault::Unknown));
    }

    #[test]
    fn broken_files_are_refused() {
        for (text, fault) in [
            ("", Fault::Unknown),
            ("hello world", Fault::Unknown),
            ("LUT_3D_SIZE 2\n0 0 0\n", Fault::Count),
            ("LUT_3D_SIZE 9999\n", Fault::TooLarge),
            ("LUT_3D_SIZE 2\n0 0 zero\n", Fault::Number),
            ("LUT_3D_SIZE 2\n0 0 NaN\n", Fault::Number),
            (
                "LUT_1D_SIZE 2\nDOMAIN_MAX 0 0 0\n0 0 0\n1 1 1\n",
                Fault::Number,
            ),
            ("1 2 3 4\n5 6\n", Fault::Unknown),
        ] {
            assert_eq!(Table::from_text(text), Err(fault), "{text}");
        }
        assert_eq!(Table::from_bytes(&[0; 13]), Err(Fault::Count));
    }

    #[test]
    fn the_standard_look_is_undone() {
        // On a picture that already has it, the table of the standard does nothing.
        let look = standard();
        let table = Table::of_look(&look, Input::Picture, &look, 17, 0.0);
        for color in [COLOR, [0.5; 3], [0.2, 0.3, 0.6], [0.3, 0.55, 0.25]] {
            assert!(
                close(table.at(color), color, 0.012),
                "{color:?} {:?}",
                table.at(color)
            );
        }
    }

    #[test]
    fn footage_gets_the_look() {
        let look = standard();
        let table = Table::of_look(&look, Input::AcesCct, &look, 33, 0.0);
        let gray = ((0.18f64).log2() + 9.72) / 17.52;
        let shown = look.ready(None).shown([0.18; 3]);
        assert!(close(table.at([gray; 3]), shown, 0.01));
        let direct = Table::of_look(&look, Input::Direct, &look, 33, 0.0);
        assert!(close(
            direct.at([0.0; 3]),
            look.ready(None).shown([0.0; 3]),
            1e-6
        ));
    }
}
