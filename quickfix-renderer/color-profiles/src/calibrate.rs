//! From the patches of a chart to the matrix of a camera.

use crate::color::{difference, lab, product, times, Color, Matrix, IDENTITY};
use crate::profile::shares;
use crate::reference::{Edition, PATCHES, WHITE};
use crate::solve::least_squares;
use serde::{Deserialize, Serialize};

/// Brightest to darkest, without white, which may be clipped, and black, which has glare.
const GRAYS: std::ops::Range<usize> = WHITE + 1..WHITE + 5;
/// Fewer patches do not say enough about six values.
const FEWEST: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    /// Shares of the other channels, see [`shares`]. Comes after the white balance.
    pub matrix: [f64; 6],
    /// Factors for red, green and blue that make the gray patches gray. Green is 1.
    pub white: Color,
    /// CIEDE2000 for each patch. None for those that were left out.
    pub differences: Vec<Option<f64>>,
    pub average: f64,
    pub worst: f64,
    /// The average with the white balance alone.
    pub before: f64,
    /// Linear colors after white balance and matrix, as bright as the reference.
    pub colors: Vec<Color>,
}

/// The factors that make the gray patches gray, of those that are not left out.
pub fn white_balance(measured: &[Color], edition: Edition, used: &[bool]) -> Option<Color> {
    let wanted = edition.linear();
    let mut factors: Vec<Color> = GRAYS
        .filter(|&i| used[i] && measured[i].iter().all(|v| *v > 1e-5))
        .map(|i| {
            let factor: Color = std::array::from_fn(|c| wanted[i][c] / measured[i][c]);
            factor.map(|f| f / factor[1])
        })
        .collect();
    let middle = factors.len() / 2;
    (!factors.is_empty()).then(|| {
        std::array::from_fn(|c| {
            factors.sort_by(|a, b| a[c].total_cmp(&b[c]));
            if factors.len() % 2 == 1 {
                factors[middle][c]
            } else {
                (factors[middle - 1][c] + factors[middle][c]) / 2.0
            }
        })
    })
}

/// `measured` are linear Rec. 2020 colors of the patches. Those that are not `used` are
/// left out, for example because they are clipped. None if there are too few.
pub fn calibrate(measured: &[Color], edition: Edition, used: &[bool]) -> Option<Calibration> {
    if measured.len() != PATCHES || used.len() != PATCHES {
        return None;
    }
    let places: Vec<usize> = (0..PATCHES).filter(|&i| used[i]).collect();
    if places.len() < FEWEST {
        return None;
    }
    let white = white_balance(measured, edition, used)?;
    let balanced: Vec<Color> = measured
        .iter()
        .map(|m| std::array::from_fn(|c| m[c] * white[c]))
        .collect();
    let balanced = &balanced;
    let wanted = edition.linear().map(lab);

    let solve = |with_matrix: bool| {
        let bright = |i: &usize| edition.linear()[*i][1] / balanced[*i][1].max(1e-6);
        let mut ratios: Vec<f64> = places.iter().map(bright).collect();
        ratios.sort_by(f64::total_cmp);
        let mut start = vec![ratios[ratios.len() / 2].log2()];
        if with_matrix {
            start.extend([0.0; 6]);
        }
        let colors = |x: &[f64]| {
            let matrix = x[1..].try_into().map_or(IDENTITY, shares);
            let bright = x[0].exp2();
            move |i: usize| times(&matrix, balanced[i].map(|v| v * bright))
        };
        let x = least_squares(start, places.len() * 3, 2.0, 60, |x| {
            let color = colors(x);
            let miss = |&i: &usize| {
                let seen = lab(color(i));
                std::array::from_fn::<f64, 3, _>(|c| seen[c] - wanted[i][c])
            };
            places.iter().flat_map(miss).collect()
        });
        let found: Vec<Color> = (0..PATCHES).map(colors(&x)).collect();
        (x, found)
    };
    let away = |colors: &[Color]| -> Vec<Option<f64>> {
        (0..PATCHES)
            .map(|i| used[i].then(|| difference(wanted[i], lab(colors[i]))))
            .collect()
    };
    let average = |d: &[Option<f64>]| d.iter().flatten().sum::<f64>() / places.len() as f64;
    let before = average(&away(&solve(false).1));
    let (x, colors) = solve(true);
    let differences = away(&colors);
    Some(Calibration {
        matrix: x[1..].try_into().ok()?,
        white,
        average: average(&differences),
        worst: differences.iter().flatten().copied().fold(0.0, f64::max),
        before,
        differences,
        colors,
    })
}

/// The matrix of one light, or between those of two, by the color temperature of the
/// photo. Lights are `(kelvin, matrix)`. Temperatures are mixed by their inverse, as in
/// DNG files, because that is how the colors change.
pub fn mix(lights: &[(f64, [f64; 6])], kelvin: Option<f64>) -> Option<[f64; 6]> {
    let mut lights: Vec<_> = lights.iter().filter(|l| l.0 > 0.0).collect();
    lights.sort_by(|a, b| a.0.total_cmp(&b.0));
    let last = lights.last()?;
    // Daylight fits best to a light that nobody knows.
    let Some(kelvin) = kelvin.filter(|k| *k > 0.0) else {
        return lights
            .iter()
            .min_by(|a, b| (a.0 - 5500.0).abs().total_cmp(&(b.0 - 5500.0).abs()))
            .map(|l| l.1);
    };
    let Some(above) = lights.iter().position(|l| l.0 >= kelvin) else {
        return Some(last.1);
    };
    if above == 0 {
        return Some(lights[0].1);
    }
    let (cold, warm) = (lights[above], lights[above - 1]);
    let share = (1.0 / kelvin - 1.0 / cold.0) / (1.0 / warm.0 - 1.0 / cold.0);
    // In steps, so that photos of a series share their grid.
    let share = (share * 16.0).round() / 16.0;
    Some(std::array::from_fn(|i| {
        warm.1[i] * share + cold.1[i] * (1.0 - share)
    }))
}

/// One calibration after another one, as a single one.
pub fn chained(first: [f64; 6], second: [f64; 6]) -> [f64; 6] {
    let m: Matrix = product(&shares(second), &shares(first));
    [m[0][1], m[0][2], m[1][0], m[1][2], m[2][0], m[2][1]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::inverse;

    fn seen_by(camera: [f64; 6], light: Color, bright: f64) -> Vec<Color> {
        let there = inverse(&shares(camera)).unwrap();
        let through = |c: Color| {
            let c = times(&there, c);
            std::array::from_fn(|i| (c[i] * light[i] * bright).max(1e-6))
        };
        Edition::Current.linear().map(through).to_vec()
    }

    #[test]
    fn a_camera_is_found_again() {
        let camera = [0.2, -0.08, 0.05, 0.1, -0.03, -0.12];
        let light = [0.6, 1.0, 1.7];
        let all = [true; PATCHES];
        let found = calibrate(&seen_by(camera, light, 0.4), Edition::Current, &all).unwrap();
        for (a, b) in found.matrix.iter().zip(camera) {
            assert!((a - b).abs() < 2e-3, "{:?}", found.matrix);
        }
        assert!(found.average < 0.1 && found.before > 1.0, "{found:?}");
    }

    #[test]
    fn a_covered_patch_does_little() {
        let camera = [0.2, -0.08, 0.05, 0.1, -0.03, -0.12];
        let mut measured = seen_by(camera, [1.0; 3], 0.5);
        measured[8] = [0.02, 0.02, 0.02];
        let found = calibrate(&measured, Edition::Current, &[true; PATCHES]).unwrap();
        for (a, b) in found.matrix.iter().zip(camera) {
            assert!((a - b).abs() < 0.03, "{:?}", found.matrix);
        }
        assert!(found.differences[8].unwrap() > 20.0);
    }

    #[test]
    fn too_few_patches_are_refused() {
        let mut used = [false; PATCHES];
        used[..11].fill(true);
        assert!(calibrate(&seen_by([0.0; 6], [1.0; 3], 1.0), Edition::Current, &used).is_none());
        assert!(calibrate(&[], Edition::Current, &used).is_none());
    }

    #[test]
    fn lights_are_mixed_by_temperature() {
        let lights = [(6500.0, [0.0; 6]), (2850.0, [1.0; 6])];
        assert_eq!(mix(&lights, Some(9000.0)), Some([0.0; 6]));
        assert_eq!(mix(&lights, Some(2000.0)), Some([1.0; 6]));
        assert_eq!(mix(&lights, None), Some([0.0; 6]));
        let middle = mix(&lights, Some(4000.0)).unwrap()[0];
        assert!((0.4..0.6).contains(&middle), "{middle}");
        assert_eq!(mix(&[], Some(5000.0)), None);
    }

    #[test]
    fn two_calibrations_are_one() {
        let (a, b) = (
            [0.2, 0.0, 0.1, 0.0, 0.0, 0.1],
            [0.0, 0.3, 0.0, 0.1, 0.2, 0.0],
        );
        let color = [0.3, 0.5, 0.1];
        let one = times(&shares(chained(a, b)), color);
        let two = times(&shares(b), times(&shares(a), color));
        for (x, y) in one.iter().zip(two) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
