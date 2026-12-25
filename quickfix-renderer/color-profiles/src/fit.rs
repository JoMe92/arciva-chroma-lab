//! From pairs of the same chart, once seen by the camera and once as the picture that is
//! wanted, to the values of a profile.
//!
//! This is the search of `tools/camera_profiles` in Arciva, for few colors: a chart has 24
//! and not thousands. The profile therefore stays close to the standard one wherever the
//! charts say nothing.

use crate::color::{decode, difference, lab, times, Color, SRGB_TO_REC2020};
use crate::profile::{from_oklab, oklab, Look, GRAY, STOPS, TERMS};
use crate::solve::least_squares;
use serde::Serialize;

/// The place of middle gray in [`STOPS`].
const MIDDLE: usize = 8;
/// Middle gray in all profiles.
const GRAY_SHOWN: f64 = 0.46;
/// Encoded sRGB of a usual picture at [`STOPS`].
pub const USUAL: [f64; STOPS.len()] = [
    0.012, 0.03, 0.06, 0.105, 0.165, 0.245, 0.315, 0.39, 0.46, 0.575, 0.69, 0.795, 0.88, 0.955,
    0.995,
];
const CURVE: usize = STOPS.len() - 1;
const WITH_COLOR: usize = CURVE + 6 + 6 + 5 * TERMS + 2;
const WITHOUT_COLOR: usize = CURVE + 3 + 6;
/// How much a profile of one chart may know. With fewer colors it would be guessed.
const FEWEST: usize = 12;

/// The colors of one chart at one exposure: linear Rec. 2020 of the camera after white
/// balance and calibration, and encoded sRGB of the picture that is wanted.
pub type Pairs = Vec<(Color, Color)>;

#[derive(Debug, Clone, Serialize)]
pub struct Fitted {
    pub look: Look,
    /// For each chart, how many stops brighter the picture was exposed.
    pub exposures: Vec<f64>,
    /// CIEDE2000 of each color.
    pub differences: Vec<Vec<f64>>,
    pub average: f64,
    pub worst: f64,
    /// The average with the standard profile.
    pub before: f64,
}

/// Always rising, and middle gray where it belongs.
fn curve_from(steps: &[f64]) -> [f64; STOPS.len()] {
    let mut curve = [GRAY_SHOWN; STOPS.len()];
    let mut way = 0.0;
    for i in (0..MIDDLE).rev() {
        way += steps[i].exp();
        curve[i] = GRAY_SHOWN * (-way).exp();
    }
    way = 0.0;
    for i in MIDDLE..CURVE {
        way += steps[i].exp();
        curve[i + 1] = 1.0 - (1.0 - GRAY_SHOWN) * (-way).exp();
    }
    curve
}

fn steps_from(curve: &[f64; STOPS.len()]) -> [f64; CURVE] {
    // Rounded values may reach black and white, which are infinitely far away, and must
    // differ from each other.
    let value = |i: usize| match i {
        MIDDLE => GRAY_SHOWN,
        _ => curve[i].clamp(1e-3, 1.0 - 1e-3) + (i as f64 / CURVE as f64 - 0.5) * 1e-3,
    };
    let way = |i: usize| match i < MIDDLE {
        true => -(value(i) / GRAY_SHOWN).ln(),
        false => -((1.0 - value(i)) / (1.0 - GRAY_SHOWN)).ln(),
    };
    std::array::from_fn(|i| {
        let step = match i < MIDDLE {
            true => way(i) - if i + 1 == MIDDLE { 0.0 } else { way(i + 1) },
            false => way(i + 1) - if i == MIDDLE { 0.0 } else { way(i) },
        };
        step.max(1e-4).ln()
    })
}

fn part<const N: usize>(values: &[f64], at: &mut usize) -> [f64; N] {
    *at += N;
    std::array::from_fn(|i| values[*at - N + i])
}

fn unpacked(x: &[f64], color: bool) -> Look {
    let mut look = Look::faithful(curve_from(&x[..CURVE]));
    let at = &mut CURVE.clone();
    if !color {
        let mix: Color = part::<3>(x, at).map(f64::exp);
        let sum: f64 = mix.iter().sum();
        look.mix = Some(mix.map(|v| v / sum));
        look.toning = part(x, at);
        return look;
    }
    look.matrix = part(x, at);
    look.toning = part(x, at);
    look.chroma = part(x, at);
    look.chroma_tilt = part(x, at);
    look.hue = part(x, at);
    look.hue_tilt = part(x, at);
    look.light = part(x, at);
    look.cast = part(x, at);
    look
}

fn packed(look: &Look, color: bool) -> Vec<f64> {
    let mut x = steps_from(&look.curve).to_vec();
    if !color {
        x.extend([0.2627f64, 0.678, 0.0593].map(f64::ln));
        x.extend([0.0; 6]);
        return x;
    }
    x.extend(look.matrix);
    x.extend(look.toning);
    for waves in [
        &look.chroma,
        &look.chroma_tilt,
        &look.hue,
        &look.hue_tilt,
        &look.light,
    ] {
        x.extend(waves);
    }
    x.extend(look.cast);
    x
}

/// What is left of an OkLab color in sRGB.
fn limited(seen: Color) -> Color {
    oklab(from_oklab(seen).map(|v| v.clamp(0.0, 1.0)))
}

/// Whether the pictures have colors, or only a tone.
pub fn has_color(charts: &[Pairs]) -> bool {
    let shown: Vec<Color> = charts
        .iter()
        .flatten()
        .map(|(_, shown)| oklab(shown.map(decode)))
        .filter(|c| (0.25..0.9).contains(&c[0]))
        .collect();
    let count = shown.len().max(1) as f64;
    let mean = |c: usize| shown.iter().map(|v| v[c]).sum::<f64>() / count;
    let (a, b) = (mean(1), mean(2));
    let spread = shown
        .iter()
        .map(|v| (v[1] - a).powi(2) + (v[2] - b).powi(2));
    (spread.sum::<f64>() / count).sqrt() > 0.015
}

/// Finds the profile. `standard` is what it stays close to, and what it is compared with.
/// The exposure of each chart is found as well, as shutters and scanners are not exact.
/// None if there are too few colors.
pub fn fit(charts: &[Pairs], standard: &Look, color: bool) -> Option<Fitted> {
    let count: usize = charts.iter().map(Vec::len).sum();
    let usable = |c: &Color| c.iter().all(|v| v.is_finite());
    let all_usable = charts.iter().flatten().all(|(a, b)| usable(a) && usable(b));
    if charts.is_empty() || charts.iter().any(|c| c.len() < FEWEST) || !all_usable {
        return None;
    }
    let shared = if color { WITH_COLOR } else { WITHOUT_COLOR };
    let start = packed(standard, color);
    let mut x = start.clone();
    x.extend(charts.iter().map(exposure));
    let goals: Vec<Color> = charts
        .iter()
        .flatten()
        .map(|(_, shown)| oklab(shown.map(|v| decode(v.clamp(0.0, 1.0)))))
        .collect();
    let strong = 60.0 / (count as f64 / 100.0).sqrt();

    let misses = |x: &[f64]| -> Vec<f64> {
        let look = unpacked(x, color);
        let ready = look.ready(None);
        let mut result = Vec::with_capacity(count * 3 + shared * 2);
        let colors = charts.iter().enumerate().flat_map(|(i, pairs)| {
            let gain = x[shared + i].exp2();
            pairs
                .iter()
                .map(move |(linear, _)| linear.map(|v| v * gain))
        });
        for (linear, goal) in colors.zip(&goals) {
            let seen = limited(ready.seen(linear));
            result.push((seen[0] - goal[0]) * strong);
            result.push((seen[1] - goal[1]) * strong * 1.6);
            result.push((seen[2] - goal[2]) * strong * 1.6);
        }
        wishes(x, &start, color, &mut result);
        result
    };
    let x = least_squares(x, count * 3, 0.5, 40, misses);
    let look = rounded(unpacked(&x, color));
    let exposures = x[shared..].to_vec();

    let away = |look: &Look, gain: &dyn Fn(usize) -> f64| -> Vec<Vec<f64>> {
        let ready = look.ready(None);
        let seen = |shown: Color| lab(times(&SRGB_TO_REC2020, shown.map(decode)));
        let one = |(i, pairs): (usize, &Pairs)| {
            let scale = gain(i).exp2();
            let miss = |(linear, shown): &(Color, Color)| {
                difference(seen(*shown), seen(ready.shown(linear.map(|v| v * scale))))
            };
            pairs.iter().map(miss).collect()
        };
        charts.iter().enumerate().map(one).collect()
    };
    let differences = away(&look, &|i| exposures[i]);
    let average = |d: &[Vec<f64>]| d.iter().flatten().sum::<f64>() / count as f64;
    Some(Fitted {
        average: average(&differences),
        worst: differences.iter().flatten().copied().fold(0.0, f64::max),
        before: average(&away(standard, &|i| exposures[i])),
        differences,
        exposures,
        look,
    })
}

/// About how many stops brighter the picture is, by its grays and the usual curve.
fn exposure(pairs: &Pairs) -> f64 {
    let mut stops: Vec<(bool, f64)> = pairs
        .iter()
        .map(|(linear, shown)| {
            let light = shown[0] * 0.2126 + shown[1] * 0.7152 + shown[2] * 0.0722;
            let have = linear[0] * 0.2627 + linear[1] * 0.678 + linear[2] * 0.0593;
            let i = (1..CURVE).find(|&i| USUAL[i] > light).unwrap_or(CURVE);
            let share = (light - USUAL[i - 1]) / (USUAL[i] - USUAL[i - 1]);
            let wanted = STOPS[i - 1] + share.clamp(0.0, 1.0) * (STOPS[i] - STOPS[i - 1]);
            // Colors in the middle say more than those close to black and white.
            let middle = (0.2..0.75).contains(&light);
            (middle, wanted - (have.max(1e-6) / GRAY).log2())
        })
        .collect();
    if stops.iter().filter(|s| s.0).count() > 4 {
        stops.retain(|s| s.0);
    }
    stops.sort_by(|a, b| a.1.total_cmp(&b.1));
    stops[stops.len() / 2].1
}

/// Differences from the start. Fine waves and steep changes have to be worth it.
fn wishes(x: &[f64], start: &[f64], color: bool, result: &mut Vec<f64>) {
    const STRICT: f64 = 2.0;
    let d: Vec<f64> = start.iter().zip(x).map(|(s, x)| x - s).collect();
    result.extend(
        d[..CURVE]
            .windows(3)
            .map(|w| (w[0] - 2.0 * w[1] + w[2]) * 0.6),
    );
    result.extend(d[..CURVE].iter().map(|d| d * 0.05 * STRICT));
    let rest = &d[CURVE..];
    if !color {
        result.extend(rest[..3].iter().map(|d| d * 0.3));
        result.extend(rest[3..].iter().map(|d| d * 15.0));
        return;
    }
    result.extend(rest[..6].iter().map(|d| d * 2.0));
    result.extend(rest[6..12].iter().map(|d| d * 15.0));
    let waves = rest[12..].as_chunks::<TERMS>().0.iter().take(5);
    for (values, share) in waves.zip([0.6, 1.2, 1.5, 3.0, 2.0]) {
        result.extend(values.iter().enumerate().map(|(k, d)| {
            let fine = if k == 0 { 0.5 } else { k.div_ceil(2) as f64 };
            d * fine * share * STRICT
        }));
    }
    result.extend(rest[12 + 5 * TERMS..].iter().map(|d| d * 0.5));
}

/// Five digits are more than anyone sees, and keep files small.
fn rounded(mut look: Look) -> Look {
    let short = |values: &mut [f64]| {
        for v in values {
            *v = (*v * 1e5).round() / 1e5;
        }
    };
    short(&mut look.curve);
    short(&mut look.cast);
    short(&mut look.matrix);
    short(&mut look.toning);
    for waves in [
        &mut look.chroma,
        &mut look.chroma_tilt,
        &mut look.hue,
        &mut look.hue_tilt,
        &mut look.light,
    ] {
        short(waves);
    }
    if let Some(mix) = &mut look.mix {
        short(mix);
    }
    look
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::encode;
    use crate::profile::tests::standard;
    use crate::reference::Edition;

    /// A film that is not made with our own model: dyes that absorb some of the light of
    /// the other layers too.
    fn film([r, g, b]: Color) -> Color {
        let density = |v: f64| 0.08 + 2.3 / (1.0 + (v.max(1e-5) / 0.16).powf(1.25));
        let (r, g, b) = (r * 1.12 - g * 0.12, g * 1.06 - b * 0.06, b * 1.1 - g * 0.1);
        let (c, m, y) = (density(r), density(g), density(b * 1.1));
        let light = [
            c + 0.07 * m,
            m + 0.1 * c + 0.05 * y,
            y + 0.14 * m + 0.03 * c,
        ];
        light.map(|d| encode(10f64.powf(-d) * 1.18).clamp(0.0, 1.0))
    }

    fn charts(stops: &[f64], shown: impl Fn(Color) -> Color) -> Vec<Pairs> {
        let colors = Edition::Current.linear().map(|c| c.map(|v| v.max(1e-4)));
        let one = |stop: &f64| {
            let pair = |&c: &Color| (c, shown(c.map(|v| v * stop.exp2())));
            colors.iter().map(pair).collect()
        };
        stops.iter().map(one).collect()
    }

    #[test]
    fn a_curve_is_its_steps() {
        let curve = standard().curve;
        for (a, b) in curve_from(&steps_from(&curve)).iter().zip(curve) {
            assert!((a - b).abs() < 6e-3, "{a} {b}");
        }
    }

    #[test]
    fn a_film_is_learned() {
        let stops = [-3.0, -1.5, 0.0, 1.0, 2.0];
        let fitted = fit(&charts(&stops, film), &standard(), true).unwrap();
        assert!(fitted.look.is_valid());
        assert!(fitted.average < 1.3, "{} {}", fitted.average, fitted.worst);
        assert!(fitted.before > fitted.average * 2.0, "{}", fitted.before);
        // The steps between the exposures are found, although nobody told them.
        for i in 1..stops.len() {
            let step = fitted.exposures[i] - fitted.exposures[i - 1];
            assert!(
                (step - stops[i] + stops[i - 1]).abs() < 0.25,
                "{:?}",
                fitted.exposures
            );
        }
        // Colors between the patches fit too.
        let look = fitted.look.ready(None);
        let gain = fitted.exposures[2].exp2();
        let seen = |c: Color| lab(times(&SRGB_TO_REC2020, c.map(decode)));
        let mut sum = 0.0;
        for i in 0..125 {
            let c = [i % 5, i / 5 % 5, i / 25].map(|v| 0.04 + 0.12 * v as f64);
            let soft = c.map(|v| v * 0.6 + 0.08);
            sum += difference(seen(film(soft)), seen(look.shown(soft.map(|v| v * gain))));
        }
        assert!(sum / 125.0 < 3.0, "{}", sum / 125.0);
    }

    #[test]
    fn black_and_white_is_noticed() {
        let gray = |c: Color| {
            let light = c[0] * 0.4 + c[1] * 0.45 + c[2] * 0.15;
            [film([light; 3])[1]; 3]
        };
        let charts = charts(&[-1.0, 0.0, 1.0], gray);
        assert!(!has_color(&charts));
        assert!(has_color(&super::tests::charts(&[0.0], film)));
        let fitted = fit(&charts, &standard(), false).unwrap();
        assert!(fitted.average < 1.0, "{}", fitted.average);
        let mix = fitted.look.mix.unwrap();
        assert!((mix[0] - 0.4).abs() < 0.08, "{mix:?}");
    }

    #[test]
    fn too_little_is_refused() {
        assert!(fit(&[], &standard(), true).is_none());
        let short = vec![([0.1; 3], [0.4; 3]); 5];
        assert!(fit(&[short], &standard(), true).is_none());
        let broken = vec![([f64::NAN; 3], [0.4; 3]); 24];
        assert!(fit(&[broken], &standard(), true).is_none());
    }
}
