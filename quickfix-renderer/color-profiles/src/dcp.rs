//! Calibrations as a DNG camera profile (.dcp), for other RAW converters.
//!
//! The format is in the DNG specification: a TIFF directory with its own magic number.

use crate::color::{adaptation, product, times, Color, Matrix, D50, D65, REC2020_TO_XYZ};
use crate::profile::shares;

/// A calibration for one light.
#[derive(Debug, Clone, Copy)]
pub struct Light {
    pub kelvin: f64,
    pub matrix: [f64; 6],
}

pub struct Camera<'a> {
    /// As it stands in the DNG files of this camera, for example "Nikon D5100".
    pub model: &'a str,
    /// XYZ to the camera, from the RAW reader.
    pub from_xyz: Matrix,
    /// White balanced colors of the camera to linear Rec. 2020. White stays white.
    pub to_rec2020: Matrix,
}

/// Lights that a profile can name, with their numbers.
const LIGHTS: [(f64, u16); 6] = [
    (2856.0, 17),
    (4874.0, 18),
    (5003.0, 23),
    (5503.0, 20),
    (6504.0, 21),
    (7504.0, 22),
];

fn number_of(kelvin: f64) -> u16 {
    let away = |k: f64| (1.0 / k - 1.0 / kelvin.max(1.0)).abs();
    let nearest = LIGHTS.iter().min_by(|a, b| away(a.0).total_cmp(&away(b.0)));
    nearest.map_or(21, |l| l.1)
}

struct Entry {
    tag: u16,
    kind: u16,
    count: u32,
    data: Vec<u8>,
}

fn text(tag: u16, value: &str) -> Entry {
    let mut data: Vec<u8> = value.bytes().filter(|b| *b != 0).collect();
    data.push(0);
    Entry {
        tag,
        kind: 2,
        count: data.len() as u32,
        data,
    }
}

fn matrix(tag: u16, m: &Matrix) -> Entry {
    let part = |v: &f64| [(v * 1e4).round() as i32, 10_000];
    let values = m.iter().flatten().flat_map(part);
    Entry {
        tag,
        kind: 10,
        count: 9,
        data: values.flat_map(i32::to_le_bytes).collect(),
    }
}

fn short(tag: u16, value: u16) -> Entry {
    Entry {
        tag,
        kind: 3,
        count: 1,
        data: value.to_le_bytes().to_vec(),
    }
}

fn long(tag: u16, value: u32) -> Entry {
    Entry {
        tag,
        kind: 4,
        count: 1,
        data: value.to_le_bytes().to_vec(),
    }
}

/// White balanced colors of the camera to XYZ in the light D50.
fn forward(camera: &Camera, calibration: [f64; 6]) -> Matrix {
    let there = product(&shares(calibration), &camera.to_rec2020);
    let forward = product(&adaptation(D65, D50), &product(&REC2020_TO_XYZ, &there));
    // White has to be exactly D50.
    let white: Color = times(&forward, [1.0; 3]);
    std::array::from_fn(|i| forward[i].map(|v| v * D50[i] / white[i]))
}

/// The file. A profile has at most two lights: the warmest and the coldest one are taken.
/// None without a light.
pub fn write(name: &str, camera: &Camera, lights: &[Light]) -> Option<Vec<u8>> {
    let mut lights = lights.to_vec();
    lights.sort_by(|a, b| a.kelvin.total_cmp(&b.kelvin));
    let first = *lights.first()?;
    let second = lights
        .last()
        .filter(|l| number_of(l.kelvin) != number_of(first.kelvin));
    let mut entries = vec![
        text(50708, camera.model),
        matrix(50721, &camera.from_xyz),
        short(50778, number_of(first.kelvin)),
        text(50932, "com.arciva"),
        text(50936, name),
        // Anyone may copy it.
        long(50941, 0),
        matrix(50964, &forward(camera, first.matrix)),
    ];
    if let Some(second) = second {
        entries.push(matrix(50722, &camera.from_xyz));
        entries.push(short(50779, number_of(second.kelvin)));
        entries.push(matrix(50965, &forward(camera, second.matrix)));
    }
    entries.sort_by_key(|e| e.tag);

    let mut file = b"IIRC\x08\0\0\0".to_vec();
    file.extend((entries.len() as u16).to_le_bytes());
    let mut behind = Vec::new();
    let start = file.len() + entries.len() * 12 + 4;
    for entry in entries {
        file.extend(entry.tag.to_le_bytes());
        file.extend(entry.kind.to_le_bytes());
        file.extend(entry.count.to_le_bytes());
        let mut data = entry.data;
        if data.len() <= 4 {
            data.resize(4, 0);
            file.extend(data);
        } else {
            file.extend(((start + behind.len()) as u32).to_le_bytes());
            data.resize(data.len().next_multiple_of(2), 0);
            behind.extend(data);
        }
    }
    file.extend([0; 4]);
    file.extend(behind);
    Some(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::IDENTITY;

    fn camera() -> Camera<'static> {
        Camera {
            model: "Nikon D5100",
            from_xyz: [[0.8, -0.3, 0.0], [-0.4, 1.2, 0.2], [0.0, 0.1, 0.6]],
            to_rec2020: IDENTITY,
        }
    }

    fn tags(file: &[u8]) -> Vec<(u16, u16, u32, usize)> {
        let short = |i: usize| u16::from_le_bytes([file[i], file[i + 1]]);
        let long = |i: usize| u32::from_le_bytes(file[i..i + 4].try_into().unwrap());
        assert_eq!(&file[..8], b"IIRC\x08\0\0\0");
        (0..short(8) as usize)
            .map(|i| 10 + i * 12)
            .map(|i| (short(i), short(i + 2), long(i + 4), long(i + 8) as usize))
            .collect()
    }

    #[test]
    fn two_lights_become_a_profile() {
        let light = |kelvin| Light {
            kelvin,
            matrix: [0.1, 0.0, 0.0, 0.1, 0.0, 0.0],
        };
        let lights = [light(6500.0), light(2900.0), light(5000.0)];
        let file = write("Mine", &camera(), &lights).unwrap();
        let tags = tags(&file);
        assert!(tags.windows(2).all(|pair| pair[0].0 < pair[1].0));
        let value = |tag: u16| tags.iter().find(|t| t.0 == tag).map(|t| t.3);
        assert_eq!((value(50778), value(50779)), (Some(17), Some(21)));
        let name = value(50936).unwrap();
        assert_eq!(&file[name..name + 5], b"Mine\0");
        // White is D50.
        let at = value(50964).unwrap();
        let part = |i: usize| i32::from_le_bytes(file[at + i * 8..][..4].try_into().unwrap());
        for (row, white) in D50.iter().enumerate() {
            let sum: i32 = (0..3).map(|c| part(row * 3 + c)).sum();
            assert!((sum as f64 / 1e4 - white).abs() < 3e-4);
        }
    }

    #[test]
    fn one_light_is_enough() {
        let light = Light {
            kelvin: 5400.0,
            matrix: [0.0; 6],
        };
        let file = write("Mine", &camera(), &[light]).unwrap();
        assert!(tags(&file)
            .iter()
            .all(|t| ![50722, 50779, 50965].contains(&t.0)));
        assert!(write("Mine", &camera(), &[]).is_none());
    }
}
