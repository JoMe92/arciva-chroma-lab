//! Color spaces, and how different two colors look.

pub type Color = [f64; 3];
pub type Matrix = [[f64; 3]; 3];

pub const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// White points of the daylight D65 and of printed references, D50.
pub const D65: Color = [0.950_456, 1.0, 1.089_058];
pub const D50: Color = [0.964_22, 1.0, 0.825_21];

pub const SRGB_TO_REC2020: Matrix = [
    [0.627_404, 0.329_283, 0.043_313],
    [0.069_097, 0.919_540, 0.011_362],
    [0.016_391, 0.088_013, 0.895_595],
];
pub const REC2020_TO_SRGB: Matrix = [
    [1.660_491, -0.587_641, -0.072_850],
    [-0.124_550, 1.132_9, -0.008_349],
    [-0.018_151, -0.100_579, 1.118_73],
];
pub const REC2020_TO_XYZ: Matrix = [
    [0.636_958, 0.144_617, 0.168_881],
    [0.262_700, 0.677_998, 0.059_302],
    [0.0, 0.028_073, 1.060_985],
];
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

pub fn times(m: &Matrix, v: Color) -> Color {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// First `b`, then `a`.
pub fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// None if colors get lost on the way.
pub fn inverse(m: &Matrix) -> Option<Matrix> {
    let minor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let size: f64 = (0..3).map(|c| m[0][c] * minor(0, c)).sum();
    (size.abs() > 1e-12)
        .then(|| std::array::from_fn(|r| std::array::from_fn(|c| minor(c, r) / size)))
}

/// How colors in one light look in another one (Bradford).
pub fn adaptation(from: Color, to: Color) -> Matrix {
    let (a, b) = (times(&BRADFORD, from), times(&BRADFORD, to));
    let scale = std::array::from_fn(|i| {
        let mut row = [0.0; 3];
        row[i] = b[i] / a[i];
        row
    });
    let back = inverse(&BRADFORD).expect("a constant");
    product(&back, &product(&scale, &BRADFORD))
}

pub fn lab_from_xyz(xyz: Color, white: Color) -> Color {
    let f = |v: f64| {
        if v > 216.0 / 24389.0 {
            v.cbrt()
        } else {
            (v * 24389.0 / 27.0 + 16.0) / 116.0
        }
    };
    let [x, y, z] = std::array::from_fn(|i| f(xyz[i] / white[i]));
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

pub fn xyz_from_lab([l, a, b]: Color, white: Color) -> Color {
    let y = (l + 16.0) / 116.0;
    let f = |v: f64| {
        if v.powi(3) > 216.0 / 24389.0 {
            v.powi(3)
        } else {
            (116.0 * v - 16.0) * 27.0 / 24389.0
        }
    };
    [
        f(y + a / 500.0) * white[0],
        f(y) * white[1],
        f(y - b / 200.0) * white[2],
    ]
}

/// CIELAB of linear Rec. 2020.
pub fn lab(rgb: Color) -> Color {
    lab_from_xyz(times(&REC2020_TO_XYZ, rgb), D65)
}

/// Linear Rec. 2020 of a CIELAB color that was measured in the light D50.
pub fn from_print(lab: Color) -> Color {
    let xyz = times(&adaptation(D50, D65), xyz_from_lab(lab, D50));
    times(&inverse(&REC2020_TO_XYZ).expect("a constant"), xyz)
}

/// The encoding of sRGB, for one channel.
pub fn encode(v: f64) -> f64 {
    let v = v.max(0.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

pub fn decode(v: f64) -> f64 {
    let v = v.max(0.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Encoded sRGB of linear Rec. 2020, to show a color on a screen.
pub fn on_screen(rgb: Color) -> Color {
    times(&REC2020_TO_SRGB, rgb).map(|v| encode(v).min(1.0))
}

/// How different two CIELAB colors look (CIEDE2000). 1 can just be seen.
pub fn difference(a: Color, b: Color) -> f64 {
    let mean_chroma = (a[1].hypot(a[2]) + b[1].hypot(b[2])) / 2.0;
    let seventh = mean_chroma.powi(7);
    let stretch = 1.5 - 0.5 * (seventh / (seventh + 25f64.powi(7))).sqrt();
    let polar = |c: Color| {
        let red = c[1] * stretch;
        let hue = c[2].atan2(red).to_degrees().rem_euclid(360.0);
        (red.hypot(c[2]), hue)
    };
    let ((c1, h1), (c2, h2)) = (polar(a), polar(b));
    let gray = c1 * c2 == 0.0;
    let turn = match h2 - h1 {
        _ if gray => 0.0,
        d if d > 180.0 => d - 360.0,
        d if d < -180.0 => d + 360.0,
        d => d,
    };
    let hue = if gray {
        h1 + h2
    } else {
        (h1 + turn / 2.0).rem_euclid(360.0)
    };
    let (light, chroma) = ((a[0] + b[0]) / 2.0, (c1 + c2) / 2.0);
    let cos = |degrees: f64| degrees.to_radians().cos();
    let t = 1.0 - 0.17 * cos(hue - 30.0) + 0.24 * cos(2.0 * hue) + 0.32 * cos(3.0 * hue + 6.0)
        - 0.20 * cos(4.0 * hue - 63.0);
    let off = (light - 50.0).powi(2);
    let sl = 1.0 + 0.015 * off / (20.0 + off).sqrt();
    let (sc, sh) = (1.0 + 0.045 * chroma, 1.0 + 0.015 * chroma * t);
    let seventh = chroma.powi(7);
    let blue = 60.0 * (-((hue - 275.0) / 25.0).powi(2)).exp();
    let rt = -2.0 * (seventh / (seventh + 25f64.powi(7))).sqrt() * blue.to_radians().sin();
    let dl = (b[0] - a[0]) / sl;
    let dc = (c2 - c1) / sc;
    let dh = 2.0 * (c1 * c2).sqrt() * (turn / 2.0).to_radians().sin() / sh;
    (dl * dl + dc * dc + dh * dh + rt * dc * dh).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differences_are_those_of_the_paper() {
        // From the test data of Sharma, Wu and Dalal.
        for (a, b, wanted) in [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([50.0, 2.5, 0.0], [50.0, 0.0, -2.5], 4.3065),
            (
                [22.7233, 20.0904, -46.694],
                [23.0331, 14.973, -42.5619],
                2.0373,
            ),
            ([2.0776, 0.0795, -1.135], [0.9033, -0.0636, -0.5514], 0.9082),
        ] {
            assert!((difference(a, b) - wanted).abs() < 1e-3, "{a:?} {b:?}");
        }
    }

    #[test]
    fn white_stays_white() {
        for v in times(&REC2020_TO_XYZ, [1.0; 3]).iter().zip(D65) {
            assert!((v.0 - v.1).abs() < 1e-3);
        }
        for v in from_print([100.0, 0.0, 0.0]) {
            assert!((v - 1.0).abs() < 1e-3, "{v}");
        }
        for v in on_screen([1.0; 3]) {
            assert!((v - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn colors_come_back() {
        let color = [42.4, 51.0, 28.6];
        for (a, b) in lab_from_xyz(xyz_from_lab(color, D50), D50)
            .iter()
            .zip(color)
        {
            assert!((a - b).abs() < 1e-9);
        }
        let there = [0.2, 0.5, 0.1];
        let back = times(&SRGB_TO_REC2020, times(&REC2020_TO_SRGB, there));
        for (a, b) in back.iter().zip(there) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
