//! From lines on a photo that should be level or upright to its corners.
//!
//! The camera is turned as if it had looked straight at the building. Lines that are
//! parallel in reality meet in one point of the photo, and its direction becomes that of
//! the vertical or horizontal axis. So the shape of the building stays natural, which
//! moving corners alone would not do.

use crate::perspective::{
    are_corners_usable, cross, determinant, dot, inverse, times, transform, unit, Corners, Matrix,
    FRAME, IDENTITY,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GuideDirection {
    Vertical,
    Horizontal,
}

/// Which lines count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GuideMode {
    Vertical,
    Horizontal,
    Both,
    /// Like `Both`, with lines that were found and not drawn.
    Auto,
}

/// A line on the upright photo, before the perspective and after the lens correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GuideLine {
    pub from: [f32; 2],
    pub to: [f32; 2],
    /// Without it, that of the closer axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<GuideDirection>,
}

fn straight() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Guides {
    pub mode: GuideMode,
    #[serde(default)]
    pub lines: Vec<GuideLine>,
    /// From 0 to 1.2, 1 is straight.
    #[serde(default = "straight")]
    pub strength: f32,
    /// From -1 (wider) to 1 (taller), against squashed buildings.
    #[serde(default)]
    pub aspect: f32,
}

/// Why lines give no corners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GuideProblem {
    /// The mode needs two lines. Those of another direction do not count.
    TooFewLines,
    /// A line is so short that its direction is not clear.
    LineTooShort,
    /// The lines lie on each other, so it is not clear where they meet.
    LinesTooClose,
    /// No perspective makes all of them straight.
    LinesDisagree,
    /// The photo would be torn apart.
    TooStrong,
}

/// The usual focal length, about 29 mm on 35 mm film, as a part of the long edge.
pub(crate) const FOCAL_LENGTH: f64 = 0.8;
const MAX_TURN: f64 = 60.0;
const MAX_DISAGREEMENT: f64 = 5.0;
const MAX_SHEAR: f64 = 0.6;

/// A line in units of the long edge around the middle of the photo.
type Segment = [[f64; 2]; 2];

/// The line through both points as `a x + b y + c = 0`.
pub(crate) fn line_through([a, b]: Segment) -> [f64; 3] {
    let line = cross([a[0], a[1], 1.0], [b[0], b[1], 1.0]);
    let length = line[0].hypot(line[1]).max(1e-300);
    line.map(|value| value / length)
}

/// The point where lines meet, as a unit vector whose last value is 0 for parallel ones,
/// and how well the lines determine it. Each line has a weight.
pub(crate) fn meeting_point(lines: impl Iterator<Item = ([f64; 3], f64)>) -> ([f64; 3], f64) {
    let mut m = [[0.0; 3]; 3];
    for (line, weight) in lines {
        for (row, a) in m.iter_mut().zip(line) {
            for (sum, b) in row.iter_mut().zip(line) {
                *sum += weight * a * b;
            }
        }
    }
    // Jacobi's method. The answer is the direction with the smallest value.
    let mut vectors = IDENTITY;
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let sign = if theta < 0.0 { -1.0 } else { 1.0 };
            let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
            let cos = 1.0 / (t * t + 1.0).sqrt();
            let sin = t * cos;
            let mut turn = IDENTITY;
            (turn[p][p], turn[q][q], turn[p][q], turn[q][p]) = (cos, cos, sin, -sin);
            let back = transposed(&turn);
            m = times(&back, &times(&m, &turn));
            vectors = times(&vectors, &turn);
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|a, b| m[*a][*a].total_cmp(&m[*b][*b]));
    let point = vectors.map(|row| row[order[0]]);
    let certainty = m[order[1]][order[1]] / m[order[2]][order[2]].max(1e-300);
    (point, certainty)
}

fn transposed(m: &Matrix) -> Matrix {
    std::array::from_fn(|row| std::array::from_fn(|column| m[column][row]))
}

/// A turn by `angle` around a unit vector.
fn rotation(axis: [f64; 3], angle: f64) -> Matrix {
    let (sin, cos) = angle.sin_cos();
    let [x, y, z] = axis;
    let crossed = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let same = if i == j { cos } else { 0.0 };
            same + sin * crossed[i][j] + (1.0 - cos) * axis[i] * axis[j]
        })
    })
}

/// The axis and angle of a turn.
fn axis_and_angle(m: &Matrix) -> ([f64; 3], f64) {
    let axis = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let twice_sin = dot(axis, axis).sqrt();
    let angle = twice_sin.atan2(m[0][0] + m[1][1] + m[2][2] - 1.0);
    if twice_sin < 1e-12 {
        return ([0.0, 0.0, 1.0], 0.0);
    }
    (unit(axis), angle)
}

/// A turn of the camera, and how much lines across have to be slanted afterwards.
struct Correction {
    axis: [f64; 3],
    angle: f64,
    shear: f64,
    focal: f64,
}

impl Correction {
    fn matrix(&self, strength: f64) -> Matrix {
        let turn = rotation(self.axis, self.angle * strength);
        let into = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, self.focal]];
        let out = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0 / self.focal],
        ];
        let shear = [
            [1.0, 0.0, 0.0],
            [self.shear * strength, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        times(&shear, &times(&out, &times(&turn, &into)))
    }
}

/// Makes `upright` parallel to the second axis and `level` to the first one. There are
/// at least two of the former, or one of each.
fn correct(upright: &[Segment], level: &[Segment]) -> Result<Correction, GuideProblem> {
    // How far apart lines have to be, roughly 3 % of the long edge.
    const MIN_CERTAINTY: f64 = 2e-4;
    let meet = |lines: &[Segment]| {
        let weighted = lines.iter().map(|line| {
            let length = (line[1][0] - line[0][0]).hypot(line[1][1] - line[0][1]);
            (line_through(*line), length * length)
        });
        let (point, certainty) = meeting_point(weighted);
        if certainty > MIN_CERTAINTY {
            Ok(point)
        } else {
            Err(GuideProblem::LinesTooClose)
        }
    };
    let up = (upright.len() > 1).then(|| meet(upright)).transpose()?;
    let across = (level.len() > 1).then(|| meet(level)).transpose()?;

    // Both directions are at right angles in reality, which tells the focal length. The
    // closer they are to parallel lines, the less, and the usual one counts instead.
    let mut square = FOCAL_LENGTH * FOCAL_LENGTH;
    if let (Some(up), Some(across)) = (up, across) {
        const DOUBT: f64 = 1e-3;
        let slant = up[2] * across[2];
        square = (DOUBT * square - (up[0] * across[0] + up[1] * across[1]) * slant)
            / (DOUBT + slant * slant);
    }
    let focal = square.clamp(0.16, 9.0).sqrt();
    let ray = |point: [f64; 3]| unit([point[0], point[1], point[2] * focal]);
    let plane = |line: Segment| {
        let [a, b, c] = line_through(line);
        unit([a * focal, b * focal, c])
    };

    // First the lines that should be upright.
    let mut down = match up {
        Some(up) => ray(up),
        None => {
            let normal = plane(upright[0]);
            let part = normal[1];
            unit([-part * normal[0], 1.0 - part * normal[1], -part * normal[2]])
        }
    };
    if down[1] < 0.0 {
        down = down.map(|value| -value);
    }
    if down[1] < MAX_TURN.to_radians().cos() {
        return Err(GuideProblem::TooStrong);
    }
    let axis = cross(down, [0.0, 1.0, 0.0]);
    let sin = dot(axis, axis).sqrt();
    let mut turn = if sin < 1e-12 {
        IDENTITY
    } else {
        rotation(unit(axis), sin.atan2(down[1]))
    };

    // Then a turn around them and, for what is left, a slant.
    let around = |tangent: f64| {
        let (sin, cos) = tangent.atan().sin_cos();
        [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]
    };
    let mut shear = 0.0;
    if let Some(across) = across {
        let mut side = transform(&turn, ray(across));
        if side[0] < 0.0 {
            side = side.map(|value| -value);
        }
        if side[0] < MAX_TURN.to_radians().cos() {
            return Err(GuideProblem::TooStrong);
        }
        let yaw = around(side[2] / side[0]);
        side = transform(&yaw, side);
        shear = -side[1] / side[0];
        turn = times(&yaw, &turn);
    } else if let Some(line) = level.first() {
        // One line alone cannot tell both. A turn is more natural than a slant, except
        // for a line at the height of the camera, which a turn would hardly move.
        const COST_OF_SLANT: f64 = 100.0;
        let [a, b, c] = transform(&turn, plane(*line));
        if b.abs() < 0.3 {
            return Err(GuideProblem::TooStrong);
        }
        let yaw = around(-COST_OF_SLANT * a * c / (b * b + COST_OF_SLANT * c * c));
        let [a, b, _] = transform(&yaw, [a, b, c]);
        shear = a / b;
        turn = times(&yaw, &turn);
    }
    if shear.abs() > MAX_SHEAR {
        return Err(GuideProblem::LinesDisagree);
    }
    let (axis, angle) = axis_and_angle(&turn);
    if angle > MAX_TURN.to_radians() {
        return Err(GuideProblem::TooStrong);
    }
    Ok(Correction {
        axis,
        angle,
        shear,
        focal,
    })
}

fn swapped(m: &Matrix) -> Matrix {
    let swap = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    times(&swap, &times(m, &swap))
}

/// The corners for a photo of `width` x `height` that make lines straight.
///
/// The middle of the photo stays where it is and keeps its size. So some edges of the
/// result are empty: see [`crate::perspective::largest_crop`].
pub fn corners_from_guides(
    width: u32,
    height: u32,
    guides: &Guides,
) -> Result<Corners, GuideProblem> {
    let long = width.max(height).max(1) as f64;
    let size = [width.max(1) as f64 / long, height.max(1) as f64 / long];
    let place = |p: [f32; 2]| [0, 1].map(|axis| (p[axis] as f64 - 0.5) * size[axis]);

    let mut lines: [Vec<Segment>; 2] = Default::default();
    for guide in &guides.lines {
        let line = [place(guide.from), place(guide.to)];
        let [x, y] = [0, 1].map(|axis| (line[1][axis] - line[0][axis]).abs());
        let direction = guide.direction.unwrap_or(if x > y {
            GuideDirection::Horizontal
        } else {
            GuideDirection::Vertical
        });
        let counts = match guides.mode {
            GuideMode::Vertical => direction == GuideDirection::Vertical,
            GuideMode::Horizontal => direction == GuideDirection::Horizontal,
            GuideMode::Both | GuideMode::Auto => true,
        };
        if !counts {
            continue;
        }
        if !(x.hypot(y) > 0.02 && x.hypot(y) < 100.0) {
            return Err(GuideProblem::LineTooShort);
        }
        lines[usize::from(direction == GuideDirection::Horizontal)].push(line);
    }
    let [vertical, horizontal] = &lines;
    if vertical.len() + horizontal.len() < 2 {
        return Err(GuideProblem::TooFewLines);
    }

    // The direction with two lines comes first. If there is only one line of each, both
    // orders work.
    let vertical_first = vertical.len() > 1 || horizontal.len() < 2;
    let correction = if vertical_first {
        correct(vertical, horizontal)?
    } else {
        let turned = |lines: &[Segment]| -> Vec<Segment> {
            let swap = |[x, y]: [f64; 2]| [y, x];
            lines.iter().map(|line| line.map(swap)).collect()
        };
        correct(&turned(horizontal), &turned(vertical))?
    };
    let matrix = |strength: f64| {
        let matrix = correction.matrix(strength);
        if vertical_first {
            matrix
        } else {
            swapped(&matrix)
        }
    };

    // More than two lines are straight only if they fit together.
    let straight = matrix(1.0);
    for (axis, lines) in lines.iter().enumerate() {
        for line in lines {
            let [from, to] = line.map(|p| transform(&straight, [p[0], p[1], 1.0]));
            if from[2] <= 1e-6 || to[2] <= 1e-6 {
                return Err(GuideProblem::TooStrong);
            }
            let along = [0, 1].map(|i| (to[i] / to[2] - from[i] / from[2]).abs());
            if along[axis] > MAX_DISAGREEMENT.to_radians().tan() * along[1 - axis] {
                return Err(GuideProblem::LinesDisagree);
            }
        }
    }

    let number = |value: f32, low: f64, high: f64, instead: f64| {
        if value.is_finite() {
            (value as f64).clamp(low, high)
        } else {
            instead
        }
    };
    let turned = matrix(number(guides.strength, 0.0, 1.2, 1.0));
    let [x, y, depth] = transform(&turned, [0.0, 0.0, 1.0]);
    if depth <= 1e-3 {
        return Err(GuideProblem::TooStrong);
    }
    // The size of the middle stays the same, also when `aspect` stretches it.
    let scale = (depth.powi(3) / determinant(&turned)).sqrt();
    let stretch = 2f64.powf(number(guides.aspect, -1.0, 1.0, 0.0) / 2.0);
    let (scale_x, scale_y) = (scale / stretch, scale * stretch);
    let settle = [
        [scale_x, 0.0, -scale_x * x / depth],
        [0.0, scale_y, -scale_y * y / depth],
        [0.0, 0.0, 1.0],
    ];
    let back = inverse(&times(&settle, &turned)).ok_or(GuideProblem::TooStrong)?;
    let mut corners = Corners::default();
    for (corner, place) in corners.iter_mut().zip(FRAME) {
        let from = [0, 1].map(|axis| (place[axis] - 0.5) * size[axis]);
        let [x, y, depth] = transform(&back, [from[0], from[1], 1.0]);
        if depth <= 1e-6 {
            return Err(GuideProblem::TooStrong);
        }
        *corner = [
            (x / depth / size[0] + 0.5) as f32,
            (y / depth / size[1] + 0.5) as f32,
        ];
    }
    if are_corners_usable(&corners) {
        Ok(corners)
    } else {
        Err(GuideProblem::TooStrong)
    }
}
