//! Straightens converging lines, and tells where the photo is in the result.
//!
//! There are four views of a photo. In each of them, positions are fractions of the
//! width and height:
//!
//! - `photo`: as it was taken. Masks and repairs use it.
//! - `upright`: after the lens correction. Guides and corners use it.
//! - `frame`: after perspective, flips and rotation. The rectangle of a crop uses it.
//! - `result`: after the crop.

use crate::geometry::calculate_distortion_state;
use crate::operations::crop_region;
use crate::{CropRect, GeometrySettings, LensDistortionSettings, QuickFixAdjustments};
use serde::{Deserialize, Serialize};

pub type Corners = [[f32; 2]; 4];
pub(crate) type Point = [f64; 2];
pub(crate) type Matrix = [[f64; 3]; 3];

pub(crate) const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub(crate) const FRAME: [Point; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

pub(crate) fn times(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..3).map(|i| a[row][i] * b[i][column]).sum())
    })
}

pub(crate) fn transform(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = dot(v, v).sqrt().max(1e-300);
    v.map(|value| value / length)
}

pub(crate) fn determinant(m: &Matrix) -> f64 {
    dot(m[0], cross(m[1], m[2]))
}

pub(crate) fn inverse(m: &Matrix) -> Option<Matrix> {
    let determinant = determinant(m);
    if !determinant.is_finite() || determinant.abs() < 1e-12 {
        return None;
    }
    let columns = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    Some(std::array::from_fn(|row| {
        std::array::from_fn(|column| columns[column][row] / determinant)
    }))
}

/// None for points at or behind the horizon.
fn project(m: &Matrix, [x, y]: Point) -> Option<Point> {
    let [x, y, depth] = transform(m, [x, y, 1.0]);
    (depth > 1e-6).then(|| [x / depth, y / depth])
}

/// The matrix that maps the corners of a square from 0 to 1 to those of a quadrilateral.
fn square_to_quad(q: &[Point; 4]) -> Matrix {
    let along = |axis: usize| {
        let sum = q[0][axis] - q[1][axis] + q[2][axis] - q[3][axis];
        (q[1][axis] - q[2][axis], q[3][axis] - q[2][axis], sum)
    };
    let ((ax, bx, sx), (ay, by, sy)) = (along(0), along(1));
    let size = ax * by - bx * ay;
    let g = (sx * by - bx * sy) / size;
    let h = (ax * sy - sx * ay) / size;
    let row = |axis: usize| {
        [
            q[1][axis] - q[0][axis] + g * q[1][axis],
            q[3][axis] - q[0][axis] + h * q[3][axis],
            q[0][axis],
        ]
    };
    [row(0), row(1), [g, h, 1.0]]
}

/// Whether corners can be used: not crossed, not nearly a line, and neither far outside
/// of the photo nor close to the horizon.
pub fn are_corners_usable(corners: &Corners) -> bool {
    const FARTHEST: f32 = 4.0;
    const SMALLEST_TURN: f64 = 2e-3;
    const LEAST_DEPTH: f64 = 0.05;
    let near = |value: &f32| value.is_finite() && value.abs() <= FARTHEST;
    if !corners.iter().flatten().all(near) {
        return false;
    }
    let q = corners.map(|corner| corner.map(f64::from));
    let turns_right = (0..4).all(|i| {
        let (a, b, c) = (q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > SMALLEST_TURN
    });
    if !turns_right {
        return false;
    }
    let [_, _, [g, h, _]] = square_to_quad(&q);
    let depths = [1.0, 1.0 + g, 1.0 + g + h, 1.0 + h];
    let least = depths.iter().copied().fold(f64::MAX, f64::min);
    let most = depths.iter().copied().fold(0.0, f64::max);
    least > LEAST_DEPTH * most
}

/// The corners that change something. Those that cannot be used count as not set.
fn active_corners(geometry: &GeometrySettings) -> Option<&Corners> {
    let corners = geometry.corners.as_ref()?;
    let moved = corners.iter().flatten().zip(FRAME.iter().flatten());
    let moved = moved.into_iter().any(|(a, b)| (*a as f64 - b).abs() > 1e-6);
    (moved && are_corners_usable(corners)).then_some(corners)
}

/// From the frame before its rotation to the upright photo:
/// sliders, then flips, then corners. A flip therefore mirrors a photo that is straight.
fn perspective(geometry: &GeometrySettings) -> Matrix {
    let slider = |value: Option<f32>| value.unwrap_or(0.0).clamp(-1.0, 1.0);
    let sliders =
        calculate_distortion_state(slider(geometry.vertical), slider(geometry.horizontal));
    let mut matrix = square_to_quad(&sliders.map(|p| [p.x as f64, p.y as f64]));
    let flips = [geometry.flip_horizontal, geometry.flip_vertical];
    for (axis, _) in flips.iter().enumerate().filter(|(_, f)| **f == Some(true)) {
        matrix[axis] = std::array::from_fn(|i| matrix[2][i] - matrix[axis][i]);
    }
    match active_corners(geometry) {
        Some(corners) => times(
            &square_to_quad(&corners.map(|corner| corner.map(f64::from))),
            &matrix,
        ),
        None => matrix,
    }
}

fn flattened(m: &Matrix) -> [f32; 9] {
    let largest = m.iter().flatten().fold(0.0f64, |max, v| max.max(v.abs()));
    std::array::from_fn(|i| (m[i / 3][i % 3] / largest) as f32)
}

/// Sliders, flips and corners in one matrix by rows, or None without corners.
pub(crate) fn corner_matrix(geometry: &GeometrySettings) -> Option<[f32; 9]> {
    active_corners(geometry)?;
    Some(flattened(&perspective(geometry)))
}

/// The same with the rotation of the crop, by columns as shaders expect it.
#[cfg(all(target_arch = "wasm32", any(feature = "webgl2", feature = "webgpu")))]
pub(crate) fn shader_matrix(
    width: u32,
    height: u32,
    adjustments: &QuickFixAdjustments,
) -> Option<[f32; 9]> {
    active_corners(adjustments.geometry.as_ref()?)?;
    let rows = flattened(&Views::new(width, height, adjustments).to_upright);
    Some(std::array::from_fn(|i| rows[i % 3 * 3 + i / 3]))
}

/// One of the four views of a photo, see the top of this file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum View {
    Photo,
    Upright,
    Frame,
    Result,
}

/// Leads from each view to the others.
struct Views {
    size: Point,
    lens: Option<(f64, f64)>,
    /// From the frame to the upright photo.
    to_upright: Matrix,
    /// Left, top, width and height of the crop.
    crop: [f64; 4],
}

impl Views {
    fn new(width: u32, height: u32, adjustments: &QuickFixAdjustments) -> Self {
        let size = [width.max(1) as f64, height.max(1) as f64];
        let crop = adjustments.crop.as_ref();
        let degrees = crop.and_then(|crop| crop.rotation).unwrap_or(0.0) as f64;
        let (sin, cos) = (-degrees.to_radians()).sin_cos();
        let shape = size[1] / size[0];
        let mut to_upright = [
            [cos, sin * shape, 0.5 - 0.5 * cos - 0.5 * sin * shape],
            [-sin / shape, cos, 0.5 + 0.5 * sin / shape - 0.5 * cos],
            [0.0, 0.0, 1.0],
        ];
        if let Some(geometry) = &adjustments.geometry {
            to_upright = times(&perspective(geometry), &to_upright);
        }
        let crop = crop.map_or([0.0, 0.0, 1.0, 1.0], |crop| {
            let (x, y, w, h) = crop_region(width.max(1), height.max(1), crop);
            [
                x as f64 / size[0],
                y as f64 / size[1],
                w as f64 / size[0],
                h as f64 / size[1],
            ]
        });
        Self {
            size,
            lens: lens(adjustments.distortion.as_ref()),
            to_upright,
            crop,
        }
    }

    fn map(&self, point: Point, from: View, to: View) -> Option<Point> {
        let [left, top, width, height] = self.crop;
        let mut point = point;
        let mut view = from;
        while view != to {
            (point, view) = match (view, view < to) {
                (View::Photo, _) => (without_lens(point, self.lens)?, View::Upright),
                (View::Upright, true) => {
                    (project(&inverse(&self.to_upright)?, point)?, View::Frame)
                }
                (View::Upright, false) => (with_lens(point, self.lens), View::Photo),
                (View::Frame, true) => (
                    [(point[0] - left) / width, (point[1] - top) / height],
                    View::Result,
                ),
                (View::Frame, false) => (project(&self.to_upright, point)?, View::Upright),
                (View::Result, _) => (
                    [left + point[0] * width, top + point[1] * height],
                    View::Frame,
                ),
            };
        }
        point.iter().all(|value| value.is_finite()).then_some(point)
    }

    /// The part of the frame that shows the photo.
    fn covered(&self) -> Vec<Point> {
        const STEPS: usize = 24;
        // The edges of the photo, which the lens correction bends.
        let steps = if self.lens.is_some() { STEPS } else { 1 };
        let mut photo = Vec::with_capacity(4 * steps);
        for (i, from) in FRAME.iter().enumerate() {
            let to = FRAME[(i + 1) % 4];
            for step in 0..steps {
                let t = step as f64 / steps as f64;
                let edge = [0, 1].map(|axis| from[axis] + (to[axis] - from[axis]) * t);
                // An edge that the correction pushes out of sight is far away.
                let far = edge.map(|value| 0.5 + (value - 0.5) * 10.0);
                photo.push(without_lens(edge, self.lens).unwrap_or(far));
            }
        }
        let photo = clip_to(photo, &FRAME);
        // The part of the upright photo that the frame shows, up to the horizon.
        let depth = self.to_upright[2];
        let most = depth.iter().map(|value| value.abs()).sum::<f64>();
        let visible = clip(
            FRAME.to_vec(),
            [-depth[0], -depth[1]],
            depth[2] - 1e-3 * most,
        );
        let visible: Option<Vec<Point>> = visible
            .into_iter()
            .map(|point| project(&self.to_upright, point))
            .collect();
        let (Some(visible), Some(back)) = (visible, inverse(&self.to_upright)) else {
            return Vec::new();
        };
        let shown = clip_to(photo, &visible);
        let shown: Vec<Point> = shown
            .into_iter()
            .filter_map(|point| project(&back, point))
            .map(|point| point.map(|value| value.clamp(0.0, 1.0)))
            .collect();
        without_repeats(shown)
    }

    fn shows_photo(&self, point: Point) -> bool {
        let inside = |p: Point| p.iter().all(|value| (-1e-6..=1.0 + 1e-6).contains(value));
        self.map(point, View::Frame, View::Upright)
            .is_some_and(|upright| inside(upright) && inside(with_lens(upright, self.lens)))
    }
}

fn lens(distortion: Option<&LensDistortionSettings>) -> Option<(f64, f64)> {
    distortion
        .filter(|d| d.k1.abs() > 1e-5 || d.k2.abs() > 1e-5)
        .map(|d| (d.k1 as f64, d.k2 as f64))
}

fn with_lens([x, y]: Point, lens: Option<(f64, f64)>) -> Point {
    let Some((k1, k2)) = lens else {
        return [x, y];
    };
    let (dx, dy) = (x - 0.5, y - 0.5);
    let r2 = dx * dx + dy * dy;
    let scale = 1.0 + k1 * r2 + k2 * r2 * r2;
    [0.5 + dx * scale, 0.5 + dy * scale]
}

/// None if the correction never shows this point.
fn without_lens([x, y]: Point, lens: Option<(f64, f64)>) -> Option<Point> {
    let Some((k1, k2)) = lens else {
        return Some([x, y]);
    };
    let (dx, dy) = (x - 0.5, y - 0.5);
    let wanted = dx.hypot(dy);
    if wanted < 1e-12 {
        return Some([x, y]);
    }
    let reached = |r: f64| r * (1.0 + k1 * r * r + k2 * r.powi(4));
    // The nearest solution, as others lie where the correction folds the photo.
    const STEP: f64 = 0.02;
    let end = (1..=100)
        .map(|i| i as f64 * STEP)
        .find(|r| reached(*r) >= wanted)?;
    let (mut low, mut high) = (end - STEP, end);
    for _ in 0..48 {
        let middle = (low + high) / 2.0;
        if reached(middle) < wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    let scale = (low + high) / 2.0 / wanted;
    Some([0.5 + dx * scale, 0.5 + dy * scale])
}

/// Moves points from one view to another. None for a point that is not in the other one,
/// for example behind the horizon. Points beside the photo are fine.
pub fn map_points(
    width: u32,
    height: u32,
    adjustments: &QuickFixAdjustments,
    points: &[[f32; 2]],
    from: View,
    to: View,
) -> Vec<Option<[f32; 2]>> {
    let views = Views::new(width, height, adjustments);
    points
        .iter()
        .map(|point| views.map(point.map(f64::from), from, to))
        .map(|point| point.map(|point| point.map(|value| value as f32)))
        .collect()
}

/// Keeps the side of a polygon where `normal · point <= limit`.
fn clip(polygon: Vec<Point>, normal: Point, limit: f64) -> Vec<Point> {
    let tolerance = 1e-9 * (1.0 + limit.abs());
    let above = |p: Point| p[0] * normal[0] + p[1] * normal[1] - limit;
    let mut kept = Vec::with_capacity(polygon.len() + 1);
    for (i, &point) in polygon.iter().enumerate() {
        let next = polygon[(i + 1) % polygon.len()];
        let (here, there) = (above(point), above(next));
        if here <= tolerance {
            kept.push(point);
        }
        if (here <= tolerance) != (there <= tolerance) {
            let t = (here / (here - there)).clamp(0.0, 1.0);
            kept.push([0, 1].map(|axis| point[axis] + (next[axis] - point[axis]) * t));
        }
    }
    kept
}

/// The sides of a convex polygon as normals that point out of it, and limits.
fn sides(polygon: &[Point]) -> Vec<(Point, f64)> {
    let turn = area(polygon).signum();
    let next = polygon.iter().cycle().skip(1);
    let sides = polygon.iter().zip(next).filter_map(|(a, b)| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy);
        (length > 1e-9).then(|| {
            let normal = [dy / length * turn, -dx / length * turn];
            (normal, normal[0] * a[0] + normal[1] * a[1])
        })
    });
    sides.collect()
}

fn clip_to(polygon: Vec<Point>, other: &[Point]) -> Vec<Point> {
    sides(other)
        .into_iter()
        .fold(polygon, |rest, (normal, limit)| clip(rest, normal, limit))
}

/// More than 0 if the points go round clockwise on the screen.
fn area(polygon: &[Point]) -> f64 {
    let next = polygon.iter().cycle().skip(1);
    let parts = polygon.iter().zip(next);
    parts.map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f64>() / 2.0
}

fn without_repeats(mut polygon: Vec<Point>) -> Vec<Point> {
    let same = |a: &Point, b: &Point| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-7;
    polygon.dedup_by(|a, b| same(a, b));
    while polygon.len() > 1 && same(&polygon[0], &polygon[polygon.len() - 1]) {
        polygon.pop();
    }
    if polygon.len() < 3 {
        polygon.clear();
    } else if area(&polygon) < 0.0 {
        polygon.reverse();
    }
    polygon
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoveredArea {
    /// Clockwise, as fractions of the frame, like the rectangle of a crop.
    pub polygon: Vec<[f32; 2]>,
    /// The part of the frame that shows the photo, from 0 to 1.
    pub share: f32,
    /// Whether no part of the frame is empty.
    pub complete: bool,
}

/// The part of the frame, before the crop, that shows the photo.
pub fn covered_area(width: u32, height: u32, adjustments: &QuickFixAdjustments) -> CoveredArea {
    let polygon = Views::new(width, height, adjustments).covered();
    let share = area(&polygon).min(1.0);
    CoveredArea {
        polygon: polygon.iter().map(|p| p.map(|v| v as f32)).collect(),
        share: share as f32,
        complete: share > 1.0 - 1e-6,
    }
}

/// The largest crop without empty corners, for the rotation in `adjustments`.
///
/// `aspect` is width / height in pixels. `inside` is the crop that is wished for: the
/// result lies inside of it and as close to its middle as possible, and is the same if
/// it already fits. Without `aspect`, the shape is that of `inside` or of the photo.
/// `inside` does not count if it shows nothing of the photo.
///
/// None if (almost) nothing of the photo is visible.
pub fn largest_crop(
    width: u32,
    height: u32,
    adjustments: &QuickFixAdjustments,
    aspect: Option<f32>,
    inside: Option<&CropRect>,
) -> Option<CropRect> {
    let views = Views::new(width, height, adjustments);
    let [w, h] = views.size;
    let covered: Vec<Point> = views
        .covered()
        .iter()
        .map(|p| [p[0] * w, p[1] * h])
        .collect();
    if covered.len() < 3 {
        return None;
    }
    // A little less, since rounding a crop to whole pixels moves its edges by up to half a
    // pixel. The frame needs no such margin.
    let margin = (1e-3 * w.max(h)).max(0.6);
    let limits: Vec<(Point, f64)> = sides(&covered)
        .into_iter()
        .filter(|(normal, limit)| {
            // Left, top, right or bottom.
            let straight = normal[0].abs().max(normal[1].abs()) > 1.0 - 1e-9;
            let end = normal[0].max(0.0) * w + normal[1].max(0.0) * h;
            !(straight && (limit - end).abs() < 1e-3)
        })
        .map(|(normal, limit)| (normal, limit - margin))
        .collect();
    let aspect = aspect.filter(|aspect| aspect.is_finite() && *aspect > 0.0);
    let wish = inside.and_then(|rect| {
        let left = (rect.x as f64).clamp(0.0, 1.0) * w;
        let top = (rect.y as f64).clamp(0.0, 1.0) * h;
        let right = ((rect.x + rect.width) as f64).clamp(0.0, 1.0) * w;
        let bottom = ((rect.y + rect.height) as f64).clamp(0.0, 1.0) * h;
        (right - left >= 1.0 && bottom - top >= 1.0).then_some([left, top, right, bottom])
    });
    let find = |[left, top, right, bottom]: [f64; 4]| {
        let shape = aspect.map_or((right - left) / (bottom - top), f64::from);
        largest_in_box([left, top, right, bottom], shape, &limits)
    };
    let mut found = wish
        .and_then(find)
        .or_else(|| find([0.0, 0.0, w, h]))
        .map(|[x, y, width, height]| [x / w, y / h, width / w, height / h])?;
    // The limits are exact unless the lens correction bends the edges inwards.
    let fits = |[x, y, width, height]: [f64; 4]| {
        const STEPS: usize = 16;
        (0..=STEPS).all(|step| {
            let t = step as f64 / STEPS as f64;
            [[t, 0.0], [t, 1.0], [0.0, t], [1.0, t]]
                .iter()
                .all(|p| views.shows_photo([x + p[0] * width, y + p[1] * height]))
        })
    };
    for _ in 0..200 {
        if fits(found) {
            break;
        }
        let [x, y, width, height] = found;
        found = [
            x + width * 0.005,
            y + height * 0.005,
            width * 0.99,
            height * 0.99,
        ];
    }
    let [x, y, width, height] = found.map(|value| value as f32);
    (width > 0.01 && height > 0.01).then_some(CropRect {
        x,
        y,
        width,
        height,
    })
}

/// The largest rectangle of a shape in a box that keeps to all limits, as left, top,
/// width and height.
fn largest_in_box(bounds: [f64; 4], shape: f64, limits: &[(Point, f64)]) -> Option<[f64; 4]> {
    let [left, top, right, bottom] = bounds;
    // Where the middle of a rectangle with this height can be.
    let middles = |height: f64| {
        let (x, y) = (height * shape / 2.0, height / 2.0);
        let (left, right) = (left + x, (right - x).max(left + x));
        let (top, bottom) = (top + y, (bottom - y).max(top + y));
        let all = vec![[left, top], [right, top], [right, bottom], [left, bottom]];
        limits.iter().fold(all, |rest, (normal, limit)| {
            clip(
                rest,
                *normal,
                limit - normal[0].abs() * x - normal[1].abs() * y,
            )
        })
    };
    let most = ((right - left) / shape).min(bottom - top);
    let mut height = most;
    if middles(most).is_empty() {
        let (mut low, mut high) = (0.0, most);
        for _ in 0..40 {
            let middle = (low + high) / 2.0;
            if middles(middle).is_empty() {
                high = middle;
            } else {
                low = middle;
            }
        }
        height = low;
    }
    let possible = middles(height);
    let wanted = [(left + right) / 2.0, (top + bottom) / 2.0];
    let [x, y] = nearest(&possible, wanted)?;
    let width = height * shape;
    Some([x - width / 2.0, y - height / 2.0, width, height])
}

/// The point of a convex polygon that is closest to `wanted`.
fn nearest(polygon: &[Point], wanted: Point) -> Option<Point> {
    let limits = sides(polygon);
    let inside = |(n, limit): &(Point, f64)| n[0] * wanted[0] + n[1] * wanted[1] <= limit + 1e-9;
    if area(polygon).abs() > 1e-9 && limits.iter().all(inside) {
        return Some(wanted);
    }
    let next = polygon.iter().cycle().skip(1);
    let on_edges = polygon.iter().zip(next).map(|(a, b)| {
        let along = [b[0] - a[0], b[1] - a[1]];
        let length = (along[0] * along[0] + along[1] * along[1]).max(1e-18);
        let t = ((wanted[0] - a[0]) * along[0] + (wanted[1] - a[1]) * along[1]) / length;
        [0, 1].map(|axis| a[axis] + along[axis] * t.clamp(0.0, 1.0))
    });
    let distance = |p: &Point| (p[0] - wanted[0]).hypot(p[1] - wanted[1]);
    on_edges.min_by(|a, b| distance(a).total_cmp(&distance(b)))
}
