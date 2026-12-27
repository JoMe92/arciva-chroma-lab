//! Finds lines of buildings that run together, for [`crate::guides`].
//!
//! Neighbouring pixels whose edges point in the same direction form straight pieces (as
//! in "LSD: a Line Segment Detector", von Gioi et al.). Then every pair of them suggests
//! a point where lines could meet, and the one that most others agree with wins.

use crate::guides::{
    corners_from_guides, line_through, meeting_point, GuideDirection, GuideLine, GuideMode, Guides,
    FOCAL_LENGTH,
};
use crate::perspective::{cross, dot, map_points, View};
use crate::{LensDistortionSettings, QuickFixAdjustments};

/// Larger pictures are made smaller first, as details do not help.
const LONG_EDGE: usize = 900;
/// The weakest edge that counts, as a difference in brightness of neighbours.
const WEAKEST_EDGE: f32 = 4.0;
/// By how much a line may miss the meeting point, as the sine of the angle.
const TOLERANCE: f64 = 0.0175;
/// Lines that are turned further than this do not belong to the direction.
const FARTHEST_SLANT: f64 = 40.0;
/// Photos with a stronger perspective were meant to look like that.
const FARTHEST_TURN: f64 = 38.0;
/// How many different lines have to agree, and which part of all of them.
const FEWEST_LINES: usize = 4;
const SMALLEST_SHARE: f64 = 0.5;

struct Gray {
    width: usize,
    height: usize,
    pixels: Vec<f32>,
}

/// A straight piece in units of the long edge around the middle of the photo.
#[derive(Clone, Copy)]
struct Piece {
    from: [f64; 2],
    to: [f64; 2],
    length: f64,
}

/// Lines that run together, two for each direction, or None if there are none that are
/// clear enough. `gray` has one byte for each pixel.
///
/// With [`GuideMode::Vertical`] or [`GuideMode::Horizontal`], only these are looked for.
pub fn find_guides(gray: &[u8], width: u32, height: u32, mode: GuideMode) -> Option<Guides> {
    let (w, h) = (width as usize, height as usize);
    if gray.len() != w * h || w.min(h) < 64 {
        return None;
    }
    let image = prepared(gray, w, h);
    let pieces = straight_pieces(&image);
    let long = image.width.max(image.height) as f64;
    let size = [image.width as f64 / long, image.height as f64 / long];

    let find = |direction: GuideDirection| {
        let wanted = match mode {
            GuideMode::Vertical => direction == GuideDirection::Vertical,
            GuideMode::Horizontal => direction == GuideDirection::Horizontal,
            GuideMode::Both | GuideMode::Auto => true,
        };
        if !wanted {
            return Vec::new();
        }
        let lines = meeting_lines(&pieces, direction, size).unwrap_or_default();
        let place = |p: [f64; 2]| [0, 1].map(|axis| (p[axis] / size[axis] + 0.5) as f32);
        let guides = lines.into_iter().map(|[from, to]| GuideLine {
            from: place(from),
            to: place(to),
            direction: Some(direction),
        });
        guides.collect()
    };
    let vertical: Vec<GuideLine> = find(GuideDirection::Vertical);
    let horizontal: Vec<GuideLine> = find(GuideDirection::Horizontal);
    // Both if possible, or else one of them.
    let both = [vertical.clone(), horizontal.clone()].concat();
    [both, vertical, horizontal].into_iter().find_map(|lines| {
        let guides = Guides {
            mode: GuideMode::Auto,
            lines,
            strength: 1.0,
            aspect: 0.0,
        };
        let works = corners_from_guides(width, height, &guides).is_ok();
        works.then_some(guides)
    })
}

/// Smaller and a little softer.
fn prepared(gray: &[u8], width: usize, height: usize) -> Gray {
    let step = width.max(height).div_ceil(LONG_EDGE).max(1);
    let (w, h) = (width / step, height / step);
    let share = 1.0 / (step * step) as f32;
    let mut pixels = vec![0.0f32; w * h];
    for (y, row) in pixels.chunks_exact_mut(w).enumerate() {
        for line in gray[y * step * width..].chunks_exact(width).take(step) {
            for (sum, block) in row.iter_mut().zip(line.chunks_exact(step)) {
                *sum += block.iter().map(|value| *value as u32).sum::<u32>() as f32 * share;
            }
        }
    }
    let soften = |a: f32, b: f32, c: f32| 0.25 * a + 0.5 * b + 0.25 * c;
    let mut across = pixels.clone();
    for (out, row) in across.chunks_exact_mut(w).zip(pixels.chunks_exact(w)) {
        for (out, around) in out[1..].iter_mut().zip(row.windows(3)) {
            *out = soften(around[0], around[1], around[2]);
        }
    }
    pixels.copy_from_slice(&across);
    for y in 1..h - 1 {
        let (above, rest) = across[(y - 1) * w..].split_at(w);
        let (here, below) = rest.split_at(w);
        let out = &mut pixels[y * w..][..w];
        for (((out, a), b), c) in out.iter_mut().zip(above).zip(here).zip(below) {
            *out = soften(*a, *b, *c);
        }
    }
    Gray {
        width: w,
        height: h,
        pixels,
    }
}

/// Grows regions of pixels whose edges run in the same direction, the strongest first.
fn straight_pieces(image: &Gray) -> Vec<Piece> {
    const LEVELS: usize = 256;
    // 22.5 degrees
    const SAME_DIRECTION: f32 = 0.924;
    let (w, h) = (image.width, image.height);
    let shortest = (w.max(h) as f64 * 0.03).max(16.0);
    // The direction of the edge at each pixel, or 0 without one.
    let mut edges = vec![[0.0f32; 2]; w * h];
    let mut order: Vec<(u8, u32)> = Vec::new();
    // Not the outer pixels, as scans often have a border.
    const BORDER: usize = 3;
    for y in BORDER..h - BORDER {
        let above = &image.pixels[(y - 1) * w..][..w];
        let here = &image.pixels[y * w..][..w];
        let below = &image.pixels[(y + 1) * w..][..w];
        for x in BORDER..w - BORDER {
            let (dx, dy) = (here[x + 1] - here[x - 1], below[x] - above[x]);
            let squared = dx * dx + dy * dy;
            if squared < 4.0 * WEAKEST_EDGE * WEAKEST_EDGE {
                continue;
            }
            let strength = squared.sqrt();
            edges[y * w + x] = [dx / strength, dy / strength];
            order.push((strength.min(LEVELS as f32 - 1.0) as u8, (y * w + x) as u32));
        }
    }
    // Strongest first, in linear time.
    let mut starts = [0usize; LEVELS + 1];
    for (level, _) in &order {
        starts[LEVELS - *level as usize] += 1;
    }
    for i in 1..=LEVELS {
        starts[i] += starts[i - 1];
    }
    let mut sorted = vec![0u32; order.len()];
    for (level, index) in &order {
        let place = &mut starts[LEVELS - 1 - *level as usize];
        sorted[*place] = *index;
        *place += 1;
    }

    let long = w.max(h) as f64;
    let mut pieces = Vec::new();
    let mut region: Vec<u32> = Vec::new();
    for start in sorted {
        let first = edges[start as usize];
        if first == [0.0; 2] {
            continue;
        }
        region.clear();
        region.push(start);
        edges[start as usize] = [0.0; 2];
        let mut sum = first;
        let mut next = 0;
        while next < region.len() {
            let index = region[next] as usize;
            next += 1;
            // No edges touch the border, so all neighbours exist.
            for row in [index - w, index, index + w] {
                for (offset, place) in edges[row - 1..=row + 1].iter_mut().enumerate() {
                    let edge = *place;
                    let along = edge[0] * sum[0] + edge[1] * sum[1];
                    // Pixels without an edge give 0, and those used before as well.
                    if along <= 0.0
                        || along * along
                            < SAME_DIRECTION * SAME_DIRECTION * (sum[0] * sum[0] + sum[1] * sum[1])
                    {
                        continue;
                    }
                    *place = [0.0; 2];
                    sum = [sum[0] + edge[0], sum[1] + edge[1]];
                    region.push((row - 1 + offset) as u32);
                }
            }
        }
        if (region.len() as f64) < shortest {
            continue;
        }
        if let Some([from, to]) = fitted(&region, w, shortest) {
            let place = |p: [f64; 2]| {
                [
                    (p[0] + 0.5 - w as f64 / 2.0) / long,
                    (p[1] + 0.5 - h as f64 / 2.0) / long,
                ]
            };
            pieces.push(Piece {
                from: place(from),
                to: place(to),
                length: (to[0] - from[0]).hypot(to[1] - from[1]) / long,
            });
        }
    }
    pieces.sort_by(|a, b| b.length.total_cmp(&a.length));
    // More would only take time.
    pieces.truncate(400);
    pieces
}

/// The straight line through a region, if it is long and thin.
fn fitted(region: &[u32], width: usize, shortest: f64) -> Option<[[f64; 2]; 2]> {
    let count = region.len() as f64;
    let places = || {
        region.iter().map(|index| {
            let index = *index as usize;
            [(index % width) as f64, (index / width) as f64]
        })
    };
    let (mut x, mut y) = (0.0, 0.0);
    for place in places() {
        x += place[0];
        y += place[1];
    }
    (x, y) = (x / count, y / count);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for place in places() {
        let (dx, dy) = (place[0] - x, place[1] - y);
        xx += dx * dx;
        xy += dx * dy;
        yy += dy * dy;
    }
    let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
    let thickness = (xx * sin * sin - 2.0 * xy * sin * cos + yy * cos * cos) / count;
    if thickness > 2.25 {
        return None;
    }
    let (mut start, mut end) = (0.0f64, 0.0f64);
    for place in places() {
        let along = (place[0] - x) * cos + (place[1] - y) * sin;
        start = start.min(along);
        end = end.max(along);
    }
    // A sparse region is texture and not a line.
    if end - start < shortest || count < 0.8 * (end - start) {
        return None;
    }
    let at = |along: f64| [x + along * cos, y + along * sin];
    Some([at(start), at(end)])
}

/// How far a piece points past `meeting`, as the sine of the angle.
fn miss(piece: &Piece, meeting: [f64; 3]) -> f64 {
    let middle = middle(piece);
    let to_meeting = [
        meeting[0] - middle[0] * meeting[2],
        meeting[1] - middle[1] * meeting[2],
    ];
    let along = [piece.to[0] - piece.from[0], piece.to[1] - piece.from[1]];
    let across = along[0] * to_meeting[1] - along[1] * to_meeting[0];
    let lengths = piece.length * to_meeting[0].hypot(to_meeting[1]);
    across.abs() / lengths.max(1e-12)
}

fn middle(piece: &Piece) -> [f64; 2] {
    [0, 1].map(|axis| (piece.from[axis] + piece.to[axis]) / 2.0)
}

/// Where a line from the middle of a piece to `meeting` crosses the middle of the photo.
fn crossing(piece: &Piece, meeting: [f64; 3], main: usize) -> f64 {
    let middle = middle(piece);
    let to = [0, 1].map(|axis| meeting[axis] - middle[axis] * meeting[2]);
    middle[1 - main] - middle[main] * to[1 - main] / to[main]
}

/// Lines through all pieces that continue each other, like the edges of a row of windows,
/// and their weights. A long line has a much more exact direction than its pieces.
fn joined(pieces: &[&Piece], meeting: [f64; 3], main: usize) -> Vec<([f64; 3], f64)> {
    const SAME_LINE: f64 = 0.003;
    let mut places: Vec<(f64, &Piece)> = pieces
        .iter()
        .map(|piece| (crossing(piece, meeting, main), *piece))
        .collect();
    places.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut lines = Vec::new();
    let mut rest = places.as_slice();
    while let Some((first, _)) = rest.first() {
        let count = rest.partition_point(|(place, _)| place - first < SAME_LINE);
        let (group, others) = rest.split_at(count);
        rest = others;
        // The axis of all ends, where longer pieces count more.
        let ends = || {
            group
                .iter()
                .flat_map(|(_, piece)| [(piece.from, piece.length), (piece.to, piece.length)])
        };
        let total: f64 = ends().map(|(_, weight)| weight).sum();
        let [x, y] =
            [0, 1].map(|axis| ends().map(|(end, weight)| end[axis] * weight).sum::<f64>() / total);
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for (end, weight) in ends() {
            let (dx, dy) = (end[0] - x, end[1] - y);
            xx += weight * dx * dx;
            xy += weight * dx * dy;
            yy += weight * dy * dy;
        }
        let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
        let line = line_through([[x - cos, y - sin], [x + cos, y + sin]]);
        lines.push((line, xx + yy));
    }
    lines
}

/// Two lines that lead to the point where most lines of a direction meet.
fn meeting_lines(
    pieces: &[Piece],
    direction: GuideDirection,
    size: [f64; 2],
) -> Option<[[[f64; 2]; 2]; 2]> {
    // The axis along the lines, and the other one.
    let (main, other) = match direction {
        GuideDirection::Vertical => (1, 0),
        GuideDirection::Horizontal => (0, 1),
    };
    let steepest = FARTHEST_SLANT.to_radians().tan();
    let candidates: Vec<Piece> = pieces
        .iter()
        .filter(|piece| {
            let [along, across] =
                [main, other].map(|axis| (piece.to[axis] - piece.from[axis]).abs());
            across < along * steepest
        })
        .copied()
        .collect();
    if candidates.len() < FEWEST_LINES {
        return None;
    }

    // Every pair of long lines suggests a point.
    const TRIED: usize = 45;
    let least = FARTHEST_TURN.to_radians().cos();
    let plausible = |meeting: [f64; 3]| {
        let ray = [meeting[0], meeting[1], meeting[2] * FOCAL_LENGTH];
        let length = ray.iter().map(|value| value * value).sum::<f64>().sqrt();
        ray[main].abs() >= least * length
    };
    let line = |piece: &Piece| line_through([piece.from, piece.to]);
    let tried = &candidates[..candidates.len().min(TRIED)];
    let mut best = (0.0, [0.0; 3]);
    for (i, a) in tried.iter().enumerate() {
        for b in &tried[i + 1..] {
            // Nearly 0 if one continues the other.
            let meeting = cross(line(a), line(b));
            if dot(meeting, meeting) < 1e-4 || !plausible(meeting) {
                continue;
            }
            let score = candidates.iter().map(|piece| {
                let miss = miss(piece, meeting) / TOLERANCE;
                piece.length * (1.0 - miss * miss).max(0.0)
            });
            let score = score.sum::<f64>();
            if score > best.0 {
                best = (score, meeting);
            }
        }
    }
    let mut meeting = best.1;
    if best.0 <= 0.0 {
        return None;
    }
    let mut agreeing: Vec<&Piece> = Vec::new();
    // Each round joins more pieces, as the point becomes more exact.
    for _ in 0..5 {
        agreeing = candidates
            .iter()
            .filter(|piece| miss(piece, meeting) < TOLERANCE)
            .collect();
        if agreeing.len() < FEWEST_LINES {
            return None;
        }
        meeting = meeting_point(joined(&agreeing, meeting, main).into_iter()).0;
    }
    if !plausible(meeting) {
        return None;
    }

    let total: f64 = candidates.iter().map(|piece| piece.length).sum();
    let agreed: f64 = agreeing.iter().map(|piece| piece.length).sum();
    // Where the lines cross the middle of the photo. Both edges of a beam are one line.
    let mut places: Vec<f64> = agreeing
        .iter()
        .map(|piece| crossing(piece, meeting, main))
        .collect();
    places.sort_by(f64::total_cmp);
    let spread = places[places.len() - 1] - places[0];
    let mut last = f64::MIN;
    let mut different = 0;
    for place in places {
        if place - last > 0.012 {
            different += 1;
            last = place;
        }
    }
    if different < FEWEST_LINES
        || spread < 0.2 * size[other]
        || agreed < SMALLEST_SHARE * total
        || agreed < 0.7 * size[main]
    {
        return None;
    }

    // Long lines that are far apart show best what happens. Some have no room to be long.
    let guide_length = |piece: &Piece| {
        let [from, to] = guide_along(piece, meeting, main, size);
        (to[0] - from[0]).hypot(to[1] - from[1])
    };
    let mut chosen = (0.0, [agreeing[0], agreeing[1]]);
    for (i, a) in agreeing.iter().enumerate() {
        for b in &agreeing[i + 1..] {
            let apart = (middle(a)[other] - middle(b)[other]).abs();
            let shorter = guide_length(a).min(guide_length(b));
            let value = apart * shorter * (a.length * b.length).powf(0.25);
            if value > chosen.0 {
                chosen = (value, [a, b]);
            }
        }
    }
    let [mut first, mut second] = chosen.1;
    if middle(first)[other] > middle(second)[other] {
        (first, second) = (second, first);
    }
    Some([first, second].map(|piece| guide_along(piece, meeting, main, size)))
}

/// A line through the middle of a piece that leads exactly to the meeting point. Short
/// ones become longer, so that there is something to hold.
fn guide_along(piece: &Piece, meeting: [f64; 3], main: usize, size: [f64; 2]) -> [[f64; 2]; 2] {
    let middle = middle(piece);
    let mut along = [0, 1].map(|axis| meeting[axis] - middle[axis] * meeting[2]);
    let length = along[0].hypot(along[1]) * along[main].signum();
    along = along.map(|value| value / length);
    let half = (piece.length / 2.0).max(0.25 * size[main]);
    let room = [-1.0, 1.0].map(|side: f64| {
        // Not beyond the edge of the photo.
        let reach = [0, 1].map(|axis| {
            let step = side * along[axis];
            let edge = size[axis] / 2.0 * step.signum();
            if step.abs() < 1e-9 {
                f64::MAX
            } else {
                (edge - middle[axis]) / step
            }
        });
        reach[0].min(reach[1]).max(0.0)
    });
    // What one side has no room for goes to the other one.
    [(-1.0, room[0], room[1]), (1.0, room[1], room[0])].map(|(side, room, opposite)| {
        let reach = (half + (half - opposite).max(0.0)).min(room);
        [0, 1].map(|axis| middle[axis] + side * along[axis] * reach)
    })
}

/// [`find_guides`] for the pixels of a photo with four bytes each. The lines fit the photo
/// after its lens correction.
pub fn find_guides_in_photo(
    rgba: &[u8],
    width: u32,
    height: u32,
    mode: GuideMode,
    distortion: Option<&LensDistortionSettings>,
) -> Option<Guides> {
    let gray: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| ((p[0] as u32 * 54 + p[1] as u32 * 183 + p[2] as u32 * 19) >> 8) as u8)
        .collect();
    let mut guides = find_guides(&gray, width, height, mode)?;
    let adjustments = QuickFixAdjustments {
        distortion: distortion.cloned(),
        ..Default::default()
    };
    for line in &mut guides.lines {
        let ends = [line.from, line.to];
        let moved = map_points(
            width,
            height,
            &adjustments,
            &ends,
            View::Photo,
            View::Upright,
        );
        (line.from, line.to) = (moved[0]?, moved[1]?);
    }
    Some(guides)
}
