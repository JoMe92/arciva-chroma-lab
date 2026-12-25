//! Finds a ColorChecker Classic in a photo, reads its patches and judges them.
//!
//! The chart is found by its order, not by its frame: evenly colored areas that are about
//! square, in a regular lattice, whose colors a single matrix turns into those of the
//! chart. The last step decides, so that other charts and windows are not mistaken.

use crate::calibrate::{calibrate, Calibration};
use crate::color::{inverse, lab, on_screen, Color, Matrix};
use crate::reference::{Edition, COLUMNS, PATCHES, ROWS, WHITE};
use crate::solve::{least_squares, linear};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// The outer corners of the 24 cells, in pixels: at dark skin, bluish green, black and
/// white. A cell is a patch and half of the gap around it.
pub type Corners = [[f64; 2]; 4];

/// Fewer visible patches than this are not enough to be sure where the chart is.
const FEWEST: usize = 10;
/// How badly a matrix may explain the colors, in encoded values. Finished photos of real
/// charts reached 0.10, another chart with similar colors begins at 0.18.
const MISFIT: f64 = 0.15;
/// Brighter values may be clipped.
const CLIPPED: f64 = 0.97;

/// The perspective of a chart.
#[derive(Debug, Clone)]
pub struct Lattice {
    to_photo: Matrix,
    to_chart: Matrix,
}

fn through(m: &Matrix, [x, y]: [f64; 2]) -> [f64; 2] {
    let [u, v, w] = [0, 1, 2].map(|i| m[i][0] * x + m[i][1] * y + m[i][2]);
    [u / w, v / w]
}

impl Lattice {
    /// None if the corners do not form a convex area in clockwise order.
    pub fn new(corners: &Corners) -> Option<Self> {
        let turns = (0..4).all(|i| {
            let [a, b, c] = [0, 1, 2].map(|k| corners[(i + k) % 4]);
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > 1.0
        });
        let (w, h) = (COLUMNS as f64, ROWS as f64);
        let cells = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        let pairs: Vec<_> = cells.into_iter().zip(*corners).collect();
        turns.then(|| Self::from_pairs(&pairs)).flatten()
    }

    /// From places in the chart and in the photo, at least four.
    fn from_pairs(pairs: &[([f64; 2], [f64; 2])]) -> Option<Self> {
        let count = pairs.len() as f64;
        let mut middle = [0.0; 2];
        for (_, p) in pairs {
            middle = [middle[0] + p[0] / count, middle[1] + p[1] / count];
        }
        let away = |p: &[f64; 2]| (p[0] - middle[0]).hypot(p[1] - middle[1]);
        let size = pairs.iter().map(|(_, p)| away(p)).sum::<f64>() / count;
        let (mut a, mut b) = (vec![0.0; 64], vec![0.0; 8]);
        for ([x, y], p) in pairs {
            let (x, y) = (x - 3.0, y - 2.0);
            let (u, v) = ((p[0] - middle[0]) / size, (p[1] - middle[1]) / size);
            for (row, goal) in [
                ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
                ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
            ] {
                for i in 0..8 {
                    b[i] += row[i] * goal;
                    for k in 0..8 {
                        a[i * 8 + k] += row[i] * row[k];
                    }
                }
            }
        }
        let h = linear(a, b)?;
        let h = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]];
        let back = [
            [size, 0.0, middle[0]],
            [0.0, size, middle[1]],
            [0.0, 0.0, 1.0],
        ];
        let moved = [[1.0, 0.0, -3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]];
        let to_photo = crate::color::product(&back, &crate::color::product(&h, &moved));
        let to_chart = inverse(&to_photo)?;
        Some(Self { to_photo, to_chart })
    }

    /// Column (0 to 6) and row (0 to 4) of a place in the photo.
    pub fn inside(&self, place: [f64; 2]) -> [f64; 2] {
        through(&self.to_chart, place)
    }

    /// The place in the photo.
    pub fn at(&self, cell: [f64; 2]) -> [f64; 2] {
        through(&self.to_photo, cell)
    }

    pub fn corners(&self) -> Corners {
        let (w, h) = (COLUMNS as f64, ROWS as f64);
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|cell| self.at(cell))
    }
}

/// Encoded RGB, row by row.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

#[derive(Debug, Clone, Serialize)]
pub struct Found {
    pub corners: Corners,
    /// How badly a matrix explains the colors. 0 is perfect.
    pub misfit: f64,
    /// How many of the patches were seen themselves.
    pub seen: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Miss {
    Nothing,
    /// There is a lattice of colors, but not that of a ColorChecker Classic.
    OtherChart,
}

/// An evenly colored area that is about square.
#[derive(Clone, Copy)]
struct Square {
    at: [f64; 2],
    side: f64,
}

/// Finds the chart that fits best. A picture of 1600 pixels is enough for charts from
/// about 5 % of its width; larger pictures show smaller ones, and take longer.
pub fn find(picture: Picture, edition: Edition) -> Result<Found, Miss> {
    let Picture {
        width,
        height,
        pixels,
    } = picture;
    if width < 32 || height < 32 || pixels.len() != width * height * 3 {
        return Err(Miss::Nothing);
    }
    let soft = softened(picture);
    let steps = gradient(&soft, width, height);
    let squares = squares(&steps, width, height);
    let wanted = edition.linear();
    let shown = wanted.map(on_screen);
    let mut best: Option<(f64, Found)> = None;
    let mut other = 0;
    for places in lattices(&squares) {
        for (hits, pairs) in windows(&places, &squares) {
            let Some(lattice) = fitted(pairs) else {
                continue;
            };
            let Some(colors) = seen(&soft, width, height, &lattice) else {
                continue;
            };
            let misfit = misfit(&colors, &wanted, &shown);
            other = other.max(if misfit < 1.0 { hits } else { 0 });
            // A window that is off by one column has fewer patches of its own.
            let score = misfit + 0.004 * (PATCHES - hits) as f64;
            if misfit <= MISFIT && best.as_ref().is_none_or(|(b, _)| score < *b) {
                let corners = lattice.corners();
                let found = Found {
                    corners,
                    misfit,
                    seen: hits,
                };
                best = Some((score, found));
            }
        }
    }
    match best {
        Some((_, found)) => Ok(found),
        None if other >= 18 => Err(Miss::OtherChart),
        None => Err(Miss::Nothing),
    }
}

/// The mean of 3x3 pixels, times nine.
fn softened(
    Picture {
        width,
        height,
        pixels,
    }: Picture,
) -> Vec<[i16; 3]> {
    let rows = crate::each(height, |y| {
        let line = |dy: usize| {
            let y = (y + dy).saturating_sub(1).min(height - 1);
            &pixels[y * width * 3..][..width * 3]
        };
        let lines = [line(0), line(1), line(2)];
        let column =
            |x: usize, c: usize| -> i16 { lines.iter().map(|line| line[x * 3 + c] as i16).sum() };
        let row = (0..width).map(|x| {
            let (left, right) = (x.saturating_sub(1), (x + 1).min(width - 1));
            std::array::from_fn(|c| column(left, c) + column(x, c) + column(right, c))
        });
        row.collect::<Vec<[i16; 3]>>()
    });
    rows.concat()
}

/// The largest change around each pixel, in encoded values. The edge counts as a change.
fn gradient(soft: &[[i16; 3]], width: usize, height: usize) -> Vec<u8> {
    let rows = crate::each(height, |y| {
        let mut row = vec![u8::MAX; width];
        if y == 0 || y == height - 1 {
            return row;
        }
        let near = &soft[(y - 1) * width..(y + 2) * width];
        for x in 1..width - 1 {
            let (left, right) = (near[width + x - 1], near[width + x + 1]);
            let (up, down) = (near[x], near[2 * width + x]);
            let change = (0..3)
                .map(|c| (left[c] - right[c]).abs().max((up[c] - down[c]).abs()))
                .fold(0, i16::max);
            row[x] = (change / 9).min(255) as u8;
        }
        row
    });
    rows.concat()
}

/// Looks with several limits: even areas of a sharp photo and of a noisy one differ.
fn squares(steps: &[u8], width: usize, height: usize) -> Vec<Square> {
    let found = crate::each(LIMITS.len(), |i| areas(steps, width, height, LIMITS[i]));
    let mut squares: Vec<Square> = Vec::new();
    for square in found.into_iter().flatten() {
        let same = |s: &Square| {
            let away = (s.at[0] - square.at[0]).hypot(s.at[1] - square.at[1]);
            away < s.side.max(square.side) * 0.3 && s.side < square.side * 1.7
        };
        if !squares.iter().any(same) {
            squares.push(square);
        }
    }
    squares
}

const LIMITS: [u8; 4] = [5, 9, 16, 30];

fn areas(steps: &[u8], width: usize, height: usize, limit: u8) -> Vec<Square> {
    let most = (width.max(height) / 5).pow(2);
    let mut visited: Vec<bool> = steps.iter().map(|&s| s >= limit).collect();
    let (mut found, mut waiting) = (Vec::new(), Vec::new());
    for start in 0..steps.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        waiting.push(start);
        let (mut count, mut sums) = (0usize, [0.0; 5]);
        let (x0, y0) = ((start % width) as f64, (start / width) as f64);
        while let Some(i) = waiting.pop() {
            count += 1;
            // From the first pixel, as squares of large numbers lose their digits.
            let (x, y) = ((i % width) as f64 - x0, (i / width) as f64 - y0);
            for (sum, v) in sums.iter_mut().zip([x, y, x * x, x * y, y * y]) {
                *sum += v;
            }
            // The edge of the picture is never even, so that these exist.
            for next in [i - 1, i + 1, i - width, i + width] {
                if !visited[next] {
                    visited[next] = true;
                    waiting.push(next);
                }
            }
        }
        if !(16..=most).contains(&count) {
            continue;
        }
        let n = count as f64;
        let [x, y, xx, xy, yy] = sums.map(|s| s / n);
        let (xx, xy, yy) = (xx - x * x, xy - x * y, yy - y * y);
        // 1 for each parallelogram.
        let form = n / (12.0 * (xx * yy - xy * xy).max(1e-9).sqrt());
        let (half, spread) = ((xx + yy) / 2.0, ((xx - yy) / 2.0).hypot(xy));
        let long = ((half + spread) / (half - spread).max(1e-9)).sqrt();
        if (0.8..1.09).contains(&form) && long < 2.6 {
            found.push(Square {
                at: [x + x0, y + y0],
                side: n.sqrt(),
            });
        }
    }
    found
}

type Places = BTreeMap<(i32, i32), usize>;

/// Squares in regular rows and columns.
fn lattices(squares: &[Square]) -> Vec<Places> {
    // Squares by their place, so that neighbours are found quickly.
    const ROOM: f64 = 32.0;
    let mut rooms: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let room = |v: f64| (v / ROOM).floor() as i32;
    for (i, s) in squares.iter().enumerate() {
        rooms
            .entry((room(s.at[0]), room(s.at[1])))
            .or_default()
            .push(i);
    }
    let near = |[x, y]: [f64; 2], reach: f64| {
        let mut found = Vec::new();
        for v in room(y - reach)..=room(y + reach) {
            for u in room(x - reach)..=room(x + reach) {
                found.extend(rooms.get(&(u, v)).into_iter().flatten().copied());
            }
        }
        found.retain(|&i| (squares[i].at[0] - x).hypot(squares[i].at[1] - y) <= reach);
        found
    };
    let alike = |a: usize, b: usize| {
        let ratio = squares[a].side / squares[b].side;
        (0.55..1.8).contains(&ratio)
    };
    let mut used = vec![0usize; squares.len()];
    let mut result: Vec<Places> = Vec::new();
    for seed in 0..squares.len() {
        if used[seed] >= FEWEST {
            continue;
        }
        let Square { at, side } = squares[seed];
        let mut around: Vec<([f64; 2], f64)> = near(at, side * 2.4 + 6.0)
            .into_iter()
            .filter(|&i| i != seed && alike(i, seed))
            .map(|i| {
                let v = [squares[i].at[0] - at[0], squares[i].at[1] - at[1]];
                (v, v[0].hypot(v[1]))
            })
            .filter(|(_, length)| *length > side * 0.9)
            .collect();
        around.sort_by(|a, b| a.1.total_cmp(&b.1));
        around.truncate(6);
        let mut best = Places::new();
        for (u, long) in &around {
            for (v, high) in &around {
                let cross = u[0] * v[1] - u[1] * v[0];
                if cross < 0.75 * long * high || !(0.6..1.7).contains(&(long / high)) {
                    continue;
                }
                let places = grown(seed, *u, *v, squares, &near, &alike);
                if places.len() > best.len() {
                    best = places;
                }
            }
        }
        if best.len() >= FEWEST {
            for &i in best.values() {
                used[i] = used[i].max(best.len());
            }
            result.push(best);
        }
    }
    result
}

/// From one square to its neighbours, and on to theirs. The steps follow the squares, as
/// perspective and a curved chart change them.
fn grown(
    seed: usize,
    u: [f64; 2],
    v: [f64; 2],
    squares: &[Square],
    near: &impl Fn([f64; 2], f64) -> Vec<usize>,
    alike: &impl Fn(usize, usize) -> bool,
) -> Places {
    let mut places = Places::from([((0, 0), seed)]);
    let mut taken = vec![seed];
    let mut waiting = VecDeque::from([((0, 0), u, v)]);
    while let Some((cell, u, v)) = waiting.pop_front() {
        let here = squares[places[&cell]].at;
        for (da, db) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
            let next = (cell.0 + da, cell.1 + db);
            // Larger lattices are no chart, but a facade or a keyboard.
            if places.contains_key(&next) || next.0.abs() > 12 || next.1.abs() > 12 {
                continue;
            }
            let (da, db) = (da as f64, db as f64);
            let step: [f64; 2] = std::array::from_fn(|i| u[i] * da + v[i] * db);
            let goal = [here[0] + step[0], here[1] + step[1]];
            let away = |&i: &usize| (squares[i].at[0] - goal[0]).hypot(squares[i].at[1] - goal[1]);
            let hit = near(goal, step[0].hypot(step[1]) * 0.25)
                .into_iter()
                .filter(|i| !taken.contains(i) && alike(*i, places[&cell]))
                .min_by(|a, b| away(a).total_cmp(&away(b)));
            let Some(hit) = hit else { continue };
            let real = [squares[hit].at[0] - here[0], squares[hit].at[1] - here[1]];
            let turned = |old: [f64; 2], share: f64| -> [f64; 2] {
                std::array::from_fn(|i| old[i] * 0.5 + real[i] * share * 0.5)
            };
            let next_u = if da != 0.0 { turned(u, da) } else { u };
            let next_v = if db != 0.0 { turned(v, db) } else { v };
            places.insert(next, hit);
            taken.push(hit);
            waiting.push_back((next, next_u, next_v));
        }
    }
    places
}

type Pairs = Vec<([f64; 2], [f64; 2])>;

/// All ways in which a chart can lie on a lattice, with the number of its patches that
/// were seen.
fn windows(places: &Places, squares: &[Square]) -> Vec<(usize, Pairs)> {
    let range = |axis: fn(&(i32, i32)) -> i32| {
        let values = places.keys().map(axis);
        (values.clone().min().unwrap_or(0), values.max().unwrap_or(0))
    };
    let (a, b) = (range(|c| c.0), range(|c| c.1));
    let mut result = Vec::new();
    for (wide, high) in [(6, 4), (4, 6)] {
        for a0 in a.0 - 2..=a.1 - wide + 3 {
            for b0 in b.0 - 2..=b.1 - high + 3 {
                let inside: Vec<_> = places
                    .iter()
                    .map(|(cell, &i)| ((cell.0 - a0, cell.1 - b0), squares[i].at))
                    .filter(|((a, b), _)| (0..wide).contains(a) && (0..high).contains(b))
                    .collect();
                if inside.len() < FEWEST {
                    continue;
                }
                for turned in [false, true] {
                    let pairs = inside.iter().map(|&((a, b), at)| {
                        let (column, row) = if wide == 6 { (a, b) } else { (b, 3 - a) };
                        let (column, row) = match turned {
                            true => (5 - column, 3 - row),
                            false => (column, row),
                        };
                        ([column as f64 + 0.5, row as f64 + 0.5], at)
                    });
                    result.push((inside.len(), pairs.collect()));
                }
            }
        }
    }
    result
}

/// The perspective of these places, without those that are clearly beside it.
fn fitted(mut pairs: Pairs) -> Option<Lattice> {
    let mut lattice = Lattice::from_pairs(&pairs)?;
    let count = pairs.len();
    pairs.retain(|(cell, at)| {
        let [column, row] = lattice.inside(*at);
        (column - cell[0]).hypot(row - cell[1]) < 0.15
    });
    if pairs.len() < count {
        if pairs.len() < FEWEST {
            return None;
        }
        lattice = Lattice::from_pairs(&pairs)?;
    }
    Lattice::new(&lattice.corners())
}

/// The encoded colors in the middle of the patches. None if the chart is not wholly in the
/// picture.
fn seen(soft: &[[i16; 3]], width: usize, height: usize, lattice: &Lattice) -> Option<[Color; 24]> {
    let mut colors = [[0.0; 3]; PATCHES];
    for (i, color) in colors.iter_mut().enumerate() {
        for k in 0..9 {
            let [dx, dy] = [k % 3, k / 3].map(|v| 0.35 + 0.15 * v as f64);
            let [x, y] = lattice.at([(i % COLUMNS) as f64 + dx, (i / COLUMNS) as f64 + dy]);
            let inside = x >= 0.0 && y >= 0.0 && x < width as f64 && y < height as f64;
            if !inside {
                return None;
            }
            let pixel = soft[y as usize * width + x as usize];
            for c in 0..3 {
                color[c] += pixel[c] as f64 / (81.0 * 255.0);
            }
        }
    }
    Some(colors)
}

/// How badly one matrix explains the colors, for the contrast that suits the photo best.
fn misfit(colors: &[Color; PATCHES], wanted: &[Color; PATCHES], shown: &[Color; PATCHES]) -> f64 {
    let bright = |i: usize| colors[i].iter().sum::<f64>();
    // The grays have an order that no matrix can change.
    let falls = (WHITE..PATCHES - 1).all(|i| bright(i) >= bright(i + 1) * 0.97);
    if !falls || bright(WHITE) < bright(PATCHES - 1) * 1.6 {
        return 1.0;
    }
    let used: Vec<usize> = (0..PATCHES)
        .filter(|&i| colors[i].iter().all(|v| *v < CLIPPED))
        .collect();
    if used.len() < 14 {
        return 1.0;
    }
    let of = |power: f64| {
        let light: Vec<Color> = colors.iter().map(|c| c.map(|v| v.powf(power))).collect();
        let mut a = [0.0; 9];
        for &i in &used {
            for k in 0..9 {
                a[k] += light[i][k / 3] * light[i][k % 3];
            }
        }
        let mut matrix = [[0.0; 3]; 3];
        for (c, row) in matrix.iter_mut().enumerate() {
            let mut b = vec![0.0; 3];
            for &i in &used {
                for k in 0..3 {
                    b[k] += light[i][k] * wanted[i][c];
                }
            }
            match linear(a.to_vec(), b) {
                Some(x) => row.copy_from_slice(&x),
                None => return 1.0,
            }
        }
        let mut sum = 0.0;
        for &i in &used {
            let color = on_screen(crate::color::times(&matrix, light[i]));
            sum += (0..3)
                .map(|c| (color[c] - shown[i][c]).powi(2))
                .sum::<f64>();
        }
        (sum / (3 * used.len()) as f64).sqrt()
    };
    [1.7, 2.2, 2.8].map(of).into_iter().fold(1.0, f64::min)
}

/// What was read from one patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Patch {
    /// Linear, the median of the middle of the patch.
    pub color: Color,
    /// How much its parts differ, as a share of its brightness.
    pub uneven: f64,
    /// The share that may be clipped.
    pub clipped: f64,
}

/// Reads the 24 patches. `at` gives the linear color of a pixel. None if a part of the
/// chart is outside of the photo.
pub fn read(
    width: usize,
    height: usize,
    at: impl Fn(usize, usize) -> Color + Sync,
    corners: &Corners,
) -> Option<Vec<Patch>> {
    /// Points per side, in blocks of eight.
    const POINTS: usize = 40;
    let lattice = Lattice::new(corners)?;
    let size = [width as f64, height as f64];
    if corners
        .iter()
        .any(|c| (0..2).any(|i| !(-0.5..=size[i] + 0.5).contains(&c[i])))
    {
        return None;
    }
    let patches = crate::each(PATCHES, |i| {
        let (column, row) = ((i % COLUMNS) as f64, (i / COLUMNS) as f64);
        let mut channels: [Vec<f64>; 3] = Default::default();
        let mut blocks = [0.0; 25];
        let mut clipped = 0;
        for k in 0..POINTS * POINTS {
            let part = |v: usize| 0.25 + 0.5 * (v as f64 + 0.5) / POINTS as f64;
            let place = lattice.at([column + part(k % POINTS), row + part(k / POINTS)]);
            let pixel: [usize; 2] =
                std::array::from_fn(|i| (place[i].max(0.0) as usize).min([width, height][i] - 1));
            let color = at(pixel[0], pixel[1]);
            clipped += color.iter().any(|v| *v >= CLIPPED) as usize;
            for c in 0..3 {
                channels[c].push(color[c]);
            }
            blocks[k / POINTS / 8 * 5 + k % POINTS / 8] += color.iter().sum::<f64>() / 64.0;
        }
        let color = channels.map(|mut values| {
            let middle = values.len() / 2;
            *values.select_nth_unstable_by(middle, f64::total_cmp).1
        });
        let most = blocks.iter().copied().fold(0.0, f64::max);
        let least = blocks.iter().copied().fold(f64::MAX, f64::min);
        Patch {
            color,
            uneven: (most - least) / color.iter().sum::<f64>().max(1e-6),
            clipped: clipped as f64 / (POINTS * POINTS) as f64,
        }
    });
    Some(patches)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum Warning {
    /// These patches may be clipped and were left out.
    TooBright { patches: Vec<usize> },
    /// Even white is dark, so noise plays a part.
    TooDark,
    /// A patch is only a few pixels large.
    TooSmall,
    /// One side of the chart gets more light, in stops.
    Uneven { stops: f64 },
    /// A lamp or the sky is reflected in these patches.
    Reflections { patches: Vec<usize> },
    /// These patches do not have their color and were left out.
    Covered { patches: Vec<usize> },
}

#[derive(Debug, Clone, Serialize)]
pub struct Reading {
    pub patches: Vec<Patch>,
    pub used: Vec<bool>,
    pub calibration: Calibration,
    pub warnings: Vec<Warning>,
}

/// Judges the patches and calculates the matrix. None if too few of them can be used.
pub fn examine(patches: Vec<Patch>, corners: &Corners, edition: Edition) -> Option<Reading> {
    if patches.len() != PATCHES {
        return None;
    }
    let mut warnings = Vec::new();
    let which = |test: &dyn Fn(usize) -> bool| (0..PATCHES).filter(|&i| test(i)).collect();
    let bright: Vec<usize> = which(&|i| patches[i].clipped > 0.02);
    let measured: Vec<Color> = patches.iter().map(|p| p.color).collect();
    let mut used: Vec<bool> = (0..PATCHES).map(|i| !bright.contains(&i)).collect();
    if !bright.is_empty() {
        warnings.push(Warning::TooBright { patches: bright });
    }
    let top = measured[WHITE].iter().copied().fold(0.0, f64::max);
    if top < 0.05 {
        warnings.push(Warning::TooDark);
    }
    let side = |i: usize| {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        (a[0] - b[0]).hypot(a[1] - b[1]) / [6.0, 4.0][i % 2]
    };
    if (0..4).map(side).fold(f64::MAX, f64::min) < 10.0 {
        warnings.push(Warning::TooSmall);
    }

    let mut calibration = calibrate(&measured, edition, &used)?;
    let mut away: Vec<f64> = calibration.differences.iter().flatten().copied().collect();
    away.sort_by(f64::total_cmp);
    let usual = away[away.len() / 2];
    let covered: Vec<usize> =
        which(&|i| calibration.differences[i].is_some_and(|d| d > 12.0_f64.max(usual * 5.0)));
    if !covered.is_empty() && covered.len() <= 6 {
        for &i in &covered {
            used[i] = false;
        }
        calibration = calibrate(&measured, edition, &used)?;
        warnings.push(Warning::Covered { patches: covered });
    }
    let stops = slope(&calibration, edition, &used);
    if stops > 0.35 {
        warnings.push(Warning::Uneven { stops });
    }
    let shining: Vec<usize> =
        which(&|i| used[i] && patches[i].uneven > 0.35 && measured[i][1] > top * 0.03);
    if !shining.is_empty() {
        warnings.push(Warning::Reflections { patches: shining });
    }
    Some(Reading {
        patches,
        used,
        calibration,
        warnings,
    })
}

/// How much brighter one side of the chart is than the other one, in stops.
fn slope(calibration: &Calibration, edition: Edition, used: &[bool]) -> f64 {
    let wanted = edition.linear();
    // Black has too much glare to say something about the light.
    let places: Vec<usize> = (0..PATCHES - 1)
        .filter(|&i| used[i] && lab(wanted[i])[0] > 30.0)
        .collect();
    let miss = |x: &[f64]| {
        let one = |&i: &usize| {
            let seen = calibration.colors[i][1].max(1e-6) / wanted[i][1];
            let (column, row) = ((i % COLUMNS) as f64 / 5.0, (i / COLUMNS) as f64 / 3.0);
            (seen.log2() - x[0] - x[1] * (column - 0.5) - x[2] * (row - 0.5)) * 10.0
        };
        places.iter().map(one).collect()
    };
    let x = least_squares(vec![0.0; 3], places.len(), 1.0, 20, miss);
    x[1].hypot(x[2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::decode;
    use crate::drawn::{Dice, Scene};

    fn right(found: &Corners, real: &Corners) -> bool {
        let wide = (real[1][0] - real[0][0]).hypot(real[1][1] - real[0][1]);
        let away = |(a, b): (&[f64; 2], &[f64; 2])| (a[0] - b[0]).hypot(a[1] - b[1]);
        found.iter().zip(real).all(|pair| away(pair) < wide * 0.04)
    }

    /// How many of `count` drawn charts are found where they are.
    fn hits(scene: Scene, turned: bool, count: u64) -> usize {
        let one = |seed: usize| {
            let mut dice = Dice(seed as u64 + 1);
            let mut scene = scene.clone();
            scene.degrees = match turned {
                true => dice.between(-180.0, 180.0),
                false => dice.between(-4.0, 4.0),
            };
            let (pixels, corners) = scene.draw(&mut dice);
            let picture = Picture {
                width: scene.width,
                height: scene.height,
                pixels: &pixels,
            };
            match find(picture, Edition::Current) {
                Ok(found) if right(&found.corners, &corners) => 1,
                Ok(found) => panic!("wrong place: {found:?} instead of {corners:?}"),
                Err(_) => 0,
            }
        };
        crate::each(count as usize, one).into_iter().sum()
    }

    #[test]
    fn charts_are_found() {
        let usual = Scene::default;
        assert_eq!(hits(usual(), false, 8), 8);
        assert_eq!(hits(usual(), true, 8), 8, "turned");
        assert!(
            hits(
                Scene {
                    share: 0.12,
                    ..usual()
                },
                true,
                8
            ) >= 7,
            "small"
        );
        assert!(
            hits(
                Scene {
                    share: 0.85,
                    ..usual()
                },
                false,
                8
            ) >= 7,
            "large"
        );
        assert!(
            hits(
                Scene {
                    oblique: 0.08,
                    ..usual()
                },
                true,
                8
            ) >= 7,
            "oblique"
        );
        assert!(
            hits(
                Scene {
                    stops: -2.0,
                    ..usual()
                },
                true,
                8
            ) >= 7,
            "dark"
        );
        assert!(
            hits(
                Scene {
                    light: [1.4, 1.0, 0.45],
                    ..usual()
                },
                true,
                8
            ) >= 7,
            "warm"
        );
        assert!(hits(Scene { blur: 5, ..usual() }, true, 8) >= 7, "blurred");
    }

    #[test]
    fn other_colors_are_refused() {
        let mut dice = Dice(5);
        for _ in 0..6 {
            let patches = std::array::from_fn(|_| std::array::from_fn(|_| dice.roll()));
            let scene = Scene {
                patches,
                ..Scene::default()
            };
            let (pixels, _) = scene.draw(&mut dice);
            let picture = Picture {
                width: 1600,
                height: 1067,
                pixels: &pixels,
            };
            assert!(find(picture, Edition::Current).is_err());
        }
    }

    #[test]
    fn a_picture_without_a_chart_has_none() {
        let gray = vec![128; 200 * 100 * 3];
        let picture = Picture {
            width: 200,
            height: 100,
            pixels: &gray,
        };
        assert_eq!(find(picture, Edition::Current).unwrap_err(), Miss::Nothing);
        let wrong = Picture {
            width: 300,
            height: 100,
            pixels: &gray,
        };
        assert_eq!(find(wrong, Edition::Current).unwrap_err(), Miss::Nothing);
    }

    fn examined(scene: &Scene, change: impl Fn(usize, usize, Color) -> Color + Sync) -> Reading {
        let (pixels, corners) = scene.draw(&mut Dice(9));
        let at = |x: usize, y: usize| {
            let i = (y * scene.width + x) * 3;
            let color = std::array::from_fn(|c| decode(pixels[i + c] as f64 / 255.0));
            change(x, y, color)
        };
        let patches = read(scene.width, scene.height, at, &corners).unwrap();
        examine(patches, &corners, Edition::Current).unwrap()
    }

    #[test]
    fn a_good_photo_has_no_warnings() {
        let scene = Scene {
            stops: -0.5,
            noise: 0.004,
            ..Scene::default()
        };
        let reading = examined(&scene, |_, _, c| c);
        assert_eq!(reading.warnings, []);
        assert!(
            reading.calibration.average < 1.5,
            "{:?}",
            reading.calibration
        );
    }

    #[test]
    fn bad_photos_are_noticed() {
        let scene = Scene {
            stops: -0.5,
            noise: 0.004,
            ..Scene::default()
        };
        let has = |reading: &Reading, test: fn(&Warning) -> bool| {
            assert!(reading.warnings.iter().any(test), "{:?}", reading.warnings);
        };
        let bright = examined(
            &Scene {
                stops: 0.6,
                ..scene.clone()
            },
            |_, _, c| c,
        );
        has(
            &bright,
            |w| matches!(w, Warning::TooBright { patches } if patches.contains(&18)),
        );
        let small = examined(
            &Scene {
                share: 0.03,
                ..scene.clone()
            },
            |_, _, c| c,
        );
        has(&small, |w| matches!(w, Warning::TooSmall));
        let (_, corners) = scene.draw(&mut Dice(9));
        let left = corners[0][0];
        let wide = corners[1][0] - left;
        let uneven = examined(&scene, |x, _, c| {
            c.map(|v| v * (-(x as f64 - left) / wide * 0.8).exp2())
        });
        has(
            &uneven,
            |w| matches!(w, Warning::Uneven { stops } if (0.4..1.0).contains(stops)),
        );
        let mut patches = scene.patches;
        patches[13] = [0.8, 0.6, 0.5];
        let covered = examined(
            &Scene {
                patches,
                ..scene.clone()
            },
            |_, _, c| c,
        );
        has(
            &covered,
            |w| matches!(w, Warning::Covered { patches } if *patches == [13]),
        );
        assert!(covered.calibration.average < 1.5);
    }

    #[test]
    fn corners_must_make_sense() {
        let good = [[10.0, 10.0], [70.0, 12.0], [68.0, 52.0], [9.0, 50.0]];
        let lattice = Lattice::new(&good).unwrap();
        for (a, b) in lattice.corners().iter().zip(good) {
            assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        }
        let [column, row] = lattice.inside(lattice.at([2.5, 1.5]));
        assert!((column - 2.5).abs() < 1e-9 && (row - 1.5).abs() < 1e-9);
        assert!(Lattice::new(&[good[1], good[0], good[2], good[3]]).is_none());
        assert!(Lattice::new(&[good[0]; 4]).is_none());
        assert!(read(60, 60, |_, _| [0.5; 3], &good).is_none());
    }
}
