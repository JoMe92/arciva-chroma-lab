//! Tests of corners, guides and found lines with a building that a virtual camera sees.

use crate::guides::{
    corners_from_guides, GuideDirection, GuideLine, GuideMode, GuideProblem, Guides,
};
use crate::lines::{find_guides, find_guides_in_photo};
use crate::operations::{final_render_tiled, process_frame_internal, PreviewPipeline};
use crate::perspective::{covered_area, largest_crop, map_points, Corners, View};
use crate::{CropRect, CropSettings, QuickFixAdjustments};

const SIZE: (u32, u32) = (900, 600);

fn parse(json: &str) -> QuickFixAdjustments {
    serde_json::from_str(json).unwrap()
}

fn with_corners(corners: Corners) -> QuickFixAdjustments {
    parse(&format!(r#"{{"geometry":{{"corners":{corners:?}}}}}"#))
}

/// A camera in front of a wall. Angles in degrees, the focal length as a part of the long edge.
#[derive(Clone, Copy, Debug)]
struct Camera {
    up: f64,
    side: f64,
    roll: f64,
    focal: f64,
}

impl Camera {
    /// The direction of a point of the wall, in front of the straight camera, for this one.
    fn turned(&self, [x, y, z]: [f64; 3], back: bool) -> [f64; 3] {
        let around_y = |[x, y, z]: [f64; 3], (s, c): (f64, f64)| [x * c + z * s, y, z * c - x * s];
        let around_x = |[x, y, z]: [f64; 3], (s, c): (f64, f64)| [x, y * c + z * s, z * c - y * s];
        let around_z = |[x, y, z]: [f64; 3], (s, c): (f64, f64)| [x * c - y * s, x * s + y * c, z];
        let [side, up, roll] = [self.side, self.up, self.roll].map(f64::to_radians);
        if back {
            let p = around_z([x, y, z], (-roll).sin_cos());
            around_y(around_x(p, (-up).sin_cos()), (-side).sin_cos())
        } else {
            let p = around_x(around_y([x, y, z], side.sin_cos()), up.sin_cos());
            around_z(p, roll.sin_cos())
        }
    }

    /// Where the photo shows a point of the wall, as fractions.
    fn sees(&self, wall: [f64; 2]) -> [f64; 2] {
        let [x, y, z] = self.turned([wall[0], wall[1], 1.0], false);
        let shape = SIZE.1 as f64 / SIZE.0 as f64;
        [x / z * self.focal + 0.5, y / z * self.focal / shape + 0.5]
    }

    /// The point of the wall that the photo shows at a place.
    fn wall_at(&self, u: f64, v: f64) -> [f64; 2] {
        let shape = SIZE.1 as f64 / SIZE.0 as f64;
        let ray = [(u - 0.5) / self.focal, (v - 0.5) * shape / self.focal, 1.0];
        let [x, y, z] = self.turned(ray, true);
        [x / z, y / z]
    }

    fn guide(&self, from: [f64; 2], to: [f64; 2]) -> GuideLine {
        GuideLine {
            from: self.sees(from).map(|v| v as f32),
            to: self.sees(to).map(|v| v as f32),
            direction: Some(if from[0] == to[0] {
                GuideDirection::Vertical
            } else {
                GuideDirection::Horizontal
            }),
        }
    }

    /// The lines of a rectangle on the wall: left, right, top, bottom.
    fn lines(&self) -> [GuideLine; 4] {
        [
            self.guide([-0.3, -0.2], [-0.3, 0.2]),
            self.guide([0.35, -0.2], [0.35, 0.25]),
            self.guide([-0.3, -0.2], [0.35, -0.2]),
            self.guide([-0.3, 0.2], [0.35, 0.2]),
        ]
    }

    /// A gray photo of a wall with windows, bricks between them and some noise.
    fn photo(&self) -> Vec<u8> {
        let (w, h) = SIZE;
        let mut noise = Noise(7);
        let mut photo = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let [a, b] = self.wall_at((x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64);
                let (column, row) = (a.rem_euclid(0.2), b.rem_euclid(0.25));
                let window = (0.05..0.15).contains(&column) && (0.06..0.2).contains(&row);
                let frame = (0.095..0.105).contains(&column) || (0.125..0.133).contains(&row);
                let light = match (window, frame) {
                    (true, false) => 70.0,
                    (true, true) => 200.0,
                    _ => 150.0 + 10.0 * (a * 9.0).sin(),
                };
                photo.push((light + 12.0 * (noise.next() - 0.5)) as u8);
            }
        }
        photo
    }
}

struct Noise(u64);

impl Noise {
    /// From 0 to 1.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn guides(mode: GuideMode, lines: &[GuideLine]) -> Guides {
    Guides {
        mode,
        lines: lines.to_vec(),
        strength: 1.0,
        aspect: 0.0,
    }
}

/// How many degrees a line of the wall is off after the correction.
fn slant(camera: &Camera, adjustments: &QuickFixAdjustments, from: [f64; 2], to: [f64; 2]) -> f64 {
    let line = camera.guide(from, to);
    let ends = [line.from, line.to];
    let ends = map_points(
        SIZE.0,
        SIZE.1,
        adjustments,
        &ends,
        View::Upright,
        View::Frame,
    );
    let [a, b] = [ends[0].unwrap(), ends[1].unwrap()];
    let x = (b[0] - a[0]).abs() as f64 * SIZE.0 as f64;
    let y = (b[1] - a[1]).abs() as f64 * SIZE.1 as f64;
    if from[0] == to[0] {
        x.atan2(y)
    } else {
        y.atan2(x)
    }
    .to_degrees()
}

fn cameras() -> Vec<Camera> {
    let mut cameras = Vec::new();
    for up in [-25.0, -8.0, 0.0, 14.0, 30.0] {
        for side in [-22.0, 0.0, 9.0] {
            for roll in [-4.0, 0.0, 2.5] {
                for focal in [0.65, 0.8, 1.4] {
                    cameras.push(Camera {
                        up,
                        side,
                        roll,
                        focal,
                    });
                }
            }
        }
    }
    cameras
}

const UPRIGHT: [[[f64; 2]; 2]; 3] = [
    [[-0.4, -0.1], [-0.4, 0.3]],
    [[0.0, -0.3], [0.0, 0.1]],
    [[0.2, 0.0], [0.2, 0.2]],
];
const LEVEL: [[[f64; 2]; 2]; 3] = [
    [[-0.4, -0.25], [0.2, -0.25]],
    [[0.0, 0.0], [0.4, 0.0]],
    [[-0.2, 0.3], [0.3, 0.3]],
];

#[test]
fn lines_become_straight_in_every_mode() {
    for camera in cameras() {
        let [left, right, top, bottom] = camera.lines();
        for (mode, lines) in [
            (GuideMode::Vertical, vec![left.clone(), right.clone()]),
            (GuideMode::Horizontal, vec![top.clone(), bottom.clone()]),
            (GuideMode::Both, vec![left, right, top, bottom]),
        ] {
            let corners = corners_from_guides(SIZE.0, SIZE.1, &guides(mode, &lines))
                .unwrap_or_else(|problem| panic!("{camera:?} {mode:?} {problem:?}"));
            let adjustments = with_corners(corners);
            if mode != GuideMode::Horizontal {
                for [from, to] in UPRIGHT {
                    let slant = slant(&camera, &adjustments, from, to);
                    assert!(slant < 0.02, "{camera:?} {mode:?} {slant}");
                }
            }
            if mode != GuideMode::Vertical {
                for [from, to] in LEVEL {
                    let slant = slant(&camera, &adjustments, from, to);
                    assert!(slant < 0.02, "{camera:?} {mode:?} {slant}");
                }
            }
        }
    }
}

#[test]
fn a_building_keeps_its_shape() {
    let mut worst = 0.0f64;
    for camera in cameras() {
        // Without both perspectives, the focal length cannot be known.
        let known = camera.up.abs() > 10.0 && camera.side.abs() > 5.0;
        if !(known || camera.focal == 0.8) {
            continue;
        }
        let lines = guides(GuideMode::Both, &camera.lines());
        let corners = corners_from_guides(SIZE.0, SIZE.1, &lines).unwrap();
        let square = [[-0.1, -0.1], [0.1, -0.1], [-0.1, 0.1]].map(|p| camera.sees(p));
        let square = square.map(|p| p.map(|v| v as f32));
        let adjustments = with_corners(corners);
        let seen = map_points(
            SIZE.0,
            SIZE.1,
            &adjustments,
            &square,
            View::Photo,
            View::Frame,
        );
        let seen: Vec<[f32; 2]> = seen.into_iter().flatten().collect();
        let wide = (seen[1][0] - seen[0][0]) * SIZE.0 as f32;
        let tall = (seen[2][1] - seen[0][1]) * SIZE.1 as f32;
        worst = worst.max((wide / tall - 1.0).abs() as f64);
    }
    assert!(worst < 0.03, "{worst}");
}

#[test]
fn one_level_line_helps_two_upright_ones() {
    let camera = Camera {
        up: 12.0,
        side: 10.0,
        roll: 1.0,
        focal: 0.8,
    };
    let lines = camera.lines();
    let corners = corners_from_guides(SIZE.0, SIZE.1, &guides(GuideMode::Both, &lines[..3]));
    let adjustments = with_corners(corners.unwrap());
    assert!(slant(&camera, &adjustments, [-0.3, -0.2], [0.35, -0.2]) < 0.02);
    assert!(slant(&camera, &adjustments, [0.0, -0.3], [0.0, 0.1]) < 0.02);
    // One that was not drawn is much better than before.
    let other = |adjustments| slant(&camera, adjustments, [-0.3, 0.1], [0.35, 0.1]);
    let (before, after) = (other(&QuickFixAdjustments::default()), other(&adjustments));
    assert!(after < before / 3.0 && before > 1.0, "{before} {after}");
    // One of each direction, in both orders of importance.
    let two = [lines[0].clone(), lines[2].clone()];
    assert!(corners_from_guides(SIZE.0, SIZE.1, &guides(GuideMode::Both, &two)).is_ok());
}

#[test]
fn strength_and_aspect_change_the_corners_smoothly() {
    let camera = Camera {
        up: 18.0,
        side: 0.0,
        roll: 0.0,
        focal: 0.8,
    };
    let mut wanted = guides(GuideMode::Vertical, &camera.lines()[..2]);
    let mut last = f64::MAX;
    for (strength, crossed) in [
        (0.0, false),
        (0.4, false),
        (0.8, false),
        (1.0, false),
        (1.2, true),
    ] {
        wanted.strength = strength;
        let corners = corners_from_guides(SIZE.0, SIZE.1, &wanted).unwrap();
        if strength == 0.0 {
            let same = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0f32]];
            for (a, b) in corners.iter().flatten().zip(same.iter().flatten()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        let slant = slant(&camera, &with_corners(corners), [0.35, -0.2], [0.35, 0.2]);
        assert!((slant > last) == crossed, "{strength} {slant} {last}");
        last = slant;
    }
    wanted.strength = 0.0;
    wanted.aspect = 1.0;
    let taller = corners_from_guides(SIZE.0, SIZE.1, &wanted).unwrap();
    let (wide, tall) = (taller[1][0] - taller[0][0], taller[3][1] - taller[0][1]);
    assert!((wide / tall - 2.0).abs() < 1e-3, "{taller:?}");
}

#[test]
fn a_shaky_hand_changes_little() {
    // Nearly parallel lines, drawn half a pixel wrong.
    let camera = Camera {
        up: 0.5,
        side: 0.0,
        roll: 0.0,
        focal: 0.8,
    };
    let mut noise = Noise(3);
    for _ in 0..200 {
        let mut lines = camera.lines();
        for line in &mut lines {
            for end in [&mut line.from, &mut line.to] {
                for (value, side) in end.iter_mut().zip([SIZE.0, SIZE.1]) {
                    *value += (noise.next() as f32 - 0.5) / side as f32;
                }
            }
        }
        for mode in [GuideMode::Vertical, GuideMode::Horizontal, GuideMode::Both] {
            let corners = corners_from_guides(SIZE.0, SIZE.1, &guides(mode, &lines)).unwrap();
            let same = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0f32]];
            for (a, b) in corners.iter().flatten().zip(same.iter().flatten()) {
                assert!((a - b).abs() < 0.02, "{mode:?} {corners:?}");
            }
        }
    }
}

#[test]
fn impossible_lines_have_a_reason() {
    let line = |from, to, direction| GuideLine {
        from,
        to,
        direction: Some(direction),
    };
    let (up, level) = (GuideDirection::Vertical, GuideDirection::Horizontal);
    let left = line([0.2, 0.1], [0.2, 0.9], up);
    let problem = |mode, lines: &[GuideLine]| {
        corners_from_guides(SIZE.0, SIZE.1, &guides(mode, lines)).unwrap_err()
    };
    use GuideProblem::*;
    assert_eq!(problem(GuideMode::Both, &[]), TooFewLines);
    assert_eq!(problem(GuideMode::Vertical, &[left.clone()]), TooFewLines);
    let across = line([0.1, 0.5], [0.9, 0.5], level);
    assert_eq!(
        problem(GuideMode::Vertical, &[left.clone(), across.clone()]),
        TooFewLines
    );
    let dot = line([0.7, 0.5], [0.7, 0.505], up);
    assert_eq!(
        problem(GuideMode::Vertical, &[left.clone(), dot]),
        LineTooShort
    );
    let missing = line([0.7, f32::NAN], [0.7, 0.9], up);
    assert_eq!(
        problem(GuideMode::Vertical, &[left.clone(), missing]),
        LineTooShort
    );
    let same = line([0.2, 0.3], [0.2, 0.8], up);
    assert_eq!(
        problem(GuideMode::Vertical, &[left.clone(), same]),
        LinesTooClose
    );
    let crossing = line([0.1, 0.1], [0.5, 0.9], up);
    assert_eq!(
        problem(GuideMode::Vertical, &[left.clone(), crossing]),
        TooStrong
    );
    let lying = [
        line([0.1, 0.2], [0.9, 0.21], up),
        line([0.1, 0.8], [0.9, 0.8], up),
    ];
    assert_eq!(problem(GuideMode::Vertical, &lying), TooStrong);
    let third = line([0.5, 0.1], [0.75, 0.9], up);
    let fourth = line([0.8, 0.1], [0.8, 0.9], up);
    assert_eq!(
        problem(GuideMode::Vertical, &[left, third, fourth]),
        LinesDisagree
    );
}

#[test]
fn any_lines_give_usable_corners_or_a_reason() {
    let mut noise = Noise(99);
    let mut usable = 0;
    for _ in 0..20_000 {
        let mut end = || [0; 2].map(|_| (noise.next() * 1.4 - 0.2) as f32);
        let lines: Vec<GuideLine> = (0..4)
            .map(|_| GuideLine {
                from: end(),
                to: end(),
                direction: None,
            })
            .collect();
        for mode in [GuideMode::Both, GuideMode::Vertical, GuideMode::Horizontal] {
            for count in 2..=4 {
                let mut wanted = guides(mode, &lines[..count]);
                wanted.strength = 1.2;
                if let Ok(corners) = corners_from_guides(SIZE.0, SIZE.1, &wanted) {
                    assert!(crate::perspective::are_corners_usable(&corners));
                    usable += 1;
                }
            }
        }
    }
    assert!(usable > 1000, "{usable}");
}

/// Fine structures, so that a second sampling would show.
fn colorful(width: u32, height: u32) -> Vec<u8> {
    let pixel = |x: u32, y: u32| [x * 7 % 256, y * 5 % 256, (x + y) % 256, 255];
    (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| pixel(x, y)))
        .map(|value| value as u8)
        .collect()
}

const CORNERS: &str = r#""corners":[[0.12,-0.05],[0.9,0.06],[1.08,1.02],[-0.07,0.93]]"#;

/// Corners with everything that can be combined with them.
fn combinations() -> Vec<String> {
    let mut all = Vec::new();
    for sliders in ["", r#","vertical":0.3,"horizontal":-0.2"#] {
        for flips in [
            "",
            r#","flipHorizontal":true"#,
            r#","flipHorizontal":true,"flipVertical":true"#,
        ] {
            for crop in [
                "",
                r#","crop":{"rotation":-6}"#,
                r#","crop":{"rotation":11,"rect":{"x":0.2,"y":0.1,"width":0.6,"height":0.7}}"#,
                r#","crop":{"aspect_ratio":1}"#,
            ] {
                for lens in [
                    "",
                    r#","distortion":{"k1":0.15,"k2":0.05}"#,
                    r#","distortion":{"k1":-0.2,"k2":0}"#,
                ] {
                    all.push(format!(
                        r#"{{"geometry":{{{CORNERS}{sliders}{flips}}}{crop}{lens}}}"#
                    ));
                }
            }
        }
    }
    all
}

#[test]
fn preview_and_export_are_the_same_with_corners() {
    let (w, h) = (640, 150);
    let data = colorful(w, h);
    for json in combinations() {
        let adjustments = parse(&json);
        let preview = process_frame_internal(&data, w, h, &adjustments, None).unwrap();
        let export = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
        assert_eq!((preview.1, preview.2), (export.1, export.2));
        assert!(preview.0 == export.0, "{json}");
    }
}

#[test]
fn layers_and_repairs_are_the_same_with_corners() {
    let (w, h) = (700, 530);
    let data = colorful(w, h);
    let adjustments = parse(&format!(
        r#"{{"geometry":{{{CORNERS},"flipHorizontal":true,"vertical":0.1}},
        "crop":{{"rotation":4,"rect":{{"x":0.1,"y":0.1,"width":0.8,"height":0.75}}}},
        "distortion":{{"k1":0.05,"k2":0}},
        "retouch":[{{"type":"heal","strokes":[{{"points":[0.4,0.4,0.5,0.45],"radius":0.03}}],"offset":[0.2,0.1]}}],
        "layers":[{{"adjustments":{{"exposure":{{"exposure":-0.8}}}},
            "mask":[{{"type":"linear","from":[0.5,0.2],"to":[0.5,0.7]}},
                {{"type":"brush","strokes":[{{"points":[0.3,0.3,0.7,0.6],"radius":0.05}}],"op":"subtract"}}]}},
            {{"adjustments":{{"color":{{"temperature":0.4}}}},
            "mask":[{{"type":"radial","center":[0.5,0.5],"radius":[0.2,0.1],"angle":30,"feather":0.6}}]}}]}}"#
    ));
    let preview = process_frame_internal(&data, w, h, &adjustments, None).unwrap();
    let export = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
    assert!(preview.0 == export.0);
}

#[test]
fn a_mask_stays_on_its_place() {
    let (w, h) = (300, 200);
    let place = [0.63f32, 0.35];
    for json in combinations() {
        let mut adjustments = parse(&json);
        let layers = format!(
            r#"{{"layers":[{{"mask":[{{"type":"radial","center":{place:?},"radius":[0.05,0.05]}}]}}]}}"#
        );
        adjustments.layers = parse(&layers).layers;
        let seen = map_points(w, h, &adjustments, &[place], View::Photo, View::Result);
        let Some([u, v]) = seen[0] else {
            panic!("{json}")
        };
        if !(0.05..0.95).contains(&u) || !(0.05..0.95).contains(&v) {
            continue;
        }
        let (mask, mw, mh) = PreviewPipeline::default()
            .layer_mask(&colorful(w, h), w, h, &adjustments, 0)
            .unwrap();
        // The middle of the mask, by weight.
        let (mut x, mut y, mut sum) = (0.0, 0.0, 0.0);
        for (i, value) in mask.iter().enumerate() {
            let value = *value as f32;
            x += value * ((i as u32 % mw) as f32 + 0.5);
            y += value * ((i as u32 / mw) as f32 + 0.5);
            sum += value;
        }
        let distance = (x / sum - u * mw as f32).hypot(y / sum - v * mh as f32);
        assert!(distance < 1.5, "{distance} {json}");
    }
}

#[test]
fn a_flip_mirrors_a_straight_photo() {
    let (w, h) = (120, 80);
    let data = colorful(w, h);
    let render = |json: &str| {
        let result = process_frame_internal(&data, w, h, &parse(json), None).unwrap();
        image::RgbaImage::from_raw(w, h, result.0).unwrap()
    };
    let plain = render(&format!(r#"{{"geometry":{{{CORNERS}}}}}"#));
    let flipped = render(&format!(
        r#"{{"geometry":{{{CORNERS},"flipHorizontal":true}}}}"#
    ));
    let mirrored = image::imageops::flip_horizontal(&plain);
    let different = flipped.iter().zip(mirrored.iter());
    let different = different.filter(|(a, b)| a.abs_diff(**b) > 2).count();
    assert!(different < 100, "{different}");
}

#[test]
fn useless_corners_are_ignored() {
    let (w, h) = (60, 40);
    let data = colorful(w, h);
    for corners in [
        "[[0,0],[1,0],[1,1],[0,1]]",
        // Crossed, mirrored, a line, a point, dented, and far away.
        "[[0,0],[1,0],[0,1],[1,1]]",
        "[[1,0],[0,0],[0,1],[1,1]]",
        "[[0,0],[1,0],[2,0],[3,0]]",
        "[[0.5,0.5],[0.5,0.5],[0.5,0.5],[0.5,0.5]]",
        "[[0,0],[1,0],[0.2,0.2],[0,1]]",
        "[[0,0],[1000,0],[1000,1],[0,1]]",
        "[[0,0],[1e39,0],[1,1],[0,1]]",
        "[[0.499,0],[0.501,0],[1,1],[0,1]]",
        "null",
    ] {
        let adjustments = parse(&format!(r#"{{"geometry":{{"corners":{corners}}}}}"#));
        let preview = process_frame_internal(&data, w, h, &adjustments, None).unwrap();
        assert!(preview.0 == data, "{corners}");
        let export = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
        assert!(export.0 == data, "{corners}");
        assert!(covered_area(w, h, &adjustments).complete);
    }
}

#[test]
fn kept_steps_know_the_corners() {
    let (w, h) = (90, 60);
    let data = colorful(w, h);
    let mut pipeline = PreviewPipeline::default();
    let mut results = Vec::new();
    for corner in ["0.1", "0.2", "0.1"] {
        // The guides must be accepted, though the renderer does not look at them.
        let adjustments = parse(&format!(
            r#"{{"geometry":{{"corners":[[{corner},0],[1,0],[1,1],[0,1]],
                "guides":{{"mode":"both","lines":[{{"from":[0.1,0.2],"to":[0.1,0.9],"direction":"vertical"}}],"strength":1,"aspect":0}}}},
                "denoise":{{"luminance":0.2,"color":0}},
                "layers":[{{"adjustments":{{"exposure":{{"exposure":1}}}},"mask":[{{"type":"linear","from":[0,0],"to":[1,0]}}]}}]}}"#
        ));
        let kept = pipeline.process(&data, w, h, &adjustments, None).unwrap();
        let plain = process_frame_internal(&data, w, h, &adjustments, None).unwrap();
        assert!(kept == plain);
        results.push(kept.0);
    }
    assert!(results[0] != results[1] && results[0] == results[2]);
}

/// Checksums of preview and export from version 0.8.0, before there were corners. Without
/// rotation, as sine and cosine differ a little between platforms.
const BEFORE: [(&str, u64, u64); 7] = [
    (
        r#"{"geometry":{"vertical":0.3}}"#,
        0x439e_e8dc_e6da_7a4c,
        0x439e_e8dc_e6da_7a4c,
    ),
    (
        r#"{"geometry":{"horizontal":-0.7}}"#,
        0x1f42_ff30_2141_de6c,
        0x1f42_ff30_2141_de6c,
    ),
    (
        r#"{"geometry":{"vertical":-1,"horizontal":0.4,"flipHorizontal":true}}"#,
        0x6464_1458_0242_8c35,
        0x6464_1458_0242_8c35,
    ),
    (
        r#"{"geometry":{"flipVertical":true}}"#,
        0x3196_1b86_6a77_cd59,
        0x3196_1b86_6a77_cd59,
    ),
    (
        r#"{"geometry":{"vertical":0.2,"flipVertical":true},"crop":{"rect":{"x":0.1,"y":0.2,"width":0.7,"height":0.6}}}"#,
        0x7765_ef13_f41c_43cb,
        0x7765_ef13_f41c_43cb,
    ),
    (
        r#"{"geometry":{"vertical":0.5},"distortion":{"k1":0.2,"k2":-0.1}}"#,
        0xce04_4adf_972e_d4e8,
        0x46a4_6b47_cba3_2759,
    ),
    (
        r#"{"distortion":{"k1":-0.2,"k2":0.1},"crop":{"aspect_ratio":1}}"#,
        0x6530_b3a3_a91a_48f5,
        0x6530_b3a3_a91a_48f5,
    ),
];

#[test]
fn edits_without_corners_stay_as_they_were() {
    let (w, h) = (90, 60);
    let data = colorful(w, h);
    let checksum = |data: &[u8]| {
        data.iter().fold(0xcbf2_9ce4_8422_2325u64, |sum, byte| {
            (sum ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3)
        })
    };
    for (json, preview, export) in BEFORE {
        let adjustments = parse(json);
        let result = process_frame_internal(&data, w, h, &adjustments, None).unwrap();
        assert_eq!(checksum(&result.0), preview, "{json}");
        let result = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
        assert_eq!(checksum(&result.0), export, "{json}");
    }
}

fn empty_share(rgba: &[u8]) -> f32 {
    let empty = rgba.chunks_exact(4).filter(|pixel| pixel[3] == 0).count();
    empty as f32 / (rgba.len() / 4) as f32
}

#[test]
fn the_covered_area_is_the_one_that_is_not_empty() {
    let (w, h) = (300, 200);
    let data = colorful(w, h);
    let without_corners = [
        r#"{"geometry":{"vertical":0.5}}"#,
        r#"{"geometry":{"vertical":-0.8,"horizontal":0.6}}"#,
        r#"{"geometry":{"flipVertical":true},"crop":{"rotation":20}}"#,
        "{}",
    ];
    let all = combinations().into_iter();
    for json in all.chain(without_corners.map(String::from)) {
        let mut adjustments = parse(&json);
        // The area is that of the whole frame.
        if let Some(crop) = &mut adjustments.crop {
            (crop.rect, crop.aspect_ratio) = (None, None);
        }
        let area = covered_area(w, h, &adjustments);
        let export = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
        let seen = 1.0 - empty_share(&export.0);
        assert!(
            (area.share - seen).abs() < 0.006,
            "{} {seen} {json}",
            area.share
        );
        assert_eq!(area.complete, seen == 1.0, "{json}");
    }
}

#[test]
fn the_largest_crop_has_no_empty_corners() {
    let (w, h) = (300, 200);
    let data = colorful(w, h);
    for json in combinations() {
        for (aspect, inside) in [
            (None, None),
            (Some(1.0), None),
            (Some(0.5), Some([0.5, 0.0, 0.5, 1.0])),
            (None, Some([0.0, 0.0, 0.6, 0.6])),
        ] {
            let mut adjustments = parse(&json);
            let inside = inside.map(|[x, y, width, height]| CropRect {
                x,
                y,
                width,
                height,
            });
            let rect = largest_crop(w, h, &adjustments, aspect, inside.as_ref()).expect(&json);
            let shape = rect.width * w as f32 / (rect.height * h as f32);
            let wanted = aspect.unwrap_or(1.5);
            assert!((shape / wanted - 1.0).abs() < 1e-3, "{shape} {json}");
            if let Some(inside) = &inside {
                assert!(rect.x >= inside.x - 1e-5 && rect.y >= inside.y - 1e-5);
                assert!(rect.x + rect.width <= inside.x + inside.width + 1e-5);
                assert!(rect.y + rect.height <= inside.y + inside.height + 1e-5);
            }
            // The answer fits, so asking again changes nothing.
            let again = largest_crop(w, h, &adjustments, aspect, Some(&rect)).unwrap();
            assert!((again.width - rect.width).abs() < 0.004, "{json}");
            let rotation = adjustments.crop.as_ref().and_then(|crop| crop.rotation);
            adjustments.crop = Some(CropSettings {
                rotation,
                rect: Some(rect),
                ..Default::default()
            });
            let export = final_render_tiled(&data, w, h, &adjustments, None).unwrap();
            assert_eq!(empty_share(&export.0), 0.0, "{json} {adjustments:?}");
        }
    }
}

#[test]
fn no_larger_crop_would_fit() {
    let (w, h) = (300u32, 200u32);
    for json in combinations().iter().step_by(5) {
        let adjustments = parse(json);
        let rect = largest_crop(w, h, &adjustments, None, None).unwrap();
        let size = rect.width * 1.025;
        let inside = |x: f32, y: f32| {
            let mut whole = adjustments.clone();
            if let Some(crop) = &mut whole.crop {
                (crop.rect, crop.aspect_ratio) = (None, None);
            }
            let ends = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]];
            let inside =
                |p: &Option<[f32; 2]>| p.is_some_and(|p| p.iter().all(|v| (0.0..=1.0).contains(v)));
            map_points(w, h, &whole, &ends, View::Frame, View::Upright)
                .iter()
                .all(inside)
                && map_points(w, h, &whole, &ends, View::Frame, View::Photo)
                    .iter()
                    .all(inside)
        };
        let steps = ((1.0 - size) / 0.01).max(0.0) as u32;
        for x in 0..=steps {
            for y in 0..=steps {
                let (x, y) = (x as f32 * 0.01, y as f32 * 0.01);
                assert!(!inside(x, y), "{json} {rect:?} {x} {y} {size}");
            }
        }
    }
}

#[test]
fn a_crop_that_fits_stays() {
    let wish = CropRect {
        x: 0.3,
        y: 0.35,
        width: 0.2,
        height: 0.3,
    };
    let adjustments = parse(&format!(r#"{{"geometry":{{{CORNERS}}}}}"#));
    let rect = largest_crop(300, 200, &adjustments, None, Some(&wish)).unwrap();
    for (a, b) in [
        (rect.x, wish.x),
        (rect.y, wish.y),
        (rect.width, wish.width),
        (rect.height, wish.height),
    ] {
        assert!((a - b).abs() < 1e-6, "{rect:?}");
    }
    let all = largest_crop(300, 200, &QuickFixAdjustments::default(), None, None).unwrap();
    assert_eq!((all.x, all.y, all.width, all.height), (0.0, 0.0, 1.0, 1.0));
}

#[test]
fn points_come_back_from_every_view() {
    let points = [[0.5f32, 0.5], [0.42, 0.61], [0.55, 0.4]];
    let views = [View::Photo, View::Upright, View::Frame, View::Result];
    for json in combinations() {
        let adjustments = parse(&json);
        for from in views {
            for to in views {
                let there = map_points(300, 200, &adjustments, &points, from, to);
                let there: Vec<[f32; 2]> = there.into_iter().map(Option::unwrap).collect();
                let back = map_points(300, 200, &adjustments, &there, to, from);
                for (a, b) in points.iter().zip(back) {
                    let b = b.unwrap();
                    let distance = (a[0] - b[0]).hypot(a[1] - b[1]);
                    assert!(distance < 1e-4, "{from:?} {to:?} {distance} {json}");
                }
            }
        }
    }
}

#[test]
fn points_and_pixels_agree() {
    let (w, h) = (300, 200);
    for json in combinations() {
        let adjustments = parse(&json);
        let map = crate::geometry::SourceMap::new(w, h, &adjustments);
        let (_, _, cw, ch) = adjustments.crop.as_ref().map_or((0, 0, w, h), |crop| {
            crate::operations::crop_region(w, h, crop)
        });
        let (x, y) = (cw / 3, ch / 2);
        let place = [(x as f32 + 0.5) / cw as f32, (y as f32 + 0.5) / ch as f32];
        let mapped = map_points(w, h, &adjustments, &[place], View::Result, View::Photo);
        let mapped = mapped[0].unwrap();
        let [u, v] = map.position(x as i32, y as i32);
        assert!((u - mapped[0]).hypot(v - mapped[1]) < 1e-4, "{json}");
    }
}

#[test]
fn found_lines_make_a_building_straight() {
    let mut errors = Vec::new();
    for (up, side, roll) in [
        (18.0, 0.0, 0.0),
        (12.0, 14.0, 1.5),
        (-10.0, -8.0, -2.0),
        (25.0, 5.0, 0.0),
        (0.0, 20.0, 0.0),
        (0.0, 0.0, 2.0),
    ] {
        let camera = Camera {
            up,
            side,
            roll,
            focal: 0.8,
        };
        let found = find_guides(&camera.photo(), SIZE.0, SIZE.1, GuideMode::Auto);
        let found = found.unwrap_or_else(|| panic!("{camera:?}"));
        assert_eq!(found.lines.len(), 4, "{camera:?}");
        for line in &found.lines {
            // Long enough to hold, and on the photo.
            let across = (line.to[0] - line.from[0]).abs();
            let down = (line.to[1] - line.from[1]).abs();
            assert!(across.max(down) > 0.35, "{camera:?} {line:?}");
            let ends = line.from.iter().chain(&line.to);
            assert!(ends.into_iter().all(|v| (-1e-3..=1.001).contains(v)));
        }
        let corners = corners_from_guides(SIZE.0, SIZE.1, &found).unwrap();
        for [from, to] in UPRIGHT.into_iter().chain(LEVEL) {
            errors.push((
                slant(&camera, &with_corners(corners), from, to),
                up,
                side,
                roll,
                from,
                to,
            ));
        }
    }
    errors.sort_by(|a, b| b.0.total_cmp(&a.0));
    assert!(errors[0].0 < 0.3, "{:?}", &errors[..8]);
}

#[test]
fn found_lines_fit_the_photo_after_the_lens_correction() {
    let camera = Camera {
        up: 15.0,
        side: 0.0,
        roll: 0.0,
        focal: 0.8,
    };
    let rgba: Vec<u8> = camera
        .photo()
        .iter()
        .flat_map(|v| [*v, *v, *v, 255])
        .collect();
    let lens = parse(r#"{"distortion":{"k1":0.1,"k2":0}}"#).distortion;
    let find = |lens| find_guides_in_photo(&rgba, SIZE.0, SIZE.1, GuideMode::Vertical, lens);
    let (plain, moved) = (find(None).unwrap(), find(lens.as_ref()).unwrap());
    assert_eq!(plain.lines.len(), 2);
    assert!(moved.lines[0].from[0] > plain.lines[0].from[0]);
}

#[test]
fn nothing_is_found_without_a_building() {
    let (w, h) = SIZE;
    let picture = |light: &mut dyn FnMut(f64, f64) -> f64| -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x as f64, y as f64)))
            .map(|(x, y)| light(x, y).clamp(0.0, 255.0) as u8)
            .collect()
    };
    let mut noise = Noise(5);
    let mut pictures = vec![
        ("gray", picture(&mut |_, _| 128.0)),
        ("gradient", picture(&mut |x, y| (x + y) / 6.0)),
        ("noise", picture(&mut |_, _| noise.next() * 255.0)),
        (
            "rings",
            picture(&mut |x, y| 128.0 + 90.0 * ((x - 400.0).hypot(y - 250.0) / 9.0).sin()),
        ),
        (
            "horizon",
            picture(&mut |x, y| if y > 300.0 + x * 0.02 { 60.0 } else { 200.0 }),
        ),
    ];
    // Straws in all directions.
    for seed in 1..=12 {
        let mut noise = Noise(seed * 7919);
        let straws: Vec<[f64; 5]> = (0..90)
            .map(|_| {
                let angle = noise.next() * std::f64::consts::PI;
                let (sin, cos) = angle.sin_cos();
                let (x, y) = (noise.next() * w as f64, noise.next() * h as f64);
                [x, y, cos, sin, 30.0 + noise.next() * 90.0]
            })
            .collect();
        let straw = |x: f64, y: f64| {
            let on = |s: &&[f64; 5]| {
                let (dx, dy) = (x - s[0], y - s[1]);
                (dx * s[3] - dy * s[2]).abs() < 2.0 && (dx * s[2] + dy * s[3]).abs() < s[4]
            };
            if straws.iter().any(|s| on(&s)) {
                210.0
            } else {
                90.0
            }
        };
        pictures.push(("straws", picture(&mut |x, y| straw(x, y))));
    }
    for (name, picture) in pictures {
        let found = find_guides(&picture, w, h, GuideMode::Auto);
        assert!(found.is_none(), "{name} {found:?}");
    }
    assert!(find_guides(&[0; 100], 10, 10, GuideMode::Auto).is_none());
    assert!(find_guides(&[0; 7], 300, 200, GuideMode::Auto).is_none());
}

/// Corners, look, film grain and a layer, cropped to `rect` of the turned photo.
fn everything_together(rect: [f32; 4]) -> QuickFixAdjustments {
    let [x, y, width, height] = rect;
    parse(&format!(
        r#"{{"geometry":{{{CORNERS},"vertical":0.1,"flipHorizontal":true}},
        "crop":{{"rotation":3,"rect":{{"x":{x},"y":{y},"width":{width},"height":{height}}}}},
        "distortion":{{"k1":0.05,"k2":0}},
        "exposure":{{"exposure":0.2}},
        "look":{{"name":"Evening","strength":0.7,"adjustments":{{
            "color":{{"temperature":0.4}},"lut":{{"intensity":0.5}},
            "splitToning":{{"shadowHue":220,"shadowSat":0.4,"highlightHue":40,"highlightSat":0.3,"balance":0}}}}}},
        "grain":{{"amount":0.8,"profile":"neg-portrait-400","color":0.5,"seed":11}},
        "layers":[{{"opacity":0.8,"adjustments":{{"exposure":{{"exposure":-0.8}}}},
            "mask":[{{"type":"radial","center":[0.5,0.5],"radius":[0.25,0.2],"feather":0.5}},
                {{"type":"brush","strokes":[{{"points":[0.4,0.4,0.6,0.55],"radius":0.03}}],"op":"subtract"}}]}}]}}"#
    ))
}

#[test]
fn corners_look_grain_and_layers_work_together() {
    let (w, h) = (1200u32, 800u32);
    let data = colorful(w, h);
    // A table that makes everything warmer.
    let table: Vec<f32> = (0..8)
        .flat_map(|i| {
            [
                (i & 1) as f32,
                (i >> 1 & 1) as f32 * 0.9,
                (i >> 2) as f32 * 0.7,
            ]
        })
        .collect();
    let luts = crate::look::Luts {
        photo: None,
        look: Some((&table, 2)),
    };
    let export = |adjustments: &QuickFixAdjustments| {
        final_render_tiled(&data, w, h, adjustments, luts).unwrap()
    };
    // Larger than one tile.
    let whole = everything_together([0.1, 0.1, 0.8, 0.75]);
    let (pixels, ew, eh) = export(&whole);
    assert_eq!((ew, eh), (960, 600));
    let preview = process_frame_internal(&data, w, h, &whole, luts).unwrap();
    assert_eq!((preview.1, preview.2), (ew, eh));
    assert!(preview.0 == pixels);

    // A sample is a small crop. It is the same as its place in the export, 480 pixels
    // from the left and 200 from the top, across the edge of two tiles.
    let sample = everything_together([0.5, 0.35, 0.25, 0.25]);
    let place = crate::operations::copy_region(&pixels, ew, (480, 200, 300, 200));
    let (exported, sw, sh) = export(&sample);
    assert_eq!((sw, sh), (300, 200));
    assert!(exported == place);
    let preview = process_frame_internal(&data, w, h, &sample, luts).unwrap();
    assert!(preview.0 == place);

    // Each of the four changes something, so nothing is left out.
    for remove in ["corners", "look", "grain", "layer"] {
        let mut less = sample.clone();
        match remove {
            "corners" => less.geometry.as_mut().unwrap().corners = None,
            "look" => less.look = None,
            "grain" => less.grain = None,
            _ => less.layers = None,
        }
        assert!(export(&less).0 != exported, "{remove}");
    }
}
