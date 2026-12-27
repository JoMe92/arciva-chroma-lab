//! Times corners, guides and found lines: `cargo run --release --example bench_perspective`.
use quickfix_renderer::guides::{corners_from_guides, GuideMode};
use quickfix_renderer::lines::find_guides_in_photo;
use quickfix_renderer::operations::process_frame_internal;
use quickfix_renderer::perspective::{covered_area, largest_crop};
use quickfix_renderer::QuickFixAdjustments;
use std::time::Instant;

const RUNS: usize = 15;

/// The fastest of some runs, in milliseconds, which other programs disturb least.
fn time<T>(name: &str, mut run: impl FnMut() -> T) -> T {
    let mut times = Vec::with_capacity(RUNS);
    let mut result = None;
    for _ in 0..RUNS {
        let start = Instant::now();
        result = Some(run());
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    println!("{name}: {:.2} ms", times[0]);
    result.unwrap()
}

/// A wall with windows whose upright lines run together towards the top, with noise.
fn building(width: u32, height: u32) -> Vec<u8> {
    let mut random = 1u32;
    let mut data = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let down = y as f32 / height as f32;
            let across = (x as f32 / width as f32 - 0.5) / (0.7 + 0.3 * down) + 0.5;
            let window =
                (across * 12.0).rem_euclid(1.0) > 0.5 && (down * 7.0).rem_euclid(1.0) > 0.4;
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let light = if window { 70 } else { 160 } + (random >> 28) as u8;
            data.extend([light, light, light, 255]);
        }
    }
    data
}

fn main() {
    let parse = |json: &str| -> QuickFixAdjustments { serde_json::from_str(json).unwrap() };
    let mut guides = None;
    for (width, height) in [(900, 600), (1440, 960), (2400, 1600)] {
        let photo = building(width, height);
        let name = format!("find lines, {width}x{height}");
        guides = time(&name, || {
            find_guides_in_photo(&photo, width, height, GuideMode::Auto, None)
        });
        let mut random = 1u32;
        let noise: Vec<u8> = (0..photo.len())
            .map(|_| {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (random >> 24) as u8
            })
            .collect();
        time(&format!("find lines in noise, {width}x{height}"), || {
            find_guides_in_photo(&noise, width, height, GuideMode::Auto, None)
        });
    }
    let guides = guides.expect("the building has lines");
    let (width, height) = (1440, 960);
    let corners = time("corners from guides", || {
        corners_from_guides(width, height, &guides).unwrap()
    });
    let turned = parse(&format!(
        r#"{{"geometry":{{"corners":{corners:?}}},"crop":{{"rotation":2}},"distortion":{{"k1":0.05,"k2":0}}}}"#
    ));
    time("covered area", || covered_area(width, height, &turned));
    time("largest crop", || {
        largest_crop(width, height, &turned, None, None).unwrap()
    });
    let photo = building(width, height);
    for (name, adjustments) in [
        (
            "preview with sliders",
            parse(r#"{"geometry":{"vertical":0.3}}"#),
        ),
        (
            "preview with sliders, rotation and lens",
            parse(
                r#"{"geometry":{"vertical":0.3},"crop":{"rotation":2},"distortion":{"k1":0.05,"k2":0}}"#,
            ),
        ),
        ("preview with corners, rotation and lens", turned),
    ] {
        time(name, || {
            process_frame_internal(&photo, width, height, &adjustments, None).unwrap()
        });
    }
}
