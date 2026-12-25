//! Times every effect on a preview-sized photo and prints a checksum of the result.
//!
//! Native: `cargo run --release --example bench_effects`
//! WASM:   `cargo build --release --example bench_effects --target wasm32-wasip1`, then
//!         `node scripts/run-wasi.mjs target/wasm32-wasip1/release/examples/bench_effects.wasm`
//!
//! An argument limits the run to the effect of that name. `--checksums` prints only those.
use quickfix_renderer::{
    operations::{final_render_tiled, process_frame_internal, PreviewPipeline, Source},
    QuickFixAdjustments,
};
use std::time::Instant;

const EFFECTS: &[(&str, &str)] = &[
    ("none", r#"{}"#),
    (
        "exposure",
        r#"{"exposure":{"exposure":0.5,"contrast":1.1,"highlights":-0.2,"shadows":0.3}}"#,
    ),
    ("color", r#"{"color":{"temperature":0.2,"tint":-0.1}}"#),
    (
        "saturation",
        r#"{"color":{"saturation":0.2,"vibrance":0.3}}"#,
    ),
    (
        "curves",
        r#"{"curves":{"intensity":0.8,"master":{"points":[{"x":0,"y":0},{"x":0.5,"y":0.6},{"x":1,"y":1}]}}}"#,
    ),
    (
        "exposure+color+curves",
        r#"{"exposure":{"exposure":-0.4,"contrast":1.3},"color":{"temperature":-0.3},"curves":{"intensity":1,"red":{"points":[{"x":0,"y":0.1},{"x":1,"y":0.9}]}}}"#,
    ),
    ("rotate", r#"{"crop":{"rotation":5.0}}"#),
    (
        "rotate+crop",
        r#"{"crop":{"rotation":-3.0,"rect":{"x":0.2,"y":0.25,"width":0.5,"height":0.5}}}"#,
    ),
    (
        "perspective",
        r#"{"geometry":{"vertical":0.3,"horizontal":-0.2}}"#,
    ),
    ("distortion", r#"{"distortion":{"k1":0.1,"k2":0.02}}"#),
    (
        "hsl",
        r#"{"hsl":{"red":{"hue":0.2,"saturation":0.3,"luminance":0.1},"blue":{"hue":-0.2,"saturation":0.3,"luminance":-0.1}}}"#,
    ),
    (
        "split toning",
        r#"{"splitToning":{"shadowHue":220,"shadowSat":0.4,"highlightHue":40,"highlightSat":0.3,"balance":0.1}}"#,
    ),
    ("dehaze", r#"{"dehaze":{"amount":0.5}}"#),
    ("clarity", r#"{"clarity":{"amount":0.5}}"#),
    (
        "vignette",
        r#"{"vignette":{"amount":-0.5,"midpoint":0.5,"roundness":0.2,"feather":0.5}}"#,
    ),
    (
        "sharpen",
        r#"{"sharpen":{"amount":0.5,"radius":1.0,"threshold":0.0}}"#,
    ),
    (
        "sharpen wide",
        r#"{"sharpen":{"amount":0.8,"radius":2.7,"threshold":300.0}}"#,
    ),
    (
        "denoise luminance",
        r#"{"denoise":{"luminance":0.3,"color":0.0}}"#,
    ),
    ("denoise", r#"{"denoise":{"luminance":0.5,"color":0.5}}"#),
    (
        "grain",
        r#"{"grain":{"amount":0.5,"size":"medium","seed":7}}"#,
    ),
    (
        "whites, levels",
        r#"{"exposure":{"whites":0.4,"blacks":-0.3},"levels":{"master":{"black":0.05,"gamma":1.2}}}"#,
    ),
    (
        "luminance curve",
        r#"{"curves":{"intensity":1.0,"luminance":{"points":[{"x":0.0,"y":0.0},{"x":0.5,"y":0.6},{"x":1.0,"y":1.0}]}}}"#,
    ),
    (
        "color grading",
        r#"{"colorGrading":{"shadows":{"hue":220.0,"saturation":0.4},"midtones":{"hue":30.0,"saturation":0.2,"luminance":0.1}}}"#,
    ),
    (
        "black and white",
        r#"{"blackWhite":{"red":0.4,"blue":-0.5}}"#,
    ),
    (
        "point color",
        r#"{"pointColors":[{"hue":25.0,"saturation":0.5,"luminance":0.6,"hueShift":0.3,"uniformity":0.5}]}"#,
    ),
    ("texture", r#"{"texture":{"amount":0.5}}"#),
    ("defringe", r#"{"defringe":{"purple":0.8,"green":0.5}}"#),
    (
        "sharpen edges",
        r#"{"sharpen":{"amount":0.8,"radius":1.0,"threshold":0.0,"masking":0.5}}"#,
    ),
    (
        "layer, gradient",
        r#"{"layers":[{"adjustments":{"exposure":{"exposure":-0.7}},"mask":[{"type":"linear","from":[0.5,0.1],"to":[0.5,0.6]}]}]}"#,
    ),
    (
        "layer, brush",
        r#"{"layers":[{"adjustments":{"exposure":{"exposure":-0.7}},"mask":[{"type":"brush","strokes":[{"points":[0.2,0.2,0.4,0.3,0.6,0.7,0.8,0.6],"radius":0.05}]}]}]}"#,
    ),
    (
        "layer, brush, local",
        r#"{"layers":[{"adjustments":{"clarity":{"amount":0.6},"texture":{"amount":0.4},"sharpen":{"amount":0.5,"radius":1.5,"threshold":0.0}},"mask":[{"type":"brush","strokes":[{"points":[0.6,0.6,0.7,0.65],"radius":0.05}]}]}]}"#,
    ),
    (
        "heal",
        r#"{"retouch":[{"type":"heal","strokes":[{"points":[0.4,0.4,0.6,0.5],"radius":0.04}],"offset":[0.2,0.2]}]}"#,
    ),
];

/// Smooth areas, fine texture and hard edges.
fn photo(width: u32, height: u32) -> Vec<u8> {
    let mut state = 1u32;
    let mut data = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (state >> 28) as i32 - 8;
            let edge = if (x / 90 + y / 70) % 3 == 0 { 60 } else { 0 };
            let level = |v: u32| (v as i32 + edge + noise).clamp(0, 255) as u8;
            data.extend([
                level(x * 255 / width),
                level(y * 255 / height),
                level((x + y) % 256),
                255,
            ]);
        }
    }
    data
}

fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ *byte as u64).wrapping_mul(0x100_0000_01b3)
    })
}

fn main() {
    let (width, height) = (1440u32, 960u32);
    let data = photo(width, height);
    let only = std::env::args().nth(1);
    if only.as_deref() == Some("--checksums") {
        for (name, json) in EFFECTS {
            let adjustments: QuickFixAdjustments = serde_json::from_str(json).unwrap();
            let preview = process_frame_internal(&data, width, height, &adjustments, None);
            let export = final_render_tiled(&data, width, height, &adjustments, None);
            let (preview, export) = (preview.unwrap().0, export.unwrap().0);
            let sums = (checksum(&preview), checksum(&export));
            println!("{name:<24}{:016x} {:016x}", sums.0, sums.1);
        }
        return;
    }
    for (name, json) in EFFECTS {
        if only.as_ref().is_some_and(|only| only != name) {
            continue;
        }
        let adjustments: QuickFixAdjustments = serde_json::from_str(json).unwrap();
        let mut times = Vec::new();
        let mut hash = 0;
        for _ in 0..15 {
            let start = Instant::now();
            let (pixels, ..) =
                process_frame_internal(&data, width, height, &adjustments, None).unwrap();
            times.push(start.elapsed().as_micros());
            hash = checksum(&pixels);
        }
        // Other programs only ever add time, so the fastest run is the most reliable one.
        let fastest = *times.iter().min().unwrap() as f64 / 1000.0;
        println!("{name:<24}{fastest:>8.1} ms  {hash:016x}");
    }

    if only.is_some() {
        return;
    }
    // A slider of a rotated and denoised photo: only the first render runs all steps.
    let mut pipeline = PreviewPipeline::default();
    for step in 0..4 {
        let json = format!(
            r#"{{"crop":{{"rotation":5.0}},"denoise":{{"luminance":0.5,"color":0.5}},"exposure":{{"exposure":0.{step}}}}}"#
        );
        let adjustments: QuickFixAdjustments = serde_json::from_str(&json).unwrap();
        let start = Instant::now();
        pipeline
            .process(&data, width, height, &adjustments, None)
            .unwrap();
        let time = start.elapsed().as_micros() as f64 / 1000.0;
        println!("{:<24}{time:>8.1} ms", format!("exposure slider {step}"));
    }

    // A slider of the third of three layers.
    let mut pipeline = PreviewPipeline::default();
    for step in 0..4 {
        let layer = |mask: &str| {
            format!(
                r#"{{"adjustments":{{"exposure":{{"exposure":0.{step}}},"color":{{"saturation":0.2}}}},"mask":[{mask}]}}"#
            )
        };
        let layers = [
            r#"{"type":"linear","from":[0.5,0.1],"to":[0.5,0.6]}"#,
            r#"{"type":"radial","center":[0.5,0.5],"radius":[0.3,0.2],"feather":0.5}"#,
            r#"{"type":"luma","min":0.5,"max":1,"feather":0.1}"#,
        ]
        .map(layer)
        .join(",");
        let adjustments = serde_json::from_str(&format!(r#"{{"layers":[{layers}]}}"#)).unwrap();
        let start = Instant::now();
        pipeline
            .process(&data, width, height, &adjustments, None)
            .unwrap();
        let time = start.elapsed().as_micros() as f64 / 1000.0;
        println!("{:<24}{time:>8.1} ms", format!("three layers {step}"));
    }

    // Sliders of a photo that has many edits already, as in the middle of real work. The
    // first render shows the photo, the second one is the first change.
    for (name, changing) in [
        ("exposure", r#""exposure":{"exposure":0.VALUE}"#),
        ("clarity", r#""clarity":{"amount":0.VALUE}"#),
        (
            "vignette",
            r#""vignette":{"amount":-0.VALUE,"midpoint":0.5,"roundness":0.2,"feather":0.5}"#,
        ),
        (
            "sharpen",
            r#""sharpen":{"amount":0.VALUE,"radius":1.0,"threshold":0.0}"#,
        ),
    ] {
        let mut pipeline = PreviewPipeline::default();
        let source = Source::new(data.clone(), width, height).unwrap();
        let mut times = Vec::new();
        for value in 1..9 {
            let steps = [
                r#""exposure":{"exposure":0.3,"contrast":1.1}"#,
                r#""color":{"temperature":0.1,"saturation":0.1}"#,
                r#""hsl":{"red":{"hue":0.1,"saturation":0.1,"luminance":0.0}}"#,
                r#""clarity":{"amount":0.3}"#,
                r#""vignette":{"amount":-0.3,"midpoint":0.5,"roundness":0.2,"feather":0.5}"#,
                r#""sharpen":{"amount":0.4,"radius":1.0,"threshold":0.0}"#,
            ]
            .map(|step| {
                let other = !step.starts_with(&changing[..changing.len().min(8)]);
                let step = if other { step } else { changing };
                step.replace("VALUE", &value.to_string())
            });
            let json = format!("{{{}}}", steps.join(","));
            let adjustments: QuickFixAdjustments = serde_json::from_str(&json).unwrap();
            let start = Instant::now();
            pipeline
                .process_source(&source, &adjustments, None)
                .unwrap();
            times.push(start.elapsed().as_micros() as f64 / 1000.0);
        }
        let fastest = times[2..].iter().copied().fold(f64::MAX, f64::min);
        println!(
            "{:<24}{:>8.1} ms at first, then {fastest:.1} ms",
            format!("edited, {name}"),
            times[0]
        );
    }
}
