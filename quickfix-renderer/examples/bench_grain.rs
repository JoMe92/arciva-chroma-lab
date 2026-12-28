//! Times the film grain, prints how strong it is in each size, and can save samples.
//!
//! `cargo run --release --example bench_grain`, with a folder for samples as an argument.
//! For WASM see `bench_effects`.
use quickfix_renderer::{
    grain::GRAIN_PROFILES,
    operations::{final_render_tiled, PreviewPipeline},
};
use std::time::Instant;

fn deviation(pixels: &[u8]) -> f64 {
    let green = || pixels.iter().skip(1).step_by(4).map(|v| *v as f64);
    let count = pixels.len() as f64 / 4.0;
    let mean = green().sum::<f64>() / count;
    (green().map(|v| (v - mean).powi(2)).sum::<f64>() / count).sqrt()
}

/// The mean of each square of `by` pixels.
fn shrink(pixels: &[u8], width: usize, by: usize) -> Vec<u8> {
    let (columns, rows) = (width / by, pixels.len() / 4 / width / by);
    let mut out = Vec::new();
    for y in 0..rows {
        for x in 0..columns {
            for c in 0..4 {
                let squares = (0..by * by).map(|i| {
                    pixels[((y * by + i / by) * width + x * by + i % by) * 4 + c] as usize
                });
                out.push(((squares.sum::<usize>() + by * by / 2) / (by * by)) as u8);
            }
        }
    }
    out
}

fn main() {
    let folder = std::env::args().nth(1);
    let ms = |start: Instant| start.elapsed().as_micros() as f64 / 1000.0;
    let simple = ["fine", "medium", "coarse"].map(|size| (size, format!(r#""size":"{size}""#)));
    let films = GRAIN_PROFILES
        .iter()
        .map(|profile| (profile.id, format!(r#""profile":"{}""#, profile.id)));

    println!("                      preview 1440x960, ms        deviation on gray, amount 0.5");
    println!("                    first  strength  scale     6000   /4     1500  export, ms");
    for (id, json) in simple.into_iter().chain(films) {
        let photo = |width: usize| [128u8, 128, 128, 255].repeat(width * width * 2 / 3);
        let mut pipeline = PreviewPipeline::default();
        let mut time = |amount: f32, scale: f32| {
            let adjustments =
                format!(r#"{{"grain":{{"amount":{amount},"scale":{scale},{json}}}}}"#);
            let adjustments = serde_json::from_str(&adjustments).unwrap();
            let data = photo(1440);
            let start = Instant::now();
            pipeline
                .process(&data, 1440, 960, &adjustments, None)
                .unwrap();
            ms(start)
        };
        let fastest = |times: [f64; 5]| times.into_iter().fold(f64::MAX, f64::min);
        let first = time(0.5, 1.0);
        let strength = fastest([0.3, 0.4, 0.6, 0.7, 0.8].map(|amount| time(amount, 1.0)));
        let scale = fastest([0.8, 0.9, 1.1, 1.2, 1.3].map(|scale| time(0.5, scale)));

        let adjustments = format!(r#"{{"grain":{{"amount":0.5,{json}}}}}"#);
        let adjustments = serde_json::from_str(&adjustments).unwrap();
        let data = photo(6000);
        let start = Instant::now();
        let (large, ..) = final_render_tiled(&data, 6000, 4000, &adjustments, None).unwrap();
        let export = ms(start);
        let (small, ..) = final_render_tiled(&photo(1500), 1500, 1000, &adjustments, None).unwrap();
        println!(
            "{id:<18}{first:>7.1}{strength:>10.1}{scale:>7.1}  {:>7.2}{:>7.2}{:>7.2}{export:>9.0}",
            deviation(&large),
            deviation(&shrink(&large, 6000, 4)),
            deviation(&small),
        );

        if let Some(folder) = &folder {
            let part = |pixels: &[u8], width: usize| {
                let rows = pixels.chunks_exact(width * 4).skip(300).take(400);
                rows.flat_map(|row| row[1200..2800].to_vec())
                    .collect::<Vec<u8>>()
            };
            for (name, pixels) in [
                ("6000", part(&large, 6000)),
                ("shrunk", part(&shrink(&large, 6000, 4), 1500)),
                ("1500", part(&small, 1500)),
            ] {
                let path = format!("{folder}/{id}-{name}.png");
                image::save_buffer(path, &pixels, 400, 400, image::ColorType::Rgba8).unwrap();
            }
        }
    }
}
