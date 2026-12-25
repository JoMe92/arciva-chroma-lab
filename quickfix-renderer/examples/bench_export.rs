//! Times a full-resolution export: `cargo run --release --example bench_export`.
use quickfix_renderer::{operations::final_render_tiled, QuickFixAdjustments};
use std::time::Instant;

fn main() {
    let (width, height) = (6000u32, 4000u32);
    let data: Vec<u8> = (0..width as usize * height as usize * 4)
        .map(|i| {
            if i % 4 == 3 {
                255
            } else {
                (i * 31 % 251) as u8
            }
        })
        .collect();
    for (name, json) in [
        ("no adjustments", r#"{}"#),
        ("exposure", r#"{"exposure":{"exposure":0.5}}"#),
        ("rotate", r#"{"crop":{"rotation":2.0}}"#),
        (
            "clarity+sharpen",
            r#"{"clarity":{"amount":0.5},"sharpen":{"amount":0.5,"radius":1.0,"threshold":0.0}}"#,
        ),
    ] {
        let adjustments: QuickFixAdjustments = serde_json::from_str(json).unwrap();
        let start = Instant::now();
        final_render_tiled(&data, width, height, &adjustments, None).unwrap();
        println!("{name}: {} ms", start.elapsed().as_millis());
    }
}
