//! Finds the chart in pictures (binary PPM), or measures how well drawn ones are found:
//! `cargo run --release --example find -- [picture.ppm ...]`

use color_profiles::chart::{find, Picture};
use color_profiles::drawn::{Dice, Scene};
use color_profiles::reference::Edition;
use std::time::Instant;

fn read(path: &str) -> Option<(usize, usize, Vec<u8>)> {
    let file = std::fs::read(path).ok()?;
    let mut parts = file.splitn(4, |b| b.is_ascii_whitespace());
    let mut number = || std::str::from_utf8(parts.next()?).ok()?.parse().ok();
    let (_, w, h): (Option<usize>, usize, usize) = (number(), number()?, number()?);
    Some((w, h, file[file.len() - w * h * 3..].to_vec()))
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    for path in &paths {
        let Some((width, height, pixels)) = read(path) else {
            println!("{path}: not readable");
            continue;
        };
        let start = Instant::now();
        let picture = Picture {
            width,
            height,
            pixels: &pixels,
        };
        let found = find(picture, Edition::Current);
        println!("{path} {width}x{height} {:.0?}: {found:?}", start.elapsed());
    }
    if !paths.is_empty() {
        return;
    }
    let usual = Scene::default;
    let turned = 180.0;
    for (name, scene, turn) in [
        ("25 % of the width", usual(), 4.0),
        (
            "12 %",
            Scene {
                share: 0.12,
                ..usual()
            },
            4.0,
        ),
        (
            "7 %",
            Scene {
                share: 0.07,
                ..usual()
            },
            4.0,
        ),
        (
            "5 %",
            Scene {
                share: 0.05,
                ..usual()
            },
            4.0,
        ),
        (
            "50 %",
            Scene {
                share: 0.5,
                ..usual()
            },
            4.0,
        ),
        (
            "85 %",
            Scene {
                share: 0.85,
                ..usual()
            },
            4.0,
        ),
        ("turned", usual(), turned),
        (
            "oblique, 8 %",
            Scene {
                oblique: 0.08,
                ..usual()
            },
            turned,
        ),
        (
            "-2 stops",
            Scene {
                stops: -2.0,
                ..usual()
            },
            turned,
        ),
        (
            "+1.3 stops",
            Scene {
                stops: 1.3,
                ..usual()
            },
            turned,
        ),
        (
            "warm light",
            Scene {
                light: [1.4, 1.0, 0.45],
                ..usual()
            },
            turned,
        ),
        ("blurred", Scene { blur: 9, ..usual() }, turned),
    ] {
        let (mut right, mut wrong, mut time) = (0, 0, 0.0);
        const COUNT: u64 = 12;
        for seed in 0..COUNT {
            let mut dice = Dice(seed + 100);
            let mut scene = scene.clone();
            scene.degrees = dice.between(-turn, turn);
            let (pixels, corners) = scene.draw(&mut dice);
            let (width, height) = (scene.width, scene.height);
            let start = Instant::now();
            let picture = Picture {
                width,
                height,
                pixels: &pixels,
            };
            let found = find(picture, Edition::Current);
            time += start.elapsed().as_secs_f64();
            let Ok(found) = found else { continue };
            let away = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
            let most = away(corners[0], corners[1]) * 0.04;
            match (0..4).all(|i| away(found.corners[i], corners[i]) < most) {
                true => right += 1,
                false => wrong += 1,
            }
        }
        let time = time / COUNT as f64 * 1000.0;
        println!("{name:20} right {right}/{COUNT}, wrong {wrong}, {time:.0} ms");
    }
}
