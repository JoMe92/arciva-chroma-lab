# color-profiles

Finds a ColorChecker Classic in a photo and calculates from it:

- a **calibration**: the matrix that turns the colors of a camera into true ones,
- a **film profile**: how a film, or any other picture, shows the same chart,
- **lookup tables** (`.cube`) and **DNG camera profiles** (`.dcp`) of both.

It is plain Rust without I/O. [Arciva](https://github.com/JoMe92/arciva) uses it in its
native module.

```rust
let found = chart::find(picture, Edition::Current)?;
let patches = chart::read(width, height, linear_color_at, &found.corners)?;
let reading = chart::examine(patches, &found.corners, Edition::Current)?;
println!("{:?} {:?}", reading.calibration.matrix, reading.warnings);
```

## How a chart is found

1. Evenly colored areas that are about square, at several limits for noise.
2. Those that lie in a regular lattice. Perspective and missing patches are fine.
3. A window of 6 x 4 cells whose colors a single matrix turns into those of the chart. This
   refuses other charts, windows and keyboards.

`cargo run --release --example find` measures it with drawn photos, and
`... --example find -- photo.ppm` tries a photo. Charts from 5 % of the width of a picture
with 1600 pixels are found, in 0.1 to 0.2 s on one core of a Raspberry Pi 5.

## Colors

Linear colors are Rec. 2020 with the white point D65. The reference values of the charts
come from [colour](https://github.com/colour-science/colour), see `LICENSE-colour`.
