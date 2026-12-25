//! The colors that a ColorChecker Classic should have.
//!
//! The values are those of the maker, as CIELAB in the light D50. They were taken from the
//! library [colour](https://github.com/colour-science/colour), which has this licence:
//!
//! > Copyright 2013 Colour Developers. Redistribution and use in source and binary forms,
//! > with or without modification, are permitted under the terms of the BSD 3-Clause
//! > licence, see `LICENSE-colour` beside this crate.

use crate::color::{from_print, Color};
use serde::{Deserialize, Serialize};

pub const COLUMNS: usize = 6;
pub const ROWS: usize = 4;
pub const PATCHES: usize = COLUMNS * ROWS;
/// The first patch of the gray row, which is white.
pub const WHITE: usize = 18;

/// The pigments changed in November 2014.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Edition {
    /// Made since November 2014, also all charts named Calibrite.
    #[default]
    Current,
    Before2014,
}

pub const NAMES: [&str; PATCHES] = [
    "Dark skin",
    "Light skin",
    "Blue sky",
    "Foliage",
    "Blue flower",
    "Bluish green",
    "Orange",
    "Purplish blue",
    "Moderate red",
    "Purple",
    "Yellow green",
    "Orange yellow",
    "Blue",
    "Green",
    "Red",
    "Yellow",
    "Magenta",
    "Cyan",
    "White",
    "Light gray",
    "Gray",
    "Medium gray",
    "Dark gray",
    "Black",
];

impl Edition {
    /// CIELAB in the light D50, row by row, beginning with dark skin.
    pub fn lab(self) -> &'static [Color; PATCHES] {
        match self {
            Self::Current => &CURRENT,
            Self::Before2014 => &BEFORE_2014,
        }
    }

    /// Linear Rec. 2020, in which a perfect white is 1.
    pub fn linear(self) -> [Color; PATCHES] {
        self.lab().map(from_print)
    }
}

#[rustfmt::skip]
const CURRENT: [Color; PATCHES] = [
    [37.54, 14.37, 14.92], // dark skin
    [64.66, 19.27, 17.50], // light skin
    [49.32, -3.82, -22.54], // blue sky
    [43.46, -12.74, 22.72], // foliage
    [54.94, 9.61, -24.79], // blue flower
    [70.48, -32.26, -0.37], // bluish green
    [62.73, 35.83, 56.50], // orange
    [39.43, 10.75, -45.17], // purplish blue
    [50.57, 48.64, 16.67], // moderate red
    [30.10, 22.54, -20.87], // purple
    [71.77, -24.13, 58.19], // yellow green
    [71.51, 18.24, 67.37], // orange yellow
    [28.37, 15.42, -49.80], // blue
    [54.38, -39.72, 32.27], // green
    [42.43, 51.05, 28.62], // red
    [81.80, 2.67, 80.41], // yellow
    [50.63, 51.28, -14.12], // magenta
    [49.57, -29.71, -28.32], // cyan
    [95.19, -1.03, 2.93], // white 9.5 (.05 D)
    [81.29, -0.57, 0.44], // neutral 8 (.23 D)
    [66.89, -0.75, -0.06], // neutral 6.5 (.44 D)
    [50.76, -0.13, 0.14], // neutral 5 (.70 D)
    [35.63, -0.46, -0.48], // neutral 3.5 (1.05 D)
    [20.64, 0.07, -0.46], // black 2 (1.5 D)
];

#[rustfmt::skip]
const BEFORE_2014: [Color; PATCHES] = [
    [37.99, 13.55, 14.06], // dark skin
    [65.71, 18.13, 17.81], // light skin
    [49.93, -4.88, -21.90], // blue sky
    [43.14, -13.09, 21.90], // foliage
    [55.11, 8.84, -25.40], // blue flower
    [70.72, -33.40, -0.20], // bluish green
    [62.66, 36.07, 57.10], // orange
    [40.02, 10.41, -45.96], // purplish blue
    [51.12, 48.24, 16.25], // moderate red
    [30.33, 22.98, -21.59], // purple
    [72.53, -23.71, 57.26], // yellow green
    [71.94, 19.36, 67.86], // orange yellow
    [28.78, 14.18, -50.30], // blue
    [55.26, -38.34, 31.37], // green
    [42.10, 53.38, 28.19], // red
    [81.73, 4.04, 79.82], // yellow
    [51.94, 49.99, -14.57], // magenta
    [51.04, -28.63, -28.64], // cyan
    [96.54, -0.43, 1.19], // white 9.5 (.05 D)
    [81.26, -0.64, -0.33], // neutral 8 (.23 D)
    [66.77, -0.73, -0.50], // neutral 6.5 (.44 D)
    [50.87, -0.15, -0.27], // neutral 5 (.70 D)
    [35.66, -0.42, -1.23], // neutral 3.5 (1.05 D)
    [20.46, -0.08, -0.97], // black 2 (1.5 D)
];
