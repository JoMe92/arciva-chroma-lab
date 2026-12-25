//! Colors measured with a chart: finding a ColorChecker in a photo, calibrating a camera
//! with it, making profiles of films, and lookup tables of both.
//!
//! This crate takes colors and returns numbers. It reads no RAW files and knows neither
//! users nor a database. Linear colors are Rec. 2020 with the white point D65, in which
//! 1.0 is the white of the sensor.
//!
//! | Module | Content |
//! | --- | --- |
//! | [`chart`] | Finds a chart, reads its patches and judges them |
//! | [`reference`] | The colors a chart should have |
//! | [`calibrate`] | From a chart to the matrix of a camera |
//! | [`profile`] | The model of a profile, and the grid that applies it |
//! | [`fit`] | From pairs of charts to a profile |
//! | [`table`] | Lookup tables: reading, writing, calculating from a profile |
//! | [`dcp`] | Calibrations as a DNG camera profile |

pub mod calibrate;
pub mod chart;
pub mod color;
pub mod dcp;
#[doc(hidden)]
pub mod drawn;
pub mod fit;
pub mod profile;
pub mod reference;
mod solve;
pub mod table;

/// Does the work for each number up to `count`, on all cores if there are several.
pub(crate) fn each<T: Send>(count: usize, work: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        (0..count).into_par_iter().map(work).collect()
    }
    #[cfg(target_arch = "wasm32")]
    (0..count).map(work).collect()
}
