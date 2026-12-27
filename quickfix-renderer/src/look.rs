//! A look: a step of its own between the user's light and color and the layers.
use crate::api_types::Lut3DSettings;
use crate::operations::{clamp, ReadyLayer};
use crate::{GrainSettings, LayerAdjustments, QuickFixAdjustments, VignetteSettings};
use serde::{Deserialize, Serialize};

/// A table of colors, red first, and the number of its steps for each channel.
pub type Lut<'a> = (&'a [f32], u32);

/// The tables that a render needs. A single `Option` is the one of the photo.
#[derive(Debug, Clone, Copy, Default)]
pub struct Luts<'a> {
    /// For `QuickFixAdjustments::lut`.
    pub photo: Option<Lut<'a>>,
    /// For the `lut` of the look.
    pub look: Option<Lut<'a>>,
}

impl<'a> From<Option<Lut<'a>>> for Luts<'a> {
    fn from(photo: Option<Lut<'a>>) -> Self {
        Self { photo, look: None }
    }
}

/// What a look can change: the same as a layer, and three effects of a whole photo.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct LookAdjustments {
    #[serde(flatten)]
    pub colors: LayerAdjustments,
    /// Its table is `Luts::look`.
    pub lut: Option<Lut3DSettings>,
    pub grain: Option<GrainSettings>,
    pub vignette: Option<VignetteSettings>,
}

/// The `id` and `name` in the saved adjustments are only for the interface.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LookSettings {
    /// From 0 to 1.
    pub strength: f32,
    pub adjustments: LookAdjustments,
}

impl Default for LookSettings {
    fn default() -> Self {
        Self {
            strength: 1.0,
            adjustments: LookAdjustments::default(),
        }
    }
}

impl QuickFixAdjustments {
    /// The look with its strength, unless it has none.
    fn active_look(&self) -> Option<(&LookAdjustments, f32)> {
        let look = self.look.as_ref()?;
        let strength = clamp(look.strength, 0.0, 1.0);
        (strength > 0.0).then_some((&look.adjustments, strength))
    }

    /// The step that changes the colors.
    pub(crate) fn look_step(&self, luts: Luts) -> Option<ReadyLayer> {
        let (look, strength) = self.active_look()?;
        let lut = look.lut.as_ref().filter(|_| luts.look.is_some());
        (lut.is_some() || !look.colors.is_empty()).then(|| {
            let adjustments = QuickFixAdjustments {
                lut: lut.cloned(),
                ..look.colors.to_adjustments()
            };
            ReadyLayer::new(adjustments, strength)
        })
    }

    /// The vignette of the photo or, if it has none, that of the look.
    pub(crate) fn final_vignette(&self) -> Option<VignetteSettings> {
        self.vignette.clone().or_else(|| {
            let (look, strength) = self.active_look()?;
            let mut vignette = look.vignette.clone()?;
            vignette.amount = clamp(vignette.amount, -1.0, 1.0) * strength;
            Some(vignette)
        })
    }

    /// The grain of the photo or, if it has none, that of the look.
    pub(crate) fn final_grain(&self) -> Option<GrainSettings> {
        self.grain.clone().or_else(|| {
            let (look, strength) = self.active_look()?;
            let mut grain = look.grain.clone()?;
            grain.amount = clamp(grain.amount, 0.0, 1.0) * strength;
            Some(grain)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operations::{final_render_tiled, process_frame_internal};

    const LIGHT: &str = r#""exposure":{"exposure":0.3},"color":{"temperature":0.2}"#;
    const LOOK: &str = r#""curves":{"intensity":1,"master":{"points":[{"x":0,"y":0.1},{"x":1,"y":0.9}]}},"color":{"saturation":-0.5}"#;

    fn photo(width: u32, height: u32) -> Vec<u8> {
        let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let pixel = |(x, y)| [(x * 7 % 256) as u8, (y * 5 % 256) as u8, (x + y) as u8, 255];
        pixels.flat_map(pixel).collect()
    }

    fn preview(data: &[u8], json: &str, luts: Luts) -> Vec<u8> {
        let adjustments = serde_json::from_str(json).unwrap();
        let height = data.len() as u32 / 4 / 90;
        process_frame_internal(data, 90, height, &adjustments, luts)
            .unwrap()
            .0
    }

    /// Two steps for each channel, all with the same color.
    fn table(color: [f32; 3]) -> Vec<f32> {
        color.repeat(8)
    }

    #[test]
    fn without_strength_or_adjustments_nothing_changes() {
        let data = photo(90, 60);
        let red = table([1.0, 0.0, 0.0]);
        let luts = Luts {
            photo: None,
            look: Some((&red, 2)),
        };
        let plain = preview(&data, &format!("{{{LIGHT}}}"), luts);
        for look in [
            format!(
                r#"{{"strength":0,"adjustments":{{{LOOK},"lut":{{"intensity":1}},
                "grain":{{"amount":0.5,"size":"fine"}},
                "vignette":{{"amount":-0.8,"midpoint":0.2,"roundness":0,"feather":0.5}}}}}}"#
            ),
            r#"{"id":"none","name":"Nothing","strength":1,"adjustments":{},"later":3}"#.into(),
            "{}".into(),
            "null".into(),
        ] {
            let json = format!(r#"{{{LIGHT},"look":{look}}}"#);
            assert!(preview(&data, &json, luts) == plain, "{look}");
        }
    }

    #[test]
    fn a_full_look_is_like_a_layer_without_a_mask() {
        let data = photo(90, 60);
        let none = Luts::default();
        for strength in [1.0, 0.6] {
            let look = format!(
                r#"{{{LIGHT},"look":{{"strength":{strength},"adjustments":{{{LOOK},"sharpen":{{"amount":0.5,"radius":1.5,"threshold":0}}}}}}}}"#
            );
            let layer = format!(
                r#"{{{LIGHT},"layers":[{{"opacity":{strength},"adjustments":{{{LOOK},"sharpen":{{"amount":0.5,"radius":1.5,"threshold":0}}}}}}]}}"#
            );
            assert!(preview(&data, &look, none) == preview(&data, &layer, none));
        }
    }

    #[test]
    fn it_runs_after_the_light_and_before_the_layers() {
        let data = photo(90, 60);
        let none = Luts::default();
        let layer = r#"{"adjustments":{"levels":{"master":{"black":0.3}}}}"#;
        let all = format!(r#"{{{LIGHT},"look":{{"adjustments":{{{LOOK}}}}},"layers":[{layer}]}}"#);
        let first = preview(&data, &format!("{{{LIGHT}}}"), none);
        let second = preview(&first, &format!("{{{LOOK}}}"), none);
        let third = preview(&second, &format!(r#"{{"layers":[{layer}]}}"#), none);
        assert!(preview(&data, &all, none) == third);
    }

    #[test]
    fn its_table_runs_before_the_one_of_the_photo() {
        let data = photo(90, 60);
        let (red, blue) = (table([1.0, 0.0, 0.0]), table([0.0, 0.0, 1.0]));
        let luts = Luts {
            photo: Some((&blue, 2)),
            look: Some((&red, 2)),
        };
        let json = |photo: f32, look: f32, strength: f32| {
            format!(
                r#"{{"lut":{{"intensity":{photo}}},"look":{{"strength":{strength},"adjustments":{{"lut":{{"intensity":{look}}}}}}}}}"#
            )
        };
        let first = |json: String| preview(&data, &json, luts)[..3].to_vec();
        assert_eq!(first(json(1.0, 1.0, 1.0)), [0, 0, 255]);
        assert_eq!(first(json(0.0, 1.0, 1.0)), [255, 0, 0]);
        // Half of the blue over the red. The first pixel is black.
        assert_eq!(first(json(0.5, 1.0, 1.0)), [127, 0, 127]);
        assert_eq!(first(json(0.0, 1.0, 0.5)), [128, 0, 0]);
        // A look without its table does not take the one of the photo.
        let without = Some((blue.as_slice(), 2)).into();
        assert!(preview(&data, &json(0.0, 1.0, 1.0), without) == data);
    }

    #[test]
    fn grain_and_vignette_of_the_photo_count_first() {
        let data = photo(90, 60);
        let none = Luts::default();
        let grain =
            |amount: f32| format!(r#""grain":{{"amount":{amount},"size":"fine","seed":4}}"#);
        let vignette = |amount: f32| {
            format!(
                r#""vignette":{{"amount":{amount},"midpoint":0.3,"roundness":0,"feather":0.5}}"#
            )
        };
        let look = format!(
            r#""look":{{"strength":0.5,"adjustments":{{{},{}}}}}"#,
            grain(0.8),
            vignette(-0.6)
        );
        let render = |json: String| preview(&data, &format!("{{{json}}}"), none);
        let half = render(format!("{},{}", grain(0.4), vignette(-0.3)));
        assert!(render(look.clone()) == half);
        let own = format!("{},{}", grain(0.1), vignette(0.2));
        assert!(render(format!("{own},{look}")) == render(own));
    }

    #[test]
    fn preview_and_export_agree() {
        // Smooth, so that the neighbourhood effects round the same way.
        let (width, height) = (1300, 700);
        let data: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .flat_map(|(x, y)| [(x / 6) as u8, (y / 4) as u8, 90, 255])
            .collect();
        let red = table([1.0, 0.2, 0.0]);
        let luts = Luts {
            photo: None,
            look: Some((&red, 2)),
        };
        let compare = |sharpen: f32| {
            let json = format!(
                r#"{{{LIGHT},"crop":{{"rect":{{"x":0.1,"y":0,"width":0.8,"height":1}}}},
            "look":{{"strength":0.7,"adjustments":{{{LOOK},"clarity":{{"amount":0.5}},
            "sharpen":{{"amount":{sharpen},"radius":2,"threshold":0}},"lut":{{"intensity":0.3}},
            "grain":{{"amount":0.2,"size":"fine"}},
            "vignette":{{"amount":-0.5,"midpoint":0.3,"roundness":0.2,"feather":0.5}}}}}},
            "layers":[{{"adjustments":{{"exposure":{{"exposure":0.2}}}},
            "mask":[{{"type":"linear","from":[0.5,0.1],"to":[0.5,0.8]}}]}}]}}"#
            );
            let adjustments = serde_json::from_str(&json).unwrap();
            let (preview, w, h, histogram) =
                process_frame_internal(&data, width, height, &adjustments, luts).unwrap();
            let (export, ew, eh) =
                final_render_tiled(&data, width, height, &adjustments, luts).unwrap();
            assert_eq!((w, h), (ew, eh));
            assert_eq!(histogram, crate::operations::compute_histogram(&preview));
            let mut counts = vec![0; 256];
            for (a, b) in export.iter().zip(&preview) {
                counts[a.abs_diff(*b) as usize] += 1;
            }
            counts
        };
        let counts = compare(0.0);
        assert!(
            counts[1..].iter().all(|count| *count == 0),
            "{:?}",
            &counts[..9]
        );
        // At the edge of the photo, sharpening looks at fewer pixels in a preview, while a
        // tile repeats the last ones. That can make a small difference.
        let counts = compare(0.6);
        let (two, more) = (counts[2], counts[3..].iter().sum::<usize>());
        assert!(more == 0 && two * 1000 < counts[0], "{:?}", &counts[..9]);
    }
}
