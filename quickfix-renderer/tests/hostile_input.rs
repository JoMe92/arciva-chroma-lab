//! Input that nobody should be able to use to end the program or fill its memory.

use quickfix_renderer::masks::{self, Images};
use quickfix_renderer::operations::{
    final_render_tiled, final_render_with_images, process_frame_internal, PreviewPipeline,
};
use quickfix_renderer::{lut_parser::parse_lut, CurvePoint, QuickFixAdjustments};

fn adjustments(json: &str) -> QuickFixAdjustments {
    serde_json::from_str(json).unwrap()
}

#[test]
fn a_photo_with_the_wrong_number_of_bytes_is_refused() {
    let settings = QuickFixAdjustments::default();
    for length in [0, 47, 49, 64] {
        let data = vec![0; length];
        assert!(process_frame_internal(&data, 4, 3, &settings, None).is_err());
        assert!(final_render_tiled(&data, 4, 3, &settings, None).is_err());
    }
}

/// Neither a preview nor an export may panic. Errors are fine.
fn render_both(width: u32, height: u32, adjustments: &QuickFixAdjustments) {
    let data = vec![128u8; width as usize * height as usize * 4];
    let _ = process_frame_internal(&data, width, height, adjustments, None);
    let _ = final_render_tiled(&data, width, height, adjustments, None);
}

#[test]
fn a_cube_file_cannot_ask_for_any_amount_of_memory() {
    for size in ["257", "2048", "65536", "4294967295"] {
        assert!(parse_lut(&format!("LUT_3D_SIZE {size}\n0 0 0\n"), "cube").is_err());
        assert!(parse_lut(&format!("LUT_3D_SIZE {size}\n"), "cube").is_err());
    }
}

#[test]
fn a_3dl_file_cannot_ask_for_any_amount_of_memory() {
    let grid = "0 ".repeat(5000);
    assert!(parse_lut(&grid, "3dl").is_err());
}

#[test]
fn luts_contain_only_numbers() {
    let lines = "0 0 0\n".repeat(7);
    for value in ["NaN", "inf", "-inf", "1e999"] {
        let content = format!("LUT_3D_SIZE 2\n{lines}0 {value} 0\n");
        assert!(parse_lut(&content, "cube").is_err(), "{value}");
    }
}

#[test]
fn deeply_nested_xmp_files_are_no_problem() {
    // What looks like the end of an element inside of other parts does not count.
    for level in [
        "<a>",
        "<a><!--</a>-->",
        "<a b='/>'>",
        "<a><![CDATA[</a>]]>",
        "<a><?b </a>?>",
    ] {
        let error = parse_lut(&level.repeat(200_000), "xmp").unwrap_err();
        assert!(error.contains("too many levels"), "{level}: {error}");
    }
    let many = format!(
        "<a>{}<Table>1</Table></a>",
        "<b c='>'/><d></d>".repeat(5000)
    );
    let error = parse_lut(&many, "xmp").unwrap_err();
    assert!(!error.contains("levels"), "{error}");
}

#[test]
fn photos_without_pixels_are_refused() {
    let everything = adjustments(
        r#"{"crop": {"rotation": 3, "rect": {"x": 0, "y": 0, "width": 0.5, "height": 0.5}},
            "sharpen": {"amount": 1, "radius": 1, "threshold": 0}, "clarity": {"amount": 1},
            "retouch": [{"type": "heal", "strokes": [{"points": [0.5, 0.5], "radius": 0.1}],
                         "offset": [0.1, 0.1]}]}"#,
    );
    for (width, height) in [(0, 0), (0, 5), (5, 0)] {
        assert!(process_frame_internal(&[], width, height, &everything, None).is_err());
        assert!(final_render_tiled(&[], width, height, &everything, None).is_err());
        let mut pipeline = PreviewPipeline::default();
        assert!(pipeline
            .layer_mask(&[], width, height, &everything, 0)
            .is_err());
    }
}

#[test]
fn a_radius_cannot_ask_for_any_amount_of_memory() {
    for radius in ["1e4", "1e9", "1e38"] {
        let json = format!(
            r#"{{"sharpen": {{"amount": 1, "radius": {radius}, "threshold": 0}},
                "layers": [{{"adjustments":
                    {{"sharpen": {{"amount": 1, "radius": {radius}, "threshold": 0}}}}}}]}}"#
        );
        render_both(40, 30, &adjustments(&json));
    }
}

#[test]
fn numbers_that_are_none_do_not_stop_the_program() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut settings = adjustments(
            r#"{"curves": {"intensity": 1, "master": {"points": []}, "luminance": {"points": []}},
                "sharpen": {"amount": 1, "radius": 1, "threshold": 0, "masking": 0.5},
                "crop": {"rotation": 0, "rect": {"x": 0, "y": 0, "width": 1, "height": 1}},
                "distortion": {"k1": 0, "k2": 0}, "geometry": {"vertical": 0},
                "vignette": {"amount": 1, "midpoint": 0, "roundness": 0, "feather": 0},
                "retouch": [{"type": "heal", "strokes": [{"points": [0.5, 0.5], "radius": 0.1}],
                             "offset": [0, 0]}]}"#,
        );
        let points = vec![
            CurvePoint { x: 0.0, y: 0.0 },
            CurvePoint { x: value, y: 0.5 },
            CurvePoint { x: 0.5, y: value },
            CurvePoint { x: 1.0, y: 1.0 },
        ];
        let curves = settings.curves.as_mut().unwrap();
        curves.master.as_mut().unwrap().points = points.clone();
        curves.luminance.as_mut().unwrap().points = points;
        settings.sharpen.as_mut().unwrap().radius = value;
        let crop = settings.crop.as_mut().unwrap();
        crop.rotation = Some(value);
        crop.rect.as_mut().unwrap().x = value;
        settings.distortion.as_mut().unwrap().k1 = value;
        settings.geometry.as_mut().unwrap().vertical = Some(value);
        settings.vignette.as_mut().unwrap().midpoint = value;
        render_both(40, 30, &settings);
    }
}

#[test]
fn places_far_outside_of_the_photo_do_not_stop_the_program() {
    for value in ["1e38", "-1e38", "3e9"] {
        let json = format!(
            r#"{{"retouch": [
                {{"type": "clone", "strokes": [{{"points": [0.5, 0.5, {value}, 0.2], "radius": 0.1}}],
                  "offset": [{value}, {value}]}},
                {{"type": "heal", "strokes": [{{"points": [0.5, 0.5], "radius": {value}}}],
                  "offset": [{value}, 0]}}],
              "layers": [{{"adjustments": {{"exposure": {{"exposure": {value}}}}},
                "mask": [{{"type": "radial", "center": [{value}, 0], "radius": [{value}, 1]}},
                         {{"type": "linear", "from": [{value}, 0], "to": [0, {value}]}}]}}]}}"#
        );
        render_both(40, 30, &adjustments(&json));
    }
}

#[test]
fn a_mask_of_the_wrong_size_is_not_refined() {
    // The product of these sides does not fit into 32 bits.
    let side = 1usize << 31;
    assert!(masks::refine(&[], &[], side, side * 2, 3).is_empty());
    assert!(masks::refine(&[], &[], 0, 7, 3).is_empty());
}

#[test]
fn empty_images_are_no_masks() {
    assert!(masks::named_image(0, 5, Vec::new()).is_none());
    let settings = adjustments(
        r#"{"layers": [{"adjustments": {"exposure": {"exposure": 1}},
                        "mask": [{"type": "image", "image": "a"}]}]}"#,
    );
    let mut images = Images::new();
    let empty = std::sync::Arc::new(image::RgbaImage::new(0, 0));
    images.insert("a".to_string(), empty);
    let data = vec![9u8; 4 * 4 * 4];
    assert!(final_render_with_images(&data, 4, 4, &settings, None, &images).is_ok());
}
