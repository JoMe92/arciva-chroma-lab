use crate::QuickFixAdjustments;
use async_trait::async_trait;

#[derive(Debug, thiserror::Error)]
pub enum RendererError {
    #[error("WebGPU not supported")]
    WebGpuNotSupported,
    #[error("WebGL2 not supported")]
    WebGl2NotSupported,
    #[error("Initialization failed: {0}")]
    InitFailed(String),
    #[error("Render failed: {0}")]
    RenderFailed(String),
}

/// A rendered RGBA frame. Cropping can make it smaller than the source.
pub struct RenderedFrame {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub histogram: Vec<u32>,
}

#[async_trait(?Send)]
pub trait Renderer {
    /// Initialize the renderer with the given canvas (optional)
    async fn init(&mut self) -> Result<(), RendererError>;

    /// Images, masks and repairs. The GPU backends do not have them.
    fn pipeline(&mut self) -> Option<&mut crate::operations::PreviewPipeline> {
        None
    }

    /// Render a frame with the given settings and return the result as a buffer
    async fn render(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        settings: &QuickFixAdjustments,
        source_id: Option<&str>,
    ) -> Result<RenderedFrame, RendererError>;

    /// Render directly to a canvas (if applicable)
    /// This is useful for the preview path to avoid readback
    async fn render_to_canvas(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        settings: &QuickFixAdjustments,
        canvas: &web_sys::HtmlCanvasElement,
        source_id: Option<&str>,
    ) -> Result<(), RendererError>;

    /// Set a 3D LUT for color grading with an optional ID for caching.
    /// Data is flat RGB float array. Size is dimension size (e.g. 33 for 33x33x33).
    async fn set_lut(
        &mut self,
        _id: Option<&str>,
        _data: &[f32],
        _size: u32,
    ) -> Result<(), RendererError> {
        Ok(()) // Default implementation for backends that don't support it yet
    }

    /// Keeps the table of a look, or forgets it. The GPU backends have no looks.
    fn set_look_lut(
        &mut self,
        _id: Option<&str>,
        _lut: Option<(Vec<f32>, u32)>,
    ) -> Result<(), RendererError> {
        Ok(())
    }

    /// The table for the look of `settings`.
    fn look_lut(&self, _settings: &QuickFixAdjustments) -> Option<crate::look::Lut<'_>> {
        None
    }
}
