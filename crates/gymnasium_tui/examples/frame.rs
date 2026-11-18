//! Render a synthetic RGB gradient through the portable half-block path.

use std::error::Error;
use std::io::{self, Write};

use gymnasium::RenderFrame;
use gymnasium_tui::FrameWidget;
use gymnasium_tui::rendering::{Buffer, Rect, Widget};
use io::BufWriter;
use ratatui_core::style::Color;

fn main() -> Result<(), Box<dyn Error>> {
    let width = 16;
    let height = 16;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb.extend_from_slice(&[
                u8::try_from(x * 17)?,
                u8::try_from(y * 17)?,
                u8::try_from((x + y) * 8)?,
            ]);
        }
    }

    let frame = RenderFrame::rgb_array(rgb, width, height)?;
    let widget = FrameWidget::try_new(&frame)?;
    let area = Rect::new(0, 0, 16, 8);
    let mut buffer = Buffer::empty(area);
    (&widget).render(area, &mut buffer);

    let stdout = io::stdout();
    let mut output = BufWriter::new(stdout.lock());
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            let cell = &buffer[(x, y)];
            let (foreground, background) = match (cell.fg, cell.bg) {
                (Color::Rgb(fr, fg, fb), Color::Rgb(br, bg, bb)) => ((fr, fg, fb), (br, bg, bb)),
                _ => {
                    return Err(io::Error::other(
                        "portable frame demo expected truecolor RGB cells",
                    )
                    .into());
                }
            };
            write!(
                output,
                "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m{}",
                foreground.0,
                foreground.1,
                foreground.2,
                background.0,
                background.1,
                background.2,
                cell.symbol()
            )?;
        }
        writeln!(output, "\x1b[0m")?;
    }
    writeln!(
        output,
        "portable RGB half-block demo: {}x{} pixels -> {}x{} cells",
        width, height, area.width, area.height
    )?;
    output.flush()?;
    Ok(())
}
