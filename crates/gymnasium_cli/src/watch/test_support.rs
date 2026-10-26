use gymnasium_tui::rendering::Buffer;

pub(super) const TRAJECTORY_FIXTURE: &str =
    include_str!("../../tests/fixtures/watch_trajectory_appended.jsonl");
pub(super) const METRICS_FIXTURE: &str =
    include_str!("../../tests/fixtures/watch_oniro_metrics.jsonl");

pub(super) fn assert_buffer_symbols_are_control_free(buffer: &Buffer) {
    let area = *buffer.area();
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            let symbol = buffer.cell((x, y)).map_or("", |cell| cell.symbol());
            assert!(
                !symbol.chars().any(char::is_control),
                "buffer cell at ({x}, {y}) contains a terminal control: {symbol:?}"
            );
        }
    }
}
