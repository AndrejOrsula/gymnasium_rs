//! Deterministic charts for generic scalar series.

use std::collections::BTreeMap;

use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::style::{Color, Style};
use ratatui_core::symbols::Marker;
use ratatui_core::widgets::Widget;
use ratatui_widgets::block::Block;
use ratatui_widgets::borders::Borders;
use ratatui_widgets::chart::{Axis, Chart, Dataset, GraphType, LegendPosition};
use ratatui_widgets::clear::Clear;
use ratatui_widgets::paragraph::Paragraph;

use crate::{ScalarSeries, SeriesKey};

const PALETTE: [Color; 8] = [
    Color::Cyan,
    Color::Magenta,
    Color::Green,
    Color::Yellow,
    Color::Blue,
    Color::Red,
    Color::LightCyan,
    Color::LightMagenta,
];

/// Optional horizontal reference line.
#[derive(Clone, Debug, PartialEq)]
pub struct TrendThreshold {
    label: String,
    value: f64,
}

impl TrendThreshold {
    /// Creates a labeled horizontal line at `value` in the chart's data units.
    #[must_use]
    pub fn new(label: impl Into<String>, value: f64) -> Self {
        Self {
            label: label.into(),
            value,
        }
    }

    /// Returns the label shown beside the reference line.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns the reference value in the chart's data units.
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }
}

/// A stable multi-series line chart with visible data-quality warnings.
#[derive(Clone, Debug)]
pub struct TrendChart<'series> {
    series: Vec<&'series ScalarSeries>,
    threshold: Option<TrendThreshold>,
}

impl<'series> TrendChart<'series> {
    /// Creates a chart from borrowed scalar series.
    #[must_use]
    pub fn new<I>(series: I) -> Self
    where
        I: IntoIterator<Item = &'series ScalarSeries>,
    {
        Self {
            series: series.into_iter().collect(),
            threshold: None,
        }
    }

    /// Adds a labeled horizontal reference line in the series' value units.
    #[must_use]
    pub fn threshold(mut self, label: impl Into<String>, value: f64) -> Self {
        self.threshold = Some(TrendThreshold::new(label, value));
        self
    }

    /// Returns the chart's borrowed series in input order.
    #[must_use]
    pub fn series(&self) -> &[&'series ScalarSeries] {
        &self.series
    }

    /// Returns the optional horizontal reference line.
    #[must_use]
    pub fn threshold_ref(&self) -> Option<&TrendThreshold> {
        self.threshold.as_ref()
    }

    /// Counts rejected samples and a non-finite reference line.
    #[must_use]
    pub fn warning_count(&self) -> u64 {
        self.series
            .iter()
            .fold(0_u64, |total, series| {
                total.saturating_add(series.warning_count())
            })
            .saturating_add(u64::from(
                self.threshold
                    .as_ref()
                    .is_some_and(|threshold| !threshold.value.is_finite()),
            ))
    }

    fn prepare(&self) -> PreparedChart {
        let mut sorted = self.series.clone();
        sorted.sort_by(|left, right| left.key().cmp(right.key()));

        let mut label_counts = BTreeMap::new();
        for series in &sorted {
            *label_counts.entry(series.label()).or_insert(0_usize) += 1;
        }

        let mut exact_x_extrema: Option<(u64, u64)> = None;
        let mut y_extrema = None;
        for series in &sorted {
            for point in series.points_iter() {
                exact_x_extrema = Some(match exact_x_extrema {
                    Some((minimum, maximum)) => (minimum.min(point.x), maximum.max(point.x)),
                    None => (point.x, point.x),
                });
                extend_extrema(&mut y_extrema, point.value);
            }
        }

        let finite_threshold = self
            .threshold
            .as_ref()
            .filter(|threshold| threshold.value.is_finite());
        if let Some(threshold) = finite_threshold {
            extend_extrema(&mut y_extrema, threshold.value);
        }
        let raw_y_bounds = padded_bounds(y_extrema);
        let y_labels = axis_labels(raw_y_bounds);
        let y_scale = plot_scale(raw_y_bounds);
        let y_bounds = raw_y_bounds.map(|value| value / y_scale);

        let x_origin = exact_x_extrema.map_or(0, |(minimum, _)| minimum);
        let mut x_extrema = None;
        let mut prepared_series = Vec::with_capacity(sorted.len());
        for series in sorted {
            let name = if label_counts.get(series.label()).copied().unwrap_or(0) > 1 {
                format!("{} {}", series.label(), display_key_parts(series.key()))
            } else {
                series.label().to_string()
            };
            let mut points = Vec::new();
            for point in series.points_iter() {
                let x = point.x.saturating_sub(x_origin) as f64;
                extend_extrema(&mut x_extrema, x);
                points.push((x, point.value / y_scale));
            }
            prepared_series.push(PreparedSeries { name, points });
        }

        let x_bounds = padded_bounds(x_extrema);
        let x_labels = exact_x_axis_labels(exact_x_extrema, x_bounds);
        let threshold = finite_threshold.map(|threshold| PreparedThreshold {
            name: format!("threshold: {}", threshold.label),
            points: [
                (x_bounds[0], threshold.value / y_scale),
                (x_bounds[1], threshold.value / y_scale),
            ],
        });

        PreparedChart {
            series: prepared_series,
            threshold,
            x_bounds,
            x_labels,
            y_bounds,
            y_labels,
            warnings: self.warning_count(),
        }
    }
}

impl Widget for &TrendChart<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        Clear.render(area, buf);

        let prepared = self.prepare();
        let title = if prepared.warnings == 0 {
            "trends".to_string()
        } else {
            format!("trends warnings={}", prepared.warnings)
        };
        if area.width < 12 || area.height < 4 {
            Paragraph::new(if prepared.warnings == 0 {
                "trend data".to_string()
            } else {
                format!("warnings={}", prepared.warnings)
            })
            .block(Block::default().title(title).borders(Borders::ALL))
            .render(area, buf);
            return;
        }

        // Reserve the optional threshold slot up front so the push below cannot
        // force a reallocation of the exactly-sized collection.
        let mut datasets = Vec::with_capacity(prepared.series.len() + 1);
        datasets.extend(prepared.series.iter().enumerate().map(|(index, series)| {
            Dataset::default()
                // Borrowed from `prepared`, which outlives these datasets.
                .name(series.name.as_str())
                .data(&series.points)
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::default().fg(PALETTE[index % PALETTE.len()]))
        }));
        if let Some(threshold) = &prepared.threshold {
            datasets.push(
                Dataset::default()
                    .name(threshold.name.as_str())
                    .data(&threshold.points)
                    .marker(Marker::Braille)
                    .graph_type(GraphType::Line)
                    .style(Style::default().fg(Color::Yellow)),
            );
        }

        let x_axis = Axis::default()
            .title("step")
            .bounds(prepared.x_bounds)
            .labels(prepared.x_labels.iter().map(String::as_str));
        let y_axis = Axis::default()
            .title("value")
            .bounds(prepared.y_bounds)
            .labels(prepared.y_labels.iter().map(String::as_str));
        Chart::new(datasets)
            .block(Block::default().title(title).borders(Borders::ALL))
            .x_axis(x_axis)
            .y_axis(y_axis)
            .legend_position(Some(LegendPosition::TopRight))
            .render(area, buf);
    }
}

#[derive(Debug)]
struct PreparedSeries {
    name: String,
    points: Vec<(f64, f64)>,
}

#[derive(Debug)]
struct PreparedThreshold {
    name: String,
    points: [(f64, f64); 2],
}

#[derive(Debug)]
struct PreparedChart {
    series: Vec<PreparedSeries>,
    threshold: Option<PreparedThreshold>,
    x_bounds: [f64; 2],
    x_labels: [String; 3],
    y_bounds: [f64; 2],
    y_labels: [String; 3],
    warnings: u64,
}

fn display_key_parts(key: &SeriesKey) -> String {
    format!("{:?}", key.parts())
}

fn extend_extrema(extrema: &mut Option<(f64, f64)>, value: f64) {
    *extrema = Some(match *extrema {
        Some((minimum, maximum)) => (minimum.min(value), maximum.max(value)),
        None => (value, value),
    });
}

fn padded_bounds(extrema: Option<(f64, f64)>) -> [f64; 2] {
    let Some((minimum, maximum)) = extrema else {
        return [0.0, 1.0];
    };
    if minimum == maximum {
        let padding = (minimum.abs() * 0.05).max(1.0);
        return finite_ordered_bounds(minimum - padding, maximum + padding);
    }

    let span = maximum - minimum;
    let padding = if span.is_finite() {
        span * 0.05
    } else {
        minimum.abs().max(maximum.abs()) * 0.05
    };
    finite_ordered_bounds(minimum - padding, maximum + padding)
}

fn finite_ordered_bounds(lower: f64, upper: f64) -> [f64; 2] {
    let lower = if lower.is_finite() { lower } else { -f64::MAX };
    let upper = if upper.is_finite() { upper } else { f64::MAX };
    if lower < upper {
        [lower, upper]
    } else {
        [0.0, 1.0]
    }
}

fn plot_scale(bounds: [f64; 2]) -> f64 {
    let magnitude = bounds[0].abs().max(bounds[1].abs());
    // Ratatui multiplies a coordinate difference by the raster extent before
    // dividing by the span. Braille uses up to four dots per u16-sized cell
    // axis, and a difference can reach twice the largest coordinate magnitude.
    // Normalize unsafe ranges only, retaining ordinary plots' exact geometry.
    // Subnormal spans also need normalization to avoid underflow in mapping.
    if magnitude > f64::MAX / (8.0 * f64::from(u16::MAX))
        || bounds[1] - bounds[0] < f64::MIN_POSITIVE
    {
        magnitude
    } else {
        1.0
    }
}

fn exact_x_axis_labels(extrema: Option<(u64, u64)>, fallback: [f64; 2]) -> [String; 3] {
    let Some((minimum, maximum)) = extrema else {
        return axis_labels(fallback);
    };
    let midpoint = minimum + (maximum - minimum) / 2;
    [
        minimum.to_string(),
        midpoint.to_string(),
        maximum.to_string(),
    ]
}

fn axis_labels(bounds: [f64; 2]) -> [String; 3] {
    let midpoint = bounds[0] / 2.0 + bounds[1] / 2.0;
    [
        format_axis_value(bounds[0]),
        format_axis_value(midpoint),
        format_axis_value(bounds[1]),
    ]
}

fn format_axis_value(value: f64) -> String {
    let magnitude = value.abs();
    if magnitude >= 10_000.0 || (magnitude > 0.0 && magnitude < 0.01) {
        format!("{value:.1e}")
    } else {
        format!("{value:.2}")
    }
}

#[cfg(test)]
mod tests {
    use ratatui_core::style::Modifier;
    use std::iter;

    use super::*;
    use crate::{PushOutcome, headless};

    fn scalar(key: &[&str], label: &str, points: &[(u64, f64)]) -> ScalarSeries {
        let mut series = ScalarSeries::new(SeriesKey::from_parts(key.iter().copied()), label);
        for &(x, value) in points {
            assert_eq!(series.push(x, value), PushOutcome::Accepted);
        }
        series
    }

    fn render(chart: &TrendChart<'_>, area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        chart.render(area, &mut buffer);
        buffer
    }

    #[test]
    fn structural_order_and_duplicate_labels_are_stable_and_distinct() {
        let second = scalar(&["eval", "worker-2"], "reward", &[(1, 2.0)]);
        let first = scalar(&["eval", "worker-1"], "reward", &[(1, 1.0)]);
        let loss = scalar(&["train", "loss"], "loss", &[(1, 3.0)]);
        let prepared = TrendChart::new([&second, &loss, &first]).prepare();
        assert_eq!(
            prepared
                .series
                .iter()
                .map(|series| series.name.as_str())
                .collect::<Vec<_>>(),
            [
                r#"reward ["eval", "worker-1"]"#,
                r#"reward ["eval", "worker-2"]"#,
                "loss"
            ]
        );
    }

    #[test]
    fn duplicate_label_legend_disambiguation_is_injective() {
        let joined = scalar(&["a::b"], "reward", &[(1, 1.0)]);
        let split = scalar(&["a", "b"], "reward", &[(1, 2.0)]);

        let prepared = TrendChart::new([&joined, &split]).prepare();
        let names = prepared
            .series
            .iter()
            .map(|series| series.name.as_str())
            .collect::<Vec<_>>();

        assert_eq!(names, [r#"reward ["a", "b"]"#, r#"reward ["a::b"]"#]);
    }

    #[test]
    fn empty_constant_variable_and_threshold_bounds_are_defined() {
        let empty = TrendChart::new(iter::empty()).prepare();
        assert_eq!(empty.x_bounds, [0.0, 1.0]);
        assert_eq!(empty.y_bounds, [0.0, 1.0]);

        let constant = scalar(&["constant"], "constant", &[(7, 4.0)]);
        let prepared = TrendChart::new([&constant]).prepare();
        assert_eq!(prepared.x_bounds, [-1.0, 1.0]);
        assert_eq!(prepared.x_labels, ["7", "7", "7"]);
        assert_eq!(prepared.y_bounds, [3.0, 5.0]);

        let variable = scalar(&["variable"], "variable", &[(0, -10.0), (10, 10.0)]);
        let prepared = TrendChart::new([&variable])
            .threshold("solved", 20.0)
            .prepare();
        assert_eq!(prepared.x_bounds, [-0.5, 10.5]);
        assert_eq!(prepared.y_bounds, [-11.5, 21.5]);
        assert_eq!(
            prepared.threshold.unwrap().points,
            [(-0.5, 20.0), (10.5, 20.0)]
        );
    }

    #[test]
    fn adjacent_large_x_values_are_rebased_before_chart_conversion() {
        for [first, latest] in [[1_u64 << 53, (1_u64 << 53) + 1], [u64::MAX - 1, u64::MAX]] {
            let values = scalar(&["metric"], "metric", &[(first, 1.0), (latest, 2.0)]);
            let prepared = TrendChart::new([&values]).prepare();

            assert_eq!(
                prepared.series[0]
                    .points
                    .iter()
                    .map(|point| point.0)
                    .collect::<Vec<_>>(),
                [0.0, 1.0]
            );
        }
    }

    #[test]
    fn x_axis_renders_exact_u64_endpoint_labels() {
        let first = u64::MAX - 1;
        let latest = u64::MAX;
        let values = scalar(&["metric"], "metric", &[(first, 1.0), (latest, 2.0)]);

        let rendered = headless::buffer_to_string(&render(
            &TrendChart::new([&values]),
            Rect::new(0, 0, 160, 12),
        ));

        assert!(rendered.contains(&first.to_string()));
        assert!(rendered.contains(&latest.to_string()));
    }

    #[test]
    fn rejected_samples_and_nonfinite_threshold_are_visibly_warned() {
        let mut values = scalar(&["metric"], "metric", &[(0, 1.0)]);
        assert_eq!(values.push(1, f64::NAN), PushOutcome::RejectedNonFinite);
        let chart = TrendChart::new([&values]).threshold("bad", f64::INFINITY);
        assert_eq!(chart.warning_count(), 2);
        assert!(chart.prepare().threshold.is_none());

        let rendered = headless::buffer_to_string(&render(&chart, Rect::new(0, 0, 64, 12)));
        assert!(rendered.contains("warnings=2"));
        assert!(!rendered.contains("threshold: bad"));
    }

    #[test]
    fn render_is_deterministic_and_clears_reused_intersection_only() {
        let values = scalar(&["metric"], "metric", &[(0, -1.0), (1, 1.0), (2, 0.0)]);
        let chart = TrendChart::new([&values]).threshold("zero", 0.0);
        let area = Rect::new(10, 20, 36, 10);
        let expected = render(&chart, area);

        let mut reused = Buffer::empty(area);
        for cell in &mut reused.content {
            cell.set_symbol("X");
            cell.set_style(Style::default().fg(Color::Red).add_modifier(Modifier::BOLD));
        }
        chart.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut reused);
        assert_eq!(reused, expected);

        let mut partial = Buffer::empty(area);
        for cell in &mut partial.content {
            cell.set_symbol("X");
        }
        let requested = Rect::new(20, 23, 8, 4);
        chart.render(requested, &mut partial);
        assert_eq!(partial[(10, 20)].symbol(), "X");
        assert_ne!(partial[(20, 23)].symbol(), "X");
        assert_eq!(partial[(45, 29)].symbol(), "X");
    }

    #[test]
    fn zero_tiny_and_narrow_areas_are_panic_free_and_deterministic() {
        let values = scalar(&["metric"], "metric", &[(0, 1.0)]);
        let chart = TrendChart::new([&values]).threshold("bad", f64::NAN);

        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        chart.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);
        assert_eq!(zero.content(), []);

        for area in [
            Rect::new(7, 9, 1, 1),
            Rect::new(7, 9, 3, 2),
            Rect::new(7, 9, 11, 8),
        ] {
            assert_eq!(render(&chart, area), render(&chart, area));
        }
    }

    #[test]
    fn finite_extreme_charts_keep_a_visible_vertical_range() {
        for (name, samples) in [
            ("opposite", [-f64::MAX, 0.0, f64::MAX]),
            ("positive", [f64::MAX / 8.0, f64::MAX / 4.0, f64::MAX / 2.0]),
            (
                "negative",
                [-f64::MAX / 2.0, -f64::MAX / 4.0, -f64::MAX / 8.0],
            ),
            ("subnormal", [0.0, f64::from_bits(1), f64::from_bits(2)]),
        ] {
            let values = scalar(
                &[name],
                name,
                &[(0, samples[0]), (1, samples[1]), (2, samples[2])],
            );
            let area = Rect::new(0, 0, 80, 20);
            let buffer = render(&TrendChart::new([&values]), area);
            println!(
                "CAPTURE chart_{name}\n{}END_CAPTURE",
                headless::buffer_to_string(&buffer)
            );
            let plotted_rows = (area.top()..area.bottom())
                .filter(|&y| {
                    (area.left()..area.right()).any(|x| {
                        let cell = &buffer[(x, y)];
                        cell.fg == Color::Cyan
                            && cell
                                .symbol()
                                .chars()
                                .any(|ch| ('\u{2801}'..='\u{28ff}').contains(&ch))
                    })
                })
                .collect::<Vec<_>>();
            let (Some(first), Some(last)) = (plotted_rows.first(), plotted_rows.last()) else {
                panic!("{name} chart lost every plotted point");
            };
            assert!(
                last - first >= area.height / 2,
                "{name} plotted rows collapsed: {plotted_rows:?}"
            );
            assert_eq!(values.latest().unwrap().value, samples[2]);
        }
    }

    #[test]
    fn extreme_threshold_and_series_share_plot_coordinates_and_original_labels() {
        let values = scalar(&["metric"], "metric", &[(0, -f64::MAX), (1, 0.0)]);
        let chart = TrendChart::new([&values]).threshold("limit", f64::MAX);
        let buffer = render(&chart, Rect::new(0, 0, 80, 20));
        let text = headless::buffer_to_string(&buffer);
        println!("CAPTURE chart_threshold\n{text}END_CAPTURE");
        assert!(text.contains("-1.8e308"), "original lower label missing");
        assert!(text.contains("1.8e308"), "original upper label missing");
        let plotted = |y: u16, color| {
            (0..80).any(|x| {
                let cell = &buffer[(x, y)];
                cell.fg == color
                    && cell
                        .symbol()
                        .chars()
                        .any(|ch| ('\u{2801}'..='\u{28ff}').contains(&ch))
            })
        };
        assert!(
            (12..18).any(|y| plotted(y, Color::Cyan)),
            "negative series lost lower-half geometry"
        );
        assert!(
            (1..7).any(|y| plotted(y, Color::Yellow)),
            "threshold lost upper-half geometry"
        );
    }
}
