//! Non-materializing JSON preflight that applies the dataset budget to one
//! JSONL record before `serde_json` allocates it.

use crate::dataset::{
    DatasetLimits,
    limits::{bump, exceeded, to_u64_saturating},
};
use crate::{DatasetLimit, DatasetLimitLocation, GymnasiumError, GymnasiumResult};

pub(super) fn limit_error(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    line_number: Option<usize>,
) -> GymnasiumError {
    exceeded(
        resource,
        limit,
        observed,
        DatasetLimitLocation::new(line_number),
    )
}

fn check_record_bytes(
    byte_len: usize,
    limits: &DatasetLimits,
    line_number: Option<usize>,
) -> GymnasiumResult<()> {
    let observed = to_u64_saturating(byte_len);
    let limit = to_u64_saturating(limits.max_record_bytes());
    if byte_len > limits.max_record_bytes() {
        return Err(limit_error(
            DatasetLimit::RecordBytes,
            limit,
            observed,
            line_number,
        ));
    }
    if observed > limits.max_total_bytes() {
        return Err(limit_error(
            DatasetLimit::TotalBytes,
            limits.max_total_bytes(),
            observed,
            line_number,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum JsonlRecordKind {
    Unknown,
    Metadata,
    Episode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct JsonPreflight {
    pub(super) kind: JsonlRecordKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsonContext {
    Record,
    Type,
    Payload,
    Reset,
    Transition,
    TransitionsArray,
    Tensor,
    TensorValues,
    Info,
    InfoValues,
    InfoDynamic,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsonStringKind {
    Other,
    Type,
    Payload,
    Reset,
    Observation,
    Info,
    Action,
    FinalObservation,
    Values,
    Transitions,
    Metadata,
    Episode,
}

#[derive(Clone, Copy, Debug)]
struct JsonValueSummary {
    string_kind: JsonStringKind,
}

struct JsonPreflightScanner<'a> {
    bytes: &'a [u8],
    position: usize,
    limits: &'a DatasetLimits,
    line_number: Option<usize>,
    json_elements: usize,
    transition_elements: usize,
    record_kind: JsonlRecordKind,
    enforce_episode_paths: bool,
}

pub(super) fn preflight_json(
    line: &str,
    limits: &DatasetLimits,
    line_number: Option<usize>,
) -> GymnasiumResult<JsonPreflight> {
    check_record_bytes(line.len(), limits, line_number)?;
    let first_pass = JsonPreflightScanner::new(line, limits, line_number, false).scan()?;
    // Identify the tagged wire record before applying tensor/transition path
    // budgets. Metadata and unknown payload objects may contain custom keys
    // with those names, so they stay governed by generic JSON limits.
    if first_pass.kind == JsonlRecordKind::Episode {
        JsonPreflightScanner::new(line, limits, line_number, true).scan()?;
    }
    Ok(JsonPreflight {
        kind: first_pass.kind,
    })
}

impl<'a> JsonPreflightScanner<'a> {
    fn new(
        line: &'a str,
        limits: &'a DatasetLimits,
        line_number: Option<usize>,
        enforce_episode_paths: bool,
    ) -> Self {
        Self {
            bytes: line.as_bytes(),
            position: 0,
            limits,
            line_number,
            json_elements: 0,
            transition_elements: 0,
            record_kind: JsonlRecordKind::Unknown,
            enforce_episode_paths,
        }
    }

    fn scan(mut self) -> GymnasiumResult<JsonPreflight> {
        self.skip_whitespace();
        self.parse_value(JsonContext::Record, 0)?;
        self.skip_whitespace();
        if self.position != self.bytes.len() {
            return self.syntax_error("trailing characters after the JSON value");
        }
        Ok(JsonPreflight {
            kind: self.record_kind,
        })
    }

    fn parse_value(
        &mut self,
        context: JsonContext,
        depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return self.syntax_error("expected a JSON value");
        };
        match byte {
            b'{' => self.parse_object(context, depth),
            b'[' => self.parse_array(context, depth),
            b'"' => {
                let string = self.parse_string()?;
                Ok(JsonValueSummary {
                    string_kind: string.kind,
                })
            }
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b't' => {
                self.parse_literal(b"true")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            _ => self.syntax_error("unexpected byte while parsing a JSON value"),
        }
    }

    fn parse_object(
        &mut self,
        context: JsonContext,
        parent_depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        let depth = parent_depth.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::JsonDepth,
                to_u64_saturating(self.limits.max_json_depth()),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.position += 1;
        self.skip_whitespace();
        if self.take_if(b'}') {
            return Ok(JsonValueSummary {
                string_kind: JsonStringKind::Other,
            });
        }

        loop {
            self.bump_json_elements()?;
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect_byte(b':')?;
            let child_context = if self.enforce_episode_paths {
                match (context, key.kind) {
                    (JsonContext::Record, JsonStringKind::Type) => JsonContext::Type,
                    (JsonContext::Record, JsonStringKind::Payload) => JsonContext::Payload,
                    (JsonContext::Payload, JsonStringKind::Reset) => JsonContext::Reset,
                    (JsonContext::Payload, JsonStringKind::Transitions) => {
                        JsonContext::TransitionsArray
                    }
                    (JsonContext::Reset, JsonStringKind::Observation) => JsonContext::Tensor,
                    (JsonContext::Reset, JsonStringKind::Info) => JsonContext::Info,
                    (JsonContext::Transition, JsonStringKind::Action)
                    | (JsonContext::Transition, JsonStringKind::Observation)
                    | (JsonContext::Transition, JsonStringKind::FinalObservation) => {
                        JsonContext::Tensor
                    }
                    (JsonContext::Transition, JsonStringKind::Info) => JsonContext::Info,
                    (JsonContext::Tensor, JsonStringKind::Values) => JsonContext::TensorValues,
                    (JsonContext::Info, JsonStringKind::Values) => JsonContext::InfoValues,
                    (JsonContext::InfoValues, _) => JsonContext::InfoDynamic,
                    (JsonContext::InfoDynamic, _) => JsonContext::InfoDynamic,
                    _ => JsonContext::Other,
                }
            } else if context == JsonContext::Record && key.kind == JsonStringKind::Type {
                JsonContext::Type
            } else {
                JsonContext::Other
            };
            let value = self.parse_value(child_context, depth)?;
            if context == JsonContext::Record && key.kind == JsonStringKind::Type {
                self.record_kind = match (self.record_kind, value.string_kind) {
                    (_, JsonStringKind::Episode) | (JsonlRecordKind::Episode, _) => {
                        JsonlRecordKind::Episode
                    }
                    (_, JsonStringKind::Metadata) => JsonlRecordKind::Metadata,
                    (kind, _) => kind,
                };
            }
            self.skip_whitespace();
            if self.take_if(b'}') {
                break;
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b'}') {
                return self.syntax_error("trailing comma in a JSON object");
            }
        }

        Ok(JsonValueSummary {
            string_kind: JsonStringKind::Other,
        })
    }

    fn parse_array(
        &mut self,
        context: JsonContext,
        parent_depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        let depth = parent_depth.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::JsonDepth,
                to_u64_saturating(self.limits.max_json_depth()),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        // serde also accepts a struct written as a positional array. The path
        // budgets above follow object keys only, so an episode's structs must be
        // objects or their transition and tensor limits would go unchecked.
        if self.enforce_episode_paths
            && matches!(
                context,
                JsonContext::Record
                    | JsonContext::Payload
                    | JsonContext::Reset
                    | JsonContext::Transition
                    | JsonContext::Tensor
                    | JsonContext::Info
            )
        {
            return self
                .syntax_error("expected a JSON object in an episode record, found an array");
        }
        self.position += 1;
        self.skip_whitespace();
        let mut length = 0_usize;
        if self.take_if(b']') {
            return Ok(JsonValueSummary {
                string_kind: JsonStringKind::Other,
            });
        }

        loop {
            let next_length = length.checked_add(1).ok_or_else(|| {
                limit_error(
                    DatasetLimit::JsonElements,
                    to_u64_saturating(self.limits.max_json_elements()),
                    u64::MAX,
                    self.line_number,
                )
            })?;
            self.bump_json_elements()?;
            match context {
                JsonContext::TensorValues => self.check_limit(
                    DatasetLimit::TensorElements,
                    next_length,
                    self.limits.max_tensor_elements(),
                )?,
                JsonContext::TransitionsArray => {
                    let transition_elements = self.bump_transition_elements()?;
                    self.check_limit(
                        DatasetLimit::TransitionsPerEpisode,
                        transition_elements,
                        self.limits.max_transitions_per_episode(),
                    )?;
                }
                _ => {}
            }
            let element_context = match context {
                JsonContext::TransitionsArray => JsonContext::Transition,
                _ => JsonContext::Other,
            };
            self.parse_value(element_context, depth)?;
            length = next_length;
            self.skip_whitespace();
            if self.take_if(b']') {
                break;
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b']') {
                return self.syntax_error("trailing comma in a JSON array");
            }
        }

        Ok(JsonValueSummary {
            string_kind: JsonStringKind::Other,
        })
    }

    fn parse_string(&mut self) -> GymnasiumResult<JsonString> {
        self.expect_byte(b'"')?;
        let mut segment_start = self.position;
        let mut decoded_bytes = 0_usize;
        let mut keyword = KeywordBuffer::new();
        loop {
            let Some(byte) = self.bytes.get(self.position).copied() else {
                return self.syntax_error("unterminated JSON string");
            };
            match byte {
                b'"' => {
                    self.add_string_segment(
                        &mut decoded_bytes,
                        &mut keyword,
                        segment_start,
                        self.position,
                    )?;
                    self.position += 1;
                    return Ok(JsonString {
                        kind: keyword.kind(),
                    });
                }
                b'\\' => {
                    self.add_string_segment(
                        &mut decoded_bytes,
                        &mut keyword,
                        segment_start,
                        self.position,
                    )?;
                    self.position += 1;
                    self.parse_escape(&mut decoded_bytes, &mut keyword)?;
                    segment_start = self.position;
                }
                0..=0x1f => return self.syntax_error("control byte in a JSON string"),
                _ => self.position += 1,
            }
        }
    }

    fn parse_escape(
        &mut self,
        decoded_bytes: &mut usize,
        keyword: &mut KeywordBuffer,
    ) -> GymnasiumResult<()> {
        let Some(escape) = self.bytes.get(self.position).copied() else {
            return self.syntax_error("unterminated JSON escape");
        };
        self.position += 1;
        match escape {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                keyword.push(match escape {
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    value => value,
                });
                self.add_string_bytes(decoded_bytes, 1)
            }
            b'u' => {
                let first = self.parse_hex_quad()?;
                let code_point = if (0xD800..=0xDBFF).contains(&first) {
                    let marker_end = self
                        .position
                        .checked_add(2)
                        .ok_or_else(|| self.syntax_error_value("truncated Unicode escape"))?;
                    if self.bytes.get(self.position..marker_end) != Some(b"\\u") {
                        return self
                            .syntax_error("high surrogate is not followed by a low surrogate");
                    }
                    self.position = marker_end;
                    let second = self.parse_hex_quad()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return self.syntax_error("invalid low surrogate in a JSON string");
                    }
                    0x1_0000 + ((u32::from(first) - 0xD800) << 10) + u32::from(second) - 0xDC00
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    return self.syntax_error("unpaired low surrogate in a JSON string");
                } else {
                    u32::from(first)
                };
                let width = char::from_u32(code_point)
                    .ok_or_else(|| self.syntax_error_value("invalid Unicode scalar value"))?
                    .len_utf8();
                if code_point <= 0x7f {
                    keyword.push(u8::try_from(code_point).unwrap_or_default());
                } else {
                    keyword.invalidate();
                }
                self.add_string_bytes(decoded_bytes, width)
            }
            _ => self.syntax_error("invalid escape in a JSON string"),
        }
    }

    fn parse_hex_quad(&mut self) -> GymnasiumResult<u16> {
        let end = self
            .position
            .checked_add(4)
            .ok_or_else(|| self.syntax_error_value("truncated Unicode escape"))?;
        let Some(digits) = self.bytes.get(self.position..end) else {
            return self.syntax_error("truncated Unicode escape");
        };
        let mut value = 0_u16;
        for digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return self.syntax_error("invalid hexadecimal Unicode escape"),
            };
            value = (value << 4) | u16::from(nibble);
        }
        self.position = end;
        Ok(value)
    }

    fn add_string_segment(
        &self,
        decoded_bytes: &mut usize,
        keyword: &mut KeywordBuffer,
        start: usize,
        end: usize,
    ) -> GymnasiumResult<()> {
        // `bytes` is a `&str` and both ends sit next to an ASCII `"` or `\`
        // escape, so the segment is valid UTF-8.
        let segment = &self.bytes[start..end];
        for &byte in segment {
            keyword.push(byte);
        }
        self.add_string_bytes(decoded_bytes, segment.len())
    }

    fn add_string_bytes(&self, decoded_bytes: &mut usize, amount: usize) -> GymnasiumResult<()> {
        let next = decoded_bytes.checked_add(amount).ok_or_else(|| {
            limit_error(
                DatasetLimit::StringBytes,
                to_u64_saturating(self.limits.max_string_bytes()),
                u64::MAX,
                self.line_number,
            )
        })?;
        if next > self.limits.max_string_bytes() {
            return Err(limit_error(
                DatasetLimit::StringBytes,
                to_u64_saturating(self.limits.max_string_bytes()),
                to_u64_saturating(next),
                self.line_number,
            ));
        }
        *decoded_bytes = next;
        Ok(())
    }

    fn parse_number(&mut self) -> GymnasiumResult<()> {
        if self.take_if(b'-') && self.bytes.get(self.position).is_none() {
            return self.syntax_error("truncated JSON number");
        }
        match self.bytes.get(self.position).copied() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => {
                self.position += 1;
                while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            }
            _ => return self.syntax_error("invalid JSON number"),
        }
        if self.take_if(b'.') {
            let start = self.position;
            while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                self.position += 1;
            }
            if start == self.position {
                return self.syntax_error("JSON number fraction has no digits");
            }
        }
        if self.take_if(b'e') || self.take_if(b'E') {
            let _ = self.take_if(b'+') || self.take_if(b'-');
            let start = self.position;
            while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                self.position += 1;
            }
            if start == self.position {
                return self.syntax_error("JSON number exponent has no digits");
            }
        }
        Ok(())
    }

    fn parse_literal(&mut self, literal: &[u8]) -> GymnasiumResult<()> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| self.syntax_error_value("truncated JSON literal"))?;
        if self.bytes.get(self.position..end) != Some(literal) {
            return self.syntax_error("invalid JSON literal");
        }
        self.position = end;
        Ok(())
    }

    fn bump_json_elements(&mut self) -> GymnasiumResult<()> {
        bump(
            &mut self.json_elements,
            self.limits.max_json_elements(),
            DatasetLimit::JsonElements,
            DatasetLimitLocation::new(self.line_number),
        )
    }

    fn bump_transition_elements(&mut self) -> GymnasiumResult<usize> {
        let next = self.transition_elements.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::TransitionsPerEpisode,
                to_u64_saturating(self.limits.max_transitions_per_episode()),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.transition_elements = next;
        Ok(next)
    }

    fn check_limit(
        &self,
        resource: DatasetLimit,
        observed: usize,
        limit: usize,
    ) -> GymnasiumResult<()> {
        if observed > limit {
            return Err(limit_error(
                resource,
                to_u64_saturating(limit),
                to_u64_saturating(observed),
                self.line_number,
            ));
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while matches!(
            self.bytes.get(self.position),
            Some(b' ' | b'\n' | b'\r' | b'\t')
        ) {
            self.position += 1;
        }
    }

    fn take_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expect_byte(&mut self, expected: u8) -> GymnasiumResult<()> {
        if self.take_if(expected) {
            Ok(())
        } else {
            self.syntax_error("unexpected byte in JSON structure")
        }
    }

    fn syntax_error<T>(&self, message: &str) -> GymnasiumResult<T> {
        Err(GymnasiumError::ValueError(format!(
            "Failed to preflight JSON trajectory record at byte {}{}: {message}",
            self.position,
            self.line_number
                .map_or(String::new(), |line| format!(" on line {line}")),
        )))
    }

    fn syntax_error_value(&self, message: &str) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "Failed to preflight JSON trajectory record at byte {}{}: {message}",
            self.position,
            self.line_number
                .map_or(String::new(), |line| format!(" on line {line}")),
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct JsonString {
    kind: JsonStringKind,
}

struct KeywordBuffer {
    bytes: [u8; 24],
    length: usize,
    valid: bool,
}

impl KeywordBuffer {
    fn new() -> Self {
        Self {
            bytes: [0; 24],
            length: 0,
            valid: true,
        }
    }

    fn push(&mut self, byte: u8) {
        if !self.valid {
            return;
        }
        if let Some(slot) = self.bytes.get_mut(self.length) {
            *slot = byte;
            self.length += 1;
        } else {
            self.valid = false;
        }
    }

    fn invalidate(&mut self) {
        self.valid = false;
    }

    fn kind(&self) -> JsonStringKind {
        if !self.valid {
            return JsonStringKind::Other;
        }
        match &self.bytes[..self.length] {
            b"type" => JsonStringKind::Type,
            b"payload" => JsonStringKind::Payload,
            b"reset" => JsonStringKind::Reset,
            b"observation" => JsonStringKind::Observation,
            b"info" => JsonStringKind::Info,
            b"action" => JsonStringKind::Action,
            b"final_observation" => JsonStringKind::FinalObservation,
            b"values" => JsonStringKind::Values,
            b"transitions" => JsonStringKind::Transitions,
            b"metadata" => JsonStringKind::Metadata,
            b"episode" => JsonStringKind::Episode,
            _ => JsonStringKind::Other,
        }
    }
}
