//! Non-materializing JSON syntax and budget scan for Arrow string payloads.

use crate::dataset::DatasetLimits;
use crate::dataset::limits;
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult};

/// Shared JSON budget for one Arrow row. Each payload is scanned separately so
/// no combined JSON value is materialized, while element admission covers the
/// complete row payload set.
#[derive(Default)]
pub(super) struct JsonBudget {
    elements: usize,
}

/// Performs a non-materializing JSON syntax and budget scan for one Arrow
/// string payload. The subsequent serde conversion is intentionally retained
/// for the existing opaque wire schema, but only after this scan admits the
/// payload.
pub(super) fn scan_json_payload(
    payload: &str,
    limits: &DatasetLimits,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    column: &str,
    tensor_values: bool,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<()> {
    let mut scanner = JsonScanner {
        text: payload,
        bytes: payload.as_bytes(),
        position: 0,
        limits,
        batch_index,
        row_index,
        column,
        elements: json_budget.elements,
    };
    scanner.skip_whitespace();
    let root_array_elements = scanner.parse_value(0, tensor_values)?;
    scanner.skip_whitespace();
    if scanner.position != scanner.bytes.len() {
        return Err(scanner.syntax_error("trailing characters after the JSON value"));
    }
    if tensor_values
        && let Some(element_count) = root_array_elements
        && element_count > limits.max_tensor_elements()
    {
        return Err(super::arrow_limit_error(
            DatasetLimit::TensorElements,
            limits::to_u64_saturating(limits.max_tensor_elements()),
            limits::to_u64_saturating(element_count),
            batch_index,
            row_index,
        ));
    }
    json_budget.elements = scanner.elements;
    Ok(())
}

struct JsonScanner<'payload> {
    text: &'payload str,
    bytes: &'payload [u8],
    position: usize,
    limits: &'payload DatasetLimits,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    column: &'payload str,
    elements: usize,
}

impl JsonScanner<'_> {
    fn parse_value(&mut self, depth: usize, tensor_values: bool) -> GymnasiumResult<Option<usize>> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return Err(self.syntax_error("expected a JSON value"));
        };
        match byte {
            b'{' => {
                self.parse_object(depth)?;
                Ok(None)
            }
            b'[' => self.parse_array(depth, tensor_values),
            b'"' => {
                self.parse_string()?;
                Ok(None)
            }
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(None)
            }
            b't' => {
                self.parse_literal(b"true")?;
                Ok(None)
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(None)
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(None)
            }
            _ => Err(self.syntax_error("unexpected byte while parsing a JSON value")),
        }
    }

    fn parse_object(&mut self, parent_depth: usize) -> GymnasiumResult<()> {
        let depth = parent_depth
            .checked_add(1)
            .ok_or_else(|| self.limit_error(DatasetLimit::JsonDepth, u64::MAX, u64::MAX))?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.advance(1)?;
        self.skip_whitespace();
        if self.take_if(b'}') {
            return Ok(());
        }
        loop {
            self.bump_element()?;
            self.parse_string()?;
            self.skip_whitespace();
            self.expect_byte(b':')?;
            self.parse_value(depth, false)?;
            self.skip_whitespace();
            if self.take_if(b'}') {
                return Ok(());
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b'}') {
                return Err(self.syntax_error("trailing comma in a JSON object"));
            }
        }
    }

    fn parse_array(
        &mut self,
        parent_depth: usize,
        tensor_values: bool,
    ) -> GymnasiumResult<Option<usize>> {
        let depth = parent_depth
            .checked_add(1)
            .ok_or_else(|| self.limit_error(DatasetLimit::JsonDepth, u64::MAX, u64::MAX))?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.advance(1)?;
        self.skip_whitespace();
        let mut length = 0_usize;
        if self.take_if(b']') {
            return Ok(tensor_values.then_some(0));
        }
        loop {
            length = length.checked_add(1).ok_or_else(|| {
                self.limit_error(
                    if tensor_values {
                        DatasetLimit::TensorElements
                    } else {
                        DatasetLimit::JsonElements
                    },
                    limits::to_u64_saturating(if tensor_values {
                        self.limits.max_tensor_elements()
                    } else {
                        self.limits.max_json_elements()
                    }),
                    u64::MAX,
                )
            })?;
            if tensor_values && length > self.limits.max_tensor_elements() {
                return Err(self.limit_error(
                    DatasetLimit::TensorElements,
                    limits::to_u64_saturating(self.limits.max_tensor_elements()),
                    limits::to_u64_saturating(length),
                ));
            }
            self.bump_element()?;
            self.parse_value(depth, false)?;
            self.skip_whitespace();
            if self.take_if(b']') {
                return Ok(tensor_values.then_some(length));
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b']') {
                return Err(self.syntax_error("trailing comma in a JSON array"));
            }
        }
    }

    fn parse_string(&mut self) -> GymnasiumResult<()> {
        self.expect_byte(b'"')?;
        let mut decoded_bytes = 0_usize;
        loop {
            let Some(byte) = self.bytes.get(self.position).copied() else {
                return Err(self.syntax_error("unterminated JSON string"));
            };
            match byte {
                b'"' => {
                    self.advance(1)?;
                    return Ok(());
                }
                b'\\' => {
                    let escape_position = self
                        .position
                        .checked_add(1)
                        .ok_or_else(|| self.syntax_error("JSON escape position overflows"))?;
                    let Some(escape) = self.bytes.get(escape_position).copied() else {
                        return Err(self.syntax_error("unterminated JSON escape"));
                    };
                    match escape {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.advance(2)?;
                            decoded_bytes = decoded_bytes.checked_add(1).ok_or_else(|| {
                                self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                            })?;
                        }
                        b'u' => {
                            let first = self.parse_unicode_escape()?;
                            let decoded = match first {
                                0xd800..=0xdbff => {
                                    let pair_end =
                                        self.position.checked_add(2).ok_or_else(|| {
                                            self.syntax_error("Unicode escape position overflows")
                                        })?;
                                    if self.bytes.get(self.position..pair_end) != Some(b"\\u") {
                                        return Err(
                                            self.syntax_error("unpaired leading Unicode surrogate")
                                        );
                                    }
                                    let second = self.parse_unicode_escape()?;
                                    if !(0xdc00..=0xdfff).contains(&second) {
                                        return Err(
                                            self.syntax_error("invalid Unicode surrogate pair")
                                        );
                                    }
                                    4
                                }
                                0xdc00..=0xdfff => {
                                    return Err(
                                        self.syntax_error("unpaired trailing Unicode surrogate")
                                    );
                                }
                                scalar => {
                                    let character =
                                        char::from_u32(u32::from(scalar)).ok_or_else(|| {
                                            self.syntax_error("invalid Unicode escape")
                                        })?;
                                    character.len_utf8()
                                }
                            };
                            decoded_bytes =
                                decoded_bytes.checked_add(decoded).ok_or_else(|| {
                                    self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                                })?;
                        }
                        _ => return Err(self.syntax_error("unsupported JSON escape")),
                    }
                }
                byte if byte < 0x20 => {
                    return Err(self.syntax_error("control byte in JSON string"));
                }
                _ => {
                    // Every advance stops on a character boundary of `text`.
                    let character_len = self
                        .text
                        .get(self.position..)
                        .and_then(|rest| rest.chars().next())
                        .map_or(1, char::len_utf8);
                    self.advance(character_len)?;
                    decoded_bytes = decoded_bytes.checked_add(character_len).ok_or_else(|| {
                        self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                    })?;
                }
            }
            if decoded_bytes > self.limits.max_string_bytes() {
                return Err(self.limit_error(
                    DatasetLimit::StringBytes,
                    limits::to_u64_saturating(self.limits.max_string_bytes()),
                    limits::to_u64_saturating(decoded_bytes),
                ));
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> GymnasiumResult<u16> {
        self.expect_byte(b'\\')?;
        self.expect_byte(b'u')?;
        let start = self.position;
        let end = start
            .checked_add(4)
            .ok_or_else(|| self.syntax_error("Unicode escape overflows"))?;
        let digits = self
            .bytes
            .get(start..end)
            .ok_or_else(|| self.syntax_error("incomplete Unicode escape"))?;
        let mut value = 0_u16;
        for digit in digits {
            value = value
                .checked_mul(16)
                .and_then(|value| value.checked_add(hex_value(*digit)?))
                .ok_or_else(|| self.syntax_error("invalid Unicode escape"))?;
        }
        self.position = end;
        Ok(value)
    }

    fn parse_number(&mut self) -> GymnasiumResult<()> {
        self.take_if(b'-');
        if self.take_if(b'0') {
            if matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                return Err(self.syntax_error("leading zero in JSON number"));
            }
        } else {
            self.take_digits()?;
        }
        if self.take_if(b'.') {
            self.take_digits()?;
        }
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            self.advance(1)?;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.advance(1)?;
            }
            self.take_digits()?;
        }
        Ok(())
    }

    fn take_digits(&mut self) -> GymnasiumResult<()> {
        let start = self.position;
        while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
            self.advance(1)?;
        }
        if start == self.position {
            return Err(self.syntax_error("expected digits in JSON number"));
        }
        Ok(())
    }

    fn parse_literal(&mut self, literal: &[u8]) -> GymnasiumResult<()> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| self.syntax_error("JSON literal overflows"))?;
        if self.bytes.get(self.position..end) != Some(literal) {
            return Err(self.syntax_error("invalid JSON literal"));
        }
        self.position = end;
        Ok(())
    }

    fn bump_element(&mut self) -> GymnasiumResult<()> {
        limits::bump(
            &mut self.elements,
            self.limits.max_json_elements(),
            DatasetLimit::JsonElements,
            super::arrow_limit_location(self.batch_index, self.row_index),
        )
    }

    fn check_limit(
        &self,
        resource: DatasetLimit,
        observed: usize,
        limit: usize,
    ) -> GymnasiumResult<()> {
        if observed > limit {
            return Err(self.limit_error(
                resource,
                limits::to_u64_saturating(limit),
                limits::to_u64_saturating(observed),
            ));
        }
        Ok(())
    }

    fn limit_error(&self, resource: DatasetLimit, limit: u64, observed: u64) -> GymnasiumError {
        super::arrow_limit_error(resource, limit, observed, self.batch_index, self.row_index)
    }

    fn syntax_error(&self, message: &str) -> GymnasiumError {
        let location = match (self.batch_index, self.row_index) {
            (Some(batch_index), Some(row_index)) => {
                format!("Arrow batch {batch_index} row {row_index}")
            }
            (Some(batch_index), None) => format!("Arrow batch {batch_index}"),
            _ => "Arrow".to_string(),
        };
        GymnasiumError::ValueError(format!(
            "{location} column `{}`: invalid JSON at byte {}: {message}",
            self.column, self.position
        ))
    }

    fn expect_byte(&mut self, expected: u8) -> GymnasiumResult<()> {
        if self.take_if(expected) {
            Ok(())
        } else {
            Err(self.syntax_error("unexpected byte"))
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(
            self.bytes.get(self.position),
            Some(b' ' | b'\n' | b'\r' | b'\t')
        ) {
            self.position = self.position.saturating_add(1);
        }
    }

    fn take_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position = self.position.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn advance(&mut self, amount: usize) -> GymnasiumResult<()> {
        self.position = self
            .position
            .checked_add(amount)
            .ok_or_else(|| self.syntax_error("JSON position overflows"))?;
        Ok(())
    }
}

fn hex_value(digit: u8) -> Option<u16> {
    match digit {
        b'0'..=b'9' => Some(u16::from(digit - b'0')),
        b'a'..=b'f' => Some(u16::from(digit - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(digit - b'A' + 10)),
        _ => None,
    }
}
