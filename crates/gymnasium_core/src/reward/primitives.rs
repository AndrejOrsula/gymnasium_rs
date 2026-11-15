use crate::{GymnasiumError, Result, RewardRange};
use std::f64::consts::LN_2;

/// Comparison used by a hard threshold. Equality is always an explicit choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Comparison {
    /// The value is strictly below the threshold.
    Less,
    /// The value is below or equal to the threshold.
    LessEqual,
    /// The value is strictly above the threshold.
    Greater,
    /// The value is above or equal to the threshold.
    GreaterEqual,
}

/// Direction of a logistic soft threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    /// Reward increases as the metric rises above the threshold.
    Increasing,
    /// Reward increases as the metric falls below the threshold.
    Decreasing,
}

/// Optional conversion of a task metric before evaluating a reward shape.
///
/// Distances and thresholds use the metric's own units. Transforms perform no clipping to an
/// environment's space and do not decide whether an episode has succeeded or ended.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum RewardInput {
    /// Use the signed metric unchanged.
    #[default]
    Value,
    /// `max(abs(value - target) - tolerance, 0)`. Tolerance must be finite and nonnegative.
    Distance {
        /// Reference metric value from which distance is measured.
        target: f64,
        /// Nonnegative radius of the zero-distance tolerance band.
        tolerance: f64,
    },
    /// `max(value - threshold, 0)`: excess above an allowed upper bound.
    Above {
        /// Upper bound; only excess metric values produce a positive input.
        threshold: f64,
    },
    /// `max(threshold - value, 0)`: shortfall below an allowed lower bound.
    Below {
        /// Lower bound; only deficient metric values produce a positive input.
        threshold: f64,
    },
}

impl RewardInput {
    fn validate(self) -> Result<()> {
        match self {
            Self::Value => Ok(()),
            Self::Distance { target, tolerance } => {
                finite(target, "reward target")?;
                nonnegative(tolerance, "reward tolerance")
            }
            Self::Above { threshold } | Self::Below { threshold } => {
                finite(threshold, "reward input threshold")
            }
        }
    }

    fn evaluate(self, value: f64) -> Result<f64> {
        let transformed = match self {
            Self::Value => value,
            Self::Distance { target, tolerance } => {
                let distance = (value - target).abs();
                finite(distance, "reward target distance")?;
                (distance - tolerance).max(0.0)
            }
            Self::Above { threshold } if value > threshold => value - threshold,
            Self::Below { threshold } if value < threshold => threshold - value,
            Self::Above { .. } | Self::Below { .. } => 0.0,
        };
        finite(transformed, "transformed reward input")?;
        Ok(transformed)
    }
}

/// A reward function of one transformed scalar `x` and a signed weight `w`.
///
/// All configuration values must be finite. Scales, radii and limits must be strictly positive;
/// logistic sharpness may be zero. A cost's `limit` caps its **weighted contribution**, not its
/// input. The bounded kernels have a peak of `w` at zero; a negative weight makes that peak a
/// penalty, not a distant-error penalty. Use a cost shape for penalties that grow with error.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum RewardShape {
    /// `w`, independent of the metric (which must still be finite).
    Constant,
    /// `clamp(w * x, -limit, limit)`. Preserves the input's sign.
    SignedLinear {
        /// Positive cap on the absolute weighted contribution.
        limit: f64,
    },
    /// `clamp(w * abs(x), -limit, limit)`.
    AbsoluteLinear {
        /// Positive cap on the weighted absolute distance cost.
        limit: f64,
    },
    /// `clamp(w * x², -limit, limit)`.
    Quadratic {
        /// Positive cap on the weighted squared distance cost.
        limit: f64,
    },
    /// `clamp(w * ln(cosh(x)), -limit, limit)`, evaluated without overflowing `cosh`.
    LogCosh {
        /// Positive cap on the weighted smooth distance cost.
        limit: f64,
    },
    /// `w * exp(-0.5 * (x / scale)²)`. Scale is the Gaussian standard deviation.
    Gaussian {
        /// Positive standard deviation controlling kernel width, in metric units.
        scale: f64,
    },
    /// `w * exp(-abs(x) / scale)`.
    Laplacian {
        /// Positive decay length, in metric units.
        scale: f64,
    },
    /// `w * (1 - tanh(abs(x) / scale))`; this is not the reciprocal-cosh kernel.
    OneMinusTanh {
        /// Positive transition length, in metric units.
        scale: f64,
    },
    /// `w / (1 + (x / scale)²)`, a kernel with a slower tail than Gaussian.
    Lorentzian {
        /// Positive width of the kernel, in metric units.
        scale: f64,
    },
    /// `w * (1 - (x / radius)²)²` inside `abs(x) < radius`, exactly zero outside.
    /// Compose with [`RewardInput::Distance`] for a flat tolerance band.
    Tukey {
        /// Positive radius beyond which the reward is zero, in metric units.
        radius: f64,
    },
    /// `w` when the comparison holds, zero otherwise.
    Threshold {
        /// Finite metric value used by the comparison.
        threshold: f64,
        /// Inclusive or exclusive relation tested against the threshold.
        comparison: Comparison,
    },
    /// `w * sigmoid(sign * (x - threshold) * sharpness)`, using a stable logistic function.
    /// Increasing uses sign `+1`, decreasing uses `-1`; sharpness zero yields `w / 2`.
    SoftThreshold {
        /// Finite metric value at the logistic midpoint.
        threshold: f64,
        /// Nonnegative slope controlling transition steepness.
        sharpness: f64,
        /// Side of the threshold that approaches the full reward.
        direction: Direction,
    },
}

impl RewardShape {
    fn validate(self) -> Result<()> {
        match self {
            Self::Constant => Ok(()),
            Self::SignedLinear { limit }
            | Self::AbsoluteLinear { limit }
            | Self::Quadratic { limit }
            | Self::LogCosh { limit } => positive(limit, "reward limit"),
            Self::Gaussian { scale }
            | Self::Laplacian { scale }
            | Self::OneMinusTanh { scale }
            | Self::Lorentzian { scale } => positive(scale, "reward scale"),
            Self::Tukey { radius } => positive(radius, "reward radius"),
            Self::Threshold { threshold, .. } => finite(threshold, "reward threshold"),
            Self::SoftThreshold {
                threshold,
                sharpness,
                ..
            } => {
                finite(threshold, "reward threshold")?;
                nonnegative(sharpness, "reward sharpness")
            }
        }
    }

    fn evaluate(self, value: f64, weight: f64) -> f64 {
        match self {
            Self::Constant => weight,
            Self::SignedLinear { limit } => (value * weight).clamp(-limit, limit),
            Self::AbsoluteLinear { limit } => {
                capped_cost(value.abs() * weight.abs(), weight, limit)
            }
            Self::Quadratic { limit } => {
                // Weight before the second multiplication: x² may overflow (or underflow)
                // even when the weighted square is representable. A resulting infinity is a
                // legitimately saturated nonnegative cost, never an unchecked NaN.
                let magnitude = (weight.abs() * value.abs()) * value.abs();
                capped_cost(magnitude, weight, limit)
            }
            Self::LogCosh { limit } => {
                let x = value.abs();
                let magnitude = if x < 1e-8 {
                    // ln(cosh(x)) = x²/2 + O(x⁴). The omitted correction is below f64
                    // precision here. Weight first to retain representable tiny-input costs.
                    ((weight.abs() * x) * x) * 0.5
                } else {
                    let log_cosh = if x < 1.0 {
                        // cosh(x) - 1 = 2*sinh(x/2)² avoids cancellation near zero.
                        (2.0 * (x * 0.5).sinh().powi(2)).ln_1p()
                    } else {
                        x + (-2.0 * x).exp().ln_1p() - LN_2
                    };
                    log_cosh * weight.abs()
                };
                capped_cost(magnitude, weight, limit)
            }
            Self::Gaussian { scale } => {
                let ratio = value / scale;
                weighted_exp(-0.5 * ratio * ratio, weight)
            }
            Self::Laplacian { scale } => weighted_exp(-value.abs() / scale, weight),
            Self::OneMinusTanh { scale } => {
                let ratio = value.abs() / scale;
                if ratio < 0.5 {
                    (1.0 - ratio.tanh()) * weight
                } else {
                    // 1 - tanh(x) = 2*exp(-2x)/(1+exp(-2x)). Avoid subtracting a
                    // rounded-to-one tanh and retain a representable weighted tail.
                    let exponent = -2.0 * ratio;
                    weighted_exp(exponent, weight) * (2.0 / (1.0 + exponent.exp()))
                }
            }
            Self::Lorentzian { scale } => {
                if value.abs() <= scale {
                    let ratio = value / scale;
                    weight / (1.0 + ratio * ratio)
                } else {
                    // Use the reciprocal ratio in the tail and multiply the weight first;
                    // either x/scale or its square can overflow while the reward stays finite.
                    let inverse = scale / value.abs();
                    ((weight * inverse) * inverse) / (1.0 + inverse * inverse)
                }
            }
            Self::Tukey { radius } => {
                let ratio = value.abs() / radius;
                if ratio >= 1.0 {
                    0.0
                } else {
                    (1.0 - ratio * ratio).powi(2) * weight
                }
            }
            Self::Threshold {
                threshold,
                comparison,
            } => {
                let matches = match comparison {
                    Comparison::Less => value < threshold,
                    Comparison::LessEqual => value <= threshold,
                    Comparison::Greater => value > threshold,
                    Comparison::GreaterEqual => value >= threshold,
                };
                if matches { weight } else { 0.0 }
            }
            Self::SoftThreshold {
                threshold,
                sharpness,
                direction,
            } => {
                if sharpness == 0.0 {
                    return weight * 0.5;
                }
                let delta = match direction {
                    Direction::Increasing => value - threshold,
                    Direction::Decreasing => threshold - value,
                };
                let x = if delta.is_finite() {
                    delta * sharpness
                } else {
                    // Opposite large operands may overflow before a tiny slope is applied.
                    // In this branch the scaled operands also have opposite signs, so their
                    // subtraction cannot create infinity-minus-infinity cancellation.
                    match direction {
                        Direction::Increasing => value * sharpness - threshold * sharpness,
                        Direction::Decreasing => threshold * sharpness - value * sharpness,
                    }
                };
                if x >= 0.0 {
                    weight / (1.0 + (-x).exp())
                } else {
                    weighted_exp(x, weight) / (1.0 + x.exp())
                }
            }
        }
    }
}

/// A validated weighted reward term, with pure scalar and host-batch evaluation.
///
/// Configuration is private and copied by value; there is no mutable normalization-bound cache.
/// Non-finite samples are rejected even when the weight is zero. Disabled terms otherwise skip
/// their input transform and shape. Arithmetic follows host `f64` rounding/underflow behavior;
/// this API does not promise bitwise transcendental parity across architectures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewardTerm {
    weight: f64,
    shape: RewardShape,
    input: RewardInput,
}

impl RewardTerm {
    /// Create a term that directly consumes the signed metric.
    /// Invalid shape configuration is rejected even for a disabled (zero-weight) term.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `weight` is not finite, a shape `limit`,
    /// `scale` or `radius` is not finite and positive, a shape `threshold` is not finite, or a
    /// [`RewardShape::SoftThreshold`] `sharpness` is not finite and nonnegative.
    pub fn new(weight: f64, shape: RewardShape) -> Result<Self> {
        finite(weight, "reward weight")?;
        shape.validate()?;
        Ok(Self {
            weight,
            shape,
            input: RewardInput::Value,
        })
    }

    /// Return a term with a validated input transform. Shape thresholds then apply to the
    /// transformed input, not to the original metric.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when a [`RewardInput::Distance`] `target` is not
    /// finite or its `tolerance` is not finite and nonnegative, or a [`RewardInput::Above`] or
    /// [`RewardInput::Below`] `threshold` is not finite.
    pub fn with_input(mut self, input: RewardInput) -> Result<Self> {
        input.validate()?;
        self.input = input;
        Ok(self)
    }

    /// Return the signed multiplier applied to this term's reward shape.
    #[must_use]
    pub const fn weight(&self) -> f64 {
        self.weight
    }

    /// Return the scalar reward function evaluated by this term.
    #[must_use]
    pub const fn shape(&self) -> RewardShape {
        self.shape
    }

    /// Return the metric transformation applied before evaluating the shape.
    #[must_use]
    pub const fn input(&self) -> RewardInput {
        self.input
    }

    /// Whether this term has a nonzero weight.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.weight != 0.0
    }

    /// Conservative finite bounds of the weighted/capped contribution.
    ///
    /// The returned [`RewardRange`] always has both endpoints. Bounds can be loose after an
    /// input transform, and separately reported extremes need not be jointly attainable when
    /// combining several terms. Disabled terms have exactly `[0, 0]`.
    #[must_use]
    pub fn range(&self) -> RewardRange {
        let (min, max) = if self.enabled() {
            match self.shape {
                RewardShape::Constant => (self.weight, self.weight),
                RewardShape::SignedLinear { limit } => (-limit, limit),
                RewardShape::AbsoluteLinear { limit }
                | RewardShape::Quadratic { limit }
                | RewardShape::LogCosh { limit } => {
                    if self.weight < 0.0 {
                        (-limit, 0.0)
                    } else {
                        (0.0, limit)
                    }
                }
                RewardShape::Gaussian { .. }
                | RewardShape::Laplacian { .. }
                | RewardShape::OneMinusTanh { .. }
                | RewardShape::Lorentzian { .. }
                | RewardShape::Tukey { .. }
                | RewardShape::Threshold { .. }
                | RewardShape::SoftThreshold { .. } => (self.weight.min(0.0), self.weight.max(0.0)),
            }
        } else {
            (0.0, 0.0)
        };
        RewardRange {
            min: Some(min),
            max: Some(max),
        }
    }

    /// Evaluate one finite task metric.
    ///
    /// An input transform whose subtraction cannot be represented by `f64` is rejected. Explicit
    /// cost caps saturate overflowing weighted magnitudes; bounded kernels saturate at their
    /// mathematical tails. NaN is never hidden by a clamp or a zero weight.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `value` is not finite (even for a disabled
    /// term), or, for an enabled term, when the transformed input or the weighted result is not
    /// finite.
    pub fn evaluate(&self, value: f64) -> Result<f64> {
        finite(value, "reward input")?;
        if !self.enabled() {
            return Ok(0.0);
        }
        let input = self.input.evaluate(value)?;
        let reward = self.shape.evaluate(input, self.weight);
        finite(reward, "reward output")?;
        Ok(reward)
    }

    /// Evaluate a host slice into an equally sized output slice, without allocating.
    ///
    /// Empty slices succeed. Length, every input and all arithmetic are validated before any
    /// output is written. Failure therefore leaves the entire output unchanged, including on a
    /// late invalid sample. This operation performs no device synchronization or readback.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values` and `output` differ in length, and
    /// propagates the first [`Self::evaluate`] error; `output` is untouched in both cases.
    ///
    /// # Panics
    ///
    /// Does not panic: evaluation is pure, so every value that passed the validation pass also
    /// succeeds in the write pass.
    pub fn evaluate_batch(&self, values: &[f64], output: &mut [f64]) -> Result<()> {
        if values.len() != output.len() {
            return Err(GymnasiumError::ValueError(format!(
                "reward batch requires equal input/output lengths, got {} and {}",
                values.len(),
                output.len()
            )));
        }
        for &value in values {
            self.evaluate(value)?;
        }
        for (&value, out) in values.iter().zip(output) {
            *out = self
                .evaluate(value)
                .expect("pure reward evaluation was validated before writing");
        }
        Ok(())
    }
}

fn capped_cost(magnitude: f64, weight: f64, limit: f64) -> f64 {
    // Every producer uses nonnegative arithmetic on validated inputs. Preserve NaN should that
    // invariant ever regress, so the public result validator rejects it instead of hiding it.
    magnitude.clamp(0.0, limit).copysign(weight)
}

fn weighted_exp(exponent: f64, weight: f64) -> f64 {
    let kernel = exponent.exp();
    if kernel < f64::MIN_POSITIVE && weight.abs() > 1.0 {
        // Avoid losing a representable weighted result by underflowing its unit kernel first.
        // Every caller supplies a nonpositive exponent, so weight*half cannot overflow.
        let half = (exponent * 0.5).exp();
        (weight * half) * half
    } else {
        weight * kernel
    }
}

pub(super) fn finite(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(GymnasiumError::ValueError(format!("{name} must be finite")));
    }
    Ok(())
}

fn positive(value: f64, name: &str) -> Result<()> {
    finite(value, name)?;
    if value <= 0.0 {
        return Err(GymnasiumError::ValueError(format!(
            "{name} must be positive"
        )));
    }
    Ok(())
}

fn nonnegative(value: f64, name: &str) -> Result<()> {
    finite(value, name)?;
    if value < 0.0 {
        return Err(GymnasiumError::ValueError(format!(
            "{name} must be nonnegative"
        )));
    }
    Ok(())
}
