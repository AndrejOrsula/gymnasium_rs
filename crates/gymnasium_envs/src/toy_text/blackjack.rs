//! Native, replacement-deck Blackjack.
//!
//! The observation is `[player_sum, dealer_upcard, usable_ace]`. The latent state also keeps
//! each hand's current soft-ace bit and whether its original two-card deal was a natural. Render
//! paths accept only the observation, so the dealer's hidden hand is never exposed.

use std::any;
use std::cmp::Ordering;
use std::time::Duration;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput, ResetOptions,
    ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{
    DiscreteAction, Observation, impl_classic_config, impl_classic_parameterized,
};

/// Registration ID for the native replacement-deck Blackjack environment.
pub const BLACKJACK_ID: &str = "rs/toy_text/blackjack";
/// Maximum number of steps advertised for a Blackjack episode.
pub const BLACKJACK_MAX_EPISODE_STEPS: u64 = 100;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("natural", ParamKind::Bool, 0.0, (0.0, 1.0))
        .with_doc("pay 1.5 for a natural blackjack win"),
    ParamField::new("sab", ParamKind::Bool, 0.0, (0.0, 1.0))
        .with_doc("use Sutton and Barto natural-blackjack rules"),
];

/// Blackjack's rule switches. Both are dynamic; `sab` takes precedence over `natural`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlackjackParams {
    /// Pays 1.5 for a natural win unless Sutton and Barto rules are enabled.
    pub natural: bool,
    /// Applies Sutton and Barto natural-blackjack payout precedence.
    pub sab: bool,
}

/// Parameter schema for Blackjack's `natural` and `sab` rule switches.
pub const BLACKJACK_PARAM_SCHEMA: ParamSchema = ParamSchema::new(PARAM_FIELDS);

impl EnvParams for BlackjackParams {
    fn schema() -> ParamSchema {
        BLACKJACK_PARAM_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            if self.natural { 1.0 } else { 0.0 },
            if self.sab { 1.0 } else { 0.0 },
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        let [natural, sab] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "Blackjack parameters need 2 values, got {}",
                values.len()
            )));
        };
        Ok(Self {
            natural: *natural != 0.0,
            sab: *sab != 0.0,
        })
    }
}

/// Full transition state for a deal. `player_sum` and `dealer_sum` are ace-adjusted totals;
/// each usable-ace flag records whether one ace currently counts as 11. `*_natural` records the
/// original two-card deal and is used only when the player sticks. `dealer_upcard` is public;
/// the rest of the dealer total represents the hidden card and is never rendered or observed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlackjackState {
    /// Ace-adjusted player total, including any usable ace as 11.
    pub player_sum: u8,
    /// Whether one player ace currently counts as 11.
    pub player_usable_ace: bool,
    /// Whether the player's original two-card deal was a natural.
    pub player_natural: bool,
    /// Ace-adjusted dealer total, including any usable ace as 11.
    pub dealer_sum: u8,
    /// Whether one dealer ace currently counts as 11.
    pub dealer_usable_ace: bool,
    /// Whether the dealer's original two-card deal was a natural.
    pub dealer_natural: bool,
    /// Public dealer card, represented as a value from 1 through 10.
    pub dealer_upcard: u8,
}

impl BlackjackState {
    /// Creates a transition state from player and dealer hand details.
    #[must_use]
    pub const fn new(
        player_sum: u8,
        player_usable_ace: bool,
        player_natural: bool,
        dealer_sum: u8,
        dealer_usable_ace: bool,
        dealer_natural: bool,
        dealer_upcard: u8,
    ) -> Self {
        Self {
            player_sum,
            player_usable_ace,
            player_natural,
            dealer_sum,
            dealer_usable_ace,
            dealer_natural,
            dealer_upcard,
        }
    }

    /// Encodes the public `[player_sum, dealer_upcard, usable_ace]` observation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// rank-1 shape, which always equals the value count, so this does not fail in
    /// practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        classic_control::observation([
            f64::from(self.player_sum),
            f64::from(self.dealer_upcard),
            if self.player_usable_ace { 1.0 } else { 0.0 },
        ])
    }
}

impl ClassicState for BlackjackState {
    type Params = BlackjackParams;
    const ENV_NAME: &'static str = "Blackjack";
    const FIELD_NAMES: &'static [&'static str] = &[
        "player_sum",
        "player_usable_ace",
        "player_natural",
        "dealer_sum",
        "dealer_usable_ace",
        "dealer_natural",
        "dealer_upcard",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [
            player_sum,
            player_usable_ace,
            player_natural,
            dealer_sum,
            dealer_usable_ace,
            dealer_natural,
            dealer_upcard,
        ] = values
        else {
            return None;
        };
        Some(Self::new(
            integer(*player_sum)?,
            boolean(*player_usable_ace)?,
            boolean(*player_natural)?,
            integer(*dealer_sum)?,
            boolean(*dealer_usable_ace)?,
            boolean(*dealer_natural)?,
            integer(*dealer_upcard)?,
        ))
    }

    fn validate(&self, _params: &BlackjackParams) -> GymnasiumResult<()> {
        let player_ok = (4..=21).contains(&self.player_sum)
            && realizable_two_card_hand(
                self.player_sum,
                self.player_usable_ace,
                self.player_natural,
                None,
            );
        let dealer_ok = (2..=21).contains(&self.dealer_sum)
            && (1..=10).contains(&self.dealer_upcard)
            && realizable_two_card_hand(
                self.dealer_sum,
                self.dealer_usable_ace,
                self.dealer_natural,
                Some(self.dealer_upcard),
            );
        if player_ok && dealer_ok {
            Ok(())
        } else {
            Err(GymnasiumError::InvalidConfigError(
                "Blackjack initial_state must describe realizable two-card player and dealer hands; fields are [player_sum, player_usable_ace, player_natural, dealer_sum, dealer_usable_ace, dealer_natural, dealer_upcard]".to_string(),
            ))
        }
    }
}

#[must_use]
fn integer(value: f64) -> Option<u8> {
    (value.is_finite() && value.fract() == 0.0 && (0.0..=255.0).contains(&value))
        .then_some(value as u8)
}

#[must_use]
fn boolean(value: f64) -> Option<bool> {
    if value == 0.0 {
        Some(false)
    } else if value == 1.0 {
        Some(true)
    } else {
        None
    }
}

/// A two-card deal scored as [`BlackjackState`] records each hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DealtHand {
    /// Ace-adjusted total.
    sum: u8,
    /// Whether one ace counts as 11.
    usable_ace: bool,
    /// Whether the deal is an ace and a ten-card.
    natural: bool,
}

#[must_use]
fn effective_hand(cards: [u8; 2]) -> DealtHand {
    let raw = cards[0] + cards[1];
    let ace = cards.contains(&1);
    let usable_ace = ace && raw + 10 <= 21;
    DealtHand {
        sum: raw + if usable_ace { 10 } else { 0 },
        usable_ace,
        natural: ace && cards.contains(&10),
    }
}

#[must_use]
fn realizable_two_card_hand(sum: u8, usable: bool, natural: bool, upcard: Option<u8>) -> bool {
    (1..=10).any(|first| {
        if upcard.is_some_and(|up| up != first) {
            return false;
        }
        (1..=10).any(|second| {
            effective_hand([first, second])
                == DealtHand {
                    sum,
                    usable_ace: usable,
                    natural,
                }
        })
    })
}

/// Configuration for a native Blackjack environment.
#[derive(Clone, Debug, Default)]
pub struct BlackjackConfig {
    /// Optional seed for reproducible card draws.
    pub seed: Option<u64>,
    /// Rendering mode selected for the environment.
    pub render_mode: RenderMode,
    /// Optional realizable deal used on ordinary resets.
    pub initial_state: Option<BlackjackState>,
    /// Dynamic payout rules for natural blackjacks.
    pub params: BlackjackParams,
}

impl BlackjackConfig {
    /// Sets both dynamic Blackjack payout rules.
    #[must_use]
    pub fn with_params(mut self, params: BlackjackParams) -> Self {
        self.params = params;
        self
    }

    /// Enables or disables the 1.5 payout for a natural player win.
    #[must_use]
    pub fn with_natural(mut self, enabled: bool) -> Self {
        self.params.natural = enabled;
        self
    }

    /// Enables or disables Sutton and Barto natural-blackjack rules.
    #[must_use]
    pub fn with_sab(mut self, enabled: bool) -> Self {
        self.params.sab = enabled;
        self
    }
}

impl_classic_config!(BlackjackConfig, BlackjackState, BlackjackParams);

/// Native Blackjack environment with stick and hit actions.
#[derive(Debug)]
pub struct BlackjackEnv {
    cfg: BlackjackConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<BlackjackState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl BlackjackEnv {
    /// Returns the current full transition state, if the environment was reset.
    #[must_use]
    pub const fn state(&self) -> Option<BlackjackState> {
        self.state
    }

    /// Build a one-element action tensor: `0` sticks and `1` requests a hit.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// one-element shape, which cannot happen for a single value. The value is not
    /// range-checked here; [`Env::step`] rejects an out-of-range action.
    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        classic_control::discrete_action(action)
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(BLACKJACK_ID, any::type_name::<Self>())?
            .with_max_episode_steps(BLACKJACK_MAX_EPISODE_STEPS)?
            // The turn-based presentation pace of the other card and grid rows: 4 decisions/s.
            .with_decision_interval(Duration::from_millis(250))?
            .with_reward_range(Some(-1.0), Some(1.5))
            .map(classic_control::finish_spec)
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<BlackjackState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned.or(self.cfg.initial_state) {
            Some(state) => {
                state.validate(&self.cfg.params)?;
                state
            }
            None => <Self as LaneDynamics>::sample_state(&self.cfg.params, &mut self.rng),
        };
        self.state = Some(state);
        self.ended = false;
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    #[must_use]
    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "Blackjack player={} dealer_upcard={} usable_ace={}",
                state.player_sum,
                state.dealer_upcard,
                u8::from(state.player_usable_ace)
            ),
            None => classic_control::needs_reset_text("Blackjack"),
        }
    }
}

impl Env for BlackjackEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = BlackjackConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            state.validate(&cfg.params)?;
        }
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![3],
                vec![(0.0, 32.0), (1.0, 10.0), (0.0, 1.0)],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action =
            classic_control::extract_discrete_action(&self.action_space, &action, "Blackjack")?;
        let state = self
            .state
            .ok_or_else(|| classic_control::step_before_reset("Blackjack"))?;
        // A finished episode absorbs: the terminal state is held and pays nothing.
        if self.ended {
            return Ok(StepReturn {
                observation: state.observation()?,
                reward: 0.0,
                terminated: true,
                truncated: false,
                info: Info::new(),
            });
        }
        let step = <Self as LaneDynamics>::step_lane(
            &self.cfg.params,
            state,
            &mut (),
            &[action],
            &mut self.rng,
        )?;
        self.state = Some(step.state);
        self.ended = step.terminated;
        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        use gymnasium_core::ParamWritePolicy;

        let request = options.native_scalar_reset()?;
        let mut params = self.cfg.params;
        if let Some(map) = request.params {
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
        }
        self.validate_reset_candidate(&params, request.initial_state.as_deref())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let candidate = contract::decode_reset_request::<Self, BlackjackState>(self, &options)?;
        let (pinned, tag) = candidate.commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        use crate::classic_control::RenderSize;
        classic_control::render_frame(
            &self.cfg.render_mode,
            "Blackjack",
            RenderSize::Fixed {
                width: 600,
                height: 500,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| classic_control::scene_before_reset("Blackjack"))?;
                scene_from_observation(&observation_values(state), None).ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "Blackjack scene could not be built".to_string(),
                    )
                })
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(4)
    }
}

#[must_use]
fn observation_values(state: BlackjackState) -> [f32; 3] {
    [
        f32::from(state.player_sum),
        f32::from(state.dealer_upcard),
        if state.player_usable_ace { 1.0 } else { 0.0 },
    ]
}

impl_classic_parameterized! {
    BlackjackEnv, BlackjackState, BlackjackParams
}

impl LaneDynamics for BlackjackEnv {
    type Params = BlackjackParams;
    type State = BlackjackState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "Blackjack";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[3];
    const OBSERVATION_LEN: usize = 3;
    const LANE_STEP_NS: u64 = 25;

    fn validate_construction(params: &Self::Params) -> GymnasiumResult<()> {
        params.validate()
    }

    fn admit_action(_params: &Self::Params, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("Blackjack", 2, action)
    }

    fn sample_state(_params: &Self::Params, rng: &mut StdRng) -> Self::State {
        // Match upstream's draw order: dealer hand, then player hand. Each card is an
        // independent replacement draw from values 1..9 plus four face-card tens.
        let dealer_cards = [draw_card(rng), draw_card(rng)];
        let player_cards = [draw_card(rng), draw_card(rng)];
        state_from_cards(player_cards, dealer_cards)
    }

    fn step_lane(
        params: &Self::Params,
        mut state: Self::State,
        _memory: &mut Self::Memory,
        action: &[usize],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Self::State>> {
        Self::admit_action(params, action)?;
        if action[0] == 1 {
            state.player_natural = false;
            let card = draw_card(rng);
            add_card(&mut state.player_sum, &mut state.player_usable_ace, card);
            let terminated = state.player_sum > 21;
            return Ok(LaneStep {
                state,
                reward: if terminated { -1.0 } else { 0.0 },
                terminated,
            });
        }

        while state.dealer_sum < 17 {
            let card = draw_card(rng);
            add_card(&mut state.dealer_sum, &mut state.dealer_usable_ace, card);
        }
        let player_score = if state.player_sum > 21 {
            0
        } else {
            state.player_sum
        };
        let dealer_score = if state.dealer_sum > 21 {
            0
        } else {
            state.dealer_sum
        };
        let mut reward = match player_score.cmp(&dealer_score) {
            Ordering::Less => -1.0,
            Ordering::Equal => 0.0,
            Ordering::Greater => 1.0,
        };
        if params.sab && state.player_natural && !state.dealer_natural {
            reward = 1.0;
        } else if !params.sab && params.natural && state.player_natural && reward == 1.0 {
            reward = 1.5;
        }
        Ok(LaneStep {
            state,
            reward,
            terminated: true,
        })
    }

    fn write_observation(_params: &Self::Params, state: &Self::State, out: &mut [f32]) {
        out[0] = f32::from(state.player_sum);
        out[1] = f32::from(state.dealer_upcard);
        out[2] = if state.player_usable_ace { 1.0 } else { 0.0 };
    }

    fn frame_rate(_params: &Self::Params) -> u32 {
        4
    }

    fn scene(_params: &Self::Params, state: &Self::State) -> Scene {
        draw_scene(observation_values(*state))
    }
}

fn draw_card(rng: &mut StdRng) -> u8 {
    use rand::RngExt;

    let card = rng.random_range(1..=13);
    card.min(10)
}

#[must_use]
fn state_from_cards(player: [u8; 2], dealer: [u8; 2]) -> BlackjackState {
    let player_hand = effective_hand(player);
    let dealer_hand = effective_hand(dealer);
    BlackjackState {
        player_sum: player_hand.sum,
        player_usable_ace: player_hand.usable_ace,
        player_natural: player_hand.natural,
        dealer_sum: dealer_hand.sum,
        dealer_usable_ace: dealer_hand.usable_ace,
        dealer_natural: dealer_hand.natural,
        dealer_upcard: dealer[0],
    }
}

fn add_card(sum: &mut u8, usable_ace: &mut bool, card: u8) {
    if card == 1 && *sum + 11 <= 21 {
        *sum += 11;
        *usable_ace = true;
    } else {
        *sum += card;
        if *usable_ace && *sum > 21 {
            *sum -= 10;
            *usable_ace = false;
        }
    }
}

/// Stateless, observation-only Blackjack scene. Dealer's hidden total is unavailable here by
/// design. `params` is accepted for parity with parameter-aware environment scene functions; this
/// task has no visual parameters.
#[must_use]
pub(crate) fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    let [player_sum, dealer_upcard, usable_ace] = <[f32; 3]>::try_from(obs).ok()?;
    if params.is_some_and(|values| BlackjackParams::from_values_checked(values).is_err())
        || !player_sum.is_finite()
        || !dealer_upcard.is_finite()
        || !usable_ace.is_finite()
        || !(0.0..=32.0).contains(&player_sum)
        || player_sum.fract() != 0.0
        || !(1.0..=10.0).contains(&dealer_upcard)
        || dealer_upcard.fract() != 0.0
        || !(usable_ace == 0.0 || usable_ace == 1.0)
    {
        return None;
    }
    Some(draw_scene([player_sum, dealer_upcard, usable_ace]))
}

/// Draw the scene of an observation `scene_from_observation` accepts; a live state's
/// observation always qualifies.
#[must_use]
fn draw_scene([player_sum, dealer_upcard, usable_ace]: [f32; 3]) -> Scene {
    let green = [7, 99, 36, 255];
    let white = [255, 255, 255, 255];
    let red = [190, 45, 45, 255];
    let mut primitives = vec![
        Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color: green,
        },
        // Public dealer card face and a card back; no hidden value is drawn.
        Primitive::Rect {
            x: -0.28,
            y: 0.38,
            width: 0.34,
            height: 0.52,
            color: white,
        },
        Primitive::Rect {
            x: 0.25,
            y: 0.38,
            width: 0.34,
            height: 0.52,
            color: red,
        },
        // Player hand is represented by a public total and usable-ace indicator as bars.
        Primitive::Rect {
            x: 0.0,
            y: -0.48,
            width: (player_sum / 32.0).max(0.03) * 1.2,
            height: 0.12,
            color: white,
        },
    ];
    let pip_count = (dealer_upcard as u8).min(10);
    primitives.push(Primitive::Circle {
        // This status belongs to the player hand; keep it below the player's total bar.
        x: 0.0,
        y: -0.76,
        radius: 0.07,
        color: if usable_ace > 0.5 {
            red
        } else {
            [20, 20, 20, 255]
        },
    });
    for pip in 0..pip_count {
        primitives.push(Primitive::Circle {
            x: -0.42 + f32::from(pip % 5) * 0.07,
            y: 0.28 - f32::from(pip / 5) * 0.18,
            radius: 0.025,
            color: [20, 20, 20, 255],
        });
    }
    Scene {
        primitives,
        aspect_ratio: 1.2,
    }
}

/// Registers [`BlackjackEnv`] under [`BLACKJACK_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`BlackjackEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<BlackjackEnv>(BlackjackEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn hand_state(
        player_sum: u8,
        player_usable_ace: bool,
        player_natural: bool,
        dealer_sum: u8,
        dealer_usable_ace: bool,
        dealer_natural: bool,
        dealer_upcard: u8,
    ) -> BlackjackState {
        BlackjackState::new(
            player_sum,
            player_usable_ace,
            player_natural,
            dealer_sum,
            dealer_usable_ace,
            dealer_natural,
            dealer_upcard,
        )
    }

    fn env(state: BlackjackState, params: BlackjackParams, seed: u64) -> BlackjackEnv {
        BlackjackEnv::new(
            BlackjackConfig::default()
                .with_seed(seed)
                .with_initial_state(state)
                .with_params(params),
        )
        .unwrap()
    }

    #[test]
    fn hit_can_bust_and_returns_the_losing_reward() {
        let state = hand_state(12, false, false, 17, false, false, 10);
        let seed = (0..1000)
            .find(|seed| {
                let mut rng = StdRng::seed_from_u64(*seed);
                draw_card(&mut rng) >= 10
            })
            .expect("find a seed drawing a ten-valued card");
        let mut env = env(state, BlackjackParams::default(), seed);
        env.reset().unwrap();
        let step = env.step(BlackjackEnv::action(1).unwrap()).unwrap();
        assert!(step.terminated);
        assert_eq!(step.reward, -1.0);
        assert!(step.observation[0] > 21.0);
    }

    #[test]
    fn stick_stands_dealer_on_seventeen_and_compares_scores() {
        let state = hand_state(20, false, false, 17, false, false, 10);
        let mut env = env(state, BlackjackParams::default(), 1);
        env.reset().unwrap();
        let step = env.step(BlackjackEnv::action(0).unwrap()).unwrap();
        assert!(step.terminated);
        assert_eq!(step.reward, 1.0);
        assert_eq!(env.state().unwrap().dealer_sum, 17);
    }

    #[test]
    fn natural_and_sutton_barto_payouts_follow_precedence() {
        let natural = hand_state(21, true, true, 20, false, false, 10);
        let mut casino = env(
            natural,
            BlackjackParams {
                natural: true,
                sab: false,
            },
            2,
        );
        casino.reset().unwrap();
        assert_eq!(
            casino
                .step(BlackjackEnv::action(0).unwrap())
                .unwrap()
                .reward,
            1.5
        );

        let mut sab = env(
            natural,
            BlackjackParams {
                natural: true,
                sab: true,
            },
            2,
        );
        sab.reset().unwrap();
        assert_eq!(
            sab.step(BlackjackEnv::action(0).unwrap()).unwrap().reward,
            1.0
        );
    }

    #[test]
    fn usable_ace_is_demoted_when_it_would_bust() {
        let (mut total, mut usable) = (21, true);
        add_card(&mut total, &mut usable, 5);
        assert_eq!(total, 16);
        assert!(!usable);
    }

    #[test]
    fn seeded_resets_and_transitions_replay() {
        let mut left = BlackjackEnv::new(BlackjackConfig::default().with_seed(73)).unwrap();
        let mut right = BlackjackEnv::new(BlackjackConfig::default().with_seed(73)).unwrap();
        assert_eq!(
            left.reset().unwrap().observation,
            right.reset().unwrap().observation
        );
        for action in [1, 1, 0] {
            let left_step = left.step(BlackjackEnv::action(action).unwrap()).unwrap();
            let right_step = right.step(BlackjackEnv::action(action).unwrap()).unwrap();
            assert_eq!(left_step.observation, right_step.observation);
            assert_eq!(left_step.reward, right_step.reward);
            assert_eq!(left_step.terminated, right_step.terminated);
        }
    }

    #[test]
    fn invalid_reset_is_atomic_for_state_and_rng() {
        let initial = BlackjackConfig::default().with_seed(19);
        let mut actual = BlackjackEnv::new(initial.clone()).unwrap();
        let mut control = BlackjackEnv::new(initial).unwrap();
        let first = actual.reset().unwrap();
        assert_eq!(first.observation, control.reset().unwrap().observation);
        let state_before = actual.state();

        let invalid = hand_state(32, false, false, 17, false, false, 10);
        assert!(
            actual
                .reset_with(ResetOptions::new().with_seed(999).with_initial_state([
                    f64::from(invalid.player_sum),
                    0.0,
                    0.0,
                    f64::from(invalid.dealer_sum),
                    0.0,
                    0.0,
                    f64::from(invalid.dealer_upcard),
                ]),)
                .is_err()
        );
        assert_eq!(actual.state(), state_before);
        assert_eq!(
            actual.reset().unwrap().observation,
            control.reset().unwrap().observation
        );
    }

    #[test]
    fn pinned_initial_state_rejects_inconsistent_natural_flags() {
        let invalid = hand_state(20, false, true, 17, false, false, 10);
        assert!(BlackjackEnv::new(BlackjackConfig::default().with_initial_state(invalid)).is_err());
    }

    #[test]
    fn rendering_does_not_reveal_the_dealers_hidden_total() {
        let first = hand_state(20, false, false, 17, false, false, 10);
        let second = hand_state(20, false, false, 20, false, false, 10);
        let mut left = BlackjackEnv::new(
            BlackjackConfig::default()
                .with_render_mode(RenderMode::Text)
                .with_initial_state(first),
        )
        .unwrap();
        let mut right = BlackjackEnv::new(
            BlackjackConfig::default()
                .with_render_mode(RenderMode::Text)
                .with_initial_state(second),
        )
        .unwrap();
        left.reset().unwrap();
        right.reset().unwrap();
        assert_eq!(
            left.render().unwrap().as_text(),
            right.render().unwrap().as_text()
        );
        assert_eq!(
            scene_from_observation(&observation_values(first), None),
            scene_from_observation(&observation_values(second), None)
        );
    }

    #[test]
    fn scene_decoder_accepts_integral_box_observations_and_rejects_fractional_fields() {
        for player_sum in 0..=32 {
            for dealer_upcard in 1..=10 {
                for usable_ace in [0.0, 1.0] {
                    assert!(
                        scene_from_observation(
                            &[player_sum as f32, dealer_upcard as f32, usable_ace],
                            None,
                        )
                        .is_some(),
                        "rejected valid observation [{player_sum}, {dealer_upcard}, {usable_ace}]"
                    );
                }
            }
        }
        for invalid in [[20.5, 10.0, 1.0], [20.0, 10.5, 1.0], [20.0, 10.0, 0.75]] {
            assert!(
                scene_from_observation(&invalid, None).is_none(),
                "accepted malformed observation {invalid:?}"
            );
        }
        // Bust sums remain valid Box observations and still render without revealing hidden state.
        assert!(scene_from_observation(&[31.0, 10.0, 0.0], None).is_some());
    }
}
