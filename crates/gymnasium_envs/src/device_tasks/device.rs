//! Host engine for flat device-task rows.

use gymnasium_core::{EnvParams, Info, InfoValue, Scene};
use rand::rngs::StdRng;

use super::{Device, DeviceRow, LaneAction, TERMINAL};
use crate::device_tasks;
use crate::task_env::{HostTask, HostTaskActions};
use crate::task_params::ResetState;

impl<T: DeviceRow> HostTask for Device<T> {
    type Params = T::Params;
    type State = T::State;
    type Actions = T::Actions;

    const ID: &'static str = T::ID;
    const NAME: &'static str = T::NAME;
    const OBSERVATION_SHAPE: &'static [usize] = T::OBSERVATION_SHAPE;
    const OBSERVATION_LEN: usize = T::OBSERVATION_LEN;
    const OBSERVATION_BOUNDS: (f32, f32) = T::OBSERVATION_BOUNDS;
    const MAX_EPISODE_STEPS: u64 = T::MAX_EPISODE_STEPS;
    const LANE_STEP_NS: u64 = T::LANE_STEP_NS;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = T::REWARD_RANGE;
    const FRAME_RATE: u32 = T::FRAME_RATE;
    const RENDER_SIZE: (usize, usize) = T::RENDER_SIZE;

    fn sample(_params: &T::Params, rng: &mut StdRng) -> T::State {
        use rand::RngExt;

        let key: u32 = rng.random();
        T::State::from_fields(&[f64::from(key)]).expect("every u32 is a key")
    }

    fn advance(
        params: &T::Params,
        state: &T::State,
        action: &[<T::Actions as HostTaskActions>::Elem],
        _rng: &mut StdRng,
    ) -> (T::State, f64) {
        let row = params.to_f32_values();
        let action: Vec<f32> = action.iter().map(|value| value.lane_value()).collect();
        let mut next = *state;
        let reward = T::advance(&row, state.as_ref(), &action, next.as_mut());
        (next, f64::from(reward))
    }

    fn terminated(_params: &T::Params, state: &T::State) -> bool {
        state.as_ref()[TERMINAL] > 0.5
    }

    fn write_observation(_params: &T::Params, state: &T::State, out: &mut [f32]) {
        T::observe(state.as_ref(), out);
    }

    fn info(_params: &T::Params, state: &T::State, info: &mut Info) {
        let values = state.as_ref();
        info.insert(
            "key",
            InfoValue::I64(i64::from(device_tasks::key_of(values))),
        );
        T::info(values, info);
    }

    fn text(_params: &T::Params, state: &T::State) -> String {
        T::text(state.as_ref())
    }

    fn scene_from_observation(params: &T::Params, observation: &[f32]) -> Option<Scene> {
        T::scene_from_observation(params, observation)
    }
}
