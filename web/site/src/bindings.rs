//! The wasm-bindgen surface: flat values in and out of a [`Swarm`].

use wasm_bindgen::prelude::*;

use gymnasium::GymnasiumError;

use crate::{ENVIRONMENTS, Policy, Swarm, SweepAxis, pack_scene, schema_json};

fn js_error(error: &GymnasiumError) -> JsError {
    JsError::new(&error.to_string())
}

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Short names of the environments this build can construct, in page order.
#[wasm_bindgen(js_name = environmentIds)]
pub fn environment_ids() -> Vec<String> {
    ENVIRONMENTS
        .iter()
        .map(|(short, _)| (*short).to_owned())
        .collect()
}

/// JavaScript handle for a [`Swarm`].
#[wasm_bindgen(js_name = Swarm)]
pub struct WebSwarm {
    inner: Swarm,
    packed: Vec<f32>,
}

#[wasm_bindgen(js_class = Swarm)]
impl WebSwarm {
    #[wasm_bindgen(constructor)]
    pub fn new(env: &str, lanes: u32, seed: u32) -> Result<WebSwarm, JsError> {
        let inner = Swarm::new(env, lanes as usize, u64::from(seed)).map_err(|e| js_error(&e))?;
        Ok(Self {
            inner,
            packed: Vec::new(),
        })
    }

    /// Step every lane `repeat` times. `policy` is `"random"`, `"controller"` or `"manual"`; a
    /// manual step applies `action` to every lane.
    pub fn step(&mut self, policy: &str, action: &[f32], repeat: u32) -> Result<(), JsError> {
        let policy = match policy {
            "random" => Policy::Random,
            "controller" => Policy::Controller,
            "manual" => Policy::Manual(action.to_vec()),
            other => return Err(JsError::new(&format!("unknown policy {other:?}"))),
        };
        for _ in 0..repeat {
            self.inner.step(&policy).map_err(|e| js_error(&e))?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), JsError> {
        self.inner.reset().map_err(|e| js_error(&e))
    }

    /// The first `max_lanes` lanes' current frames, each packed by `pack_scene`, preceded by the
    /// number of lanes packed.
    pub fn scenes(&mut self, max_lanes: u32) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }

    /// [`WebSwarm::scenes`] written over the start of `out` when it is long enough, else into a
    /// new array, so a caller painting every frame can reuse its buffers. Returns the array
    /// written, which may run past the frames it holds.
    #[wasm_bindgen(js_name = scenesInto)]
    pub fn scenes_into(
        &mut self,
        max_lanes: u32,
        out: Option<js_sys::Float32Array>,
    ) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        let len = self.packed.len() as u32;
        match out {
            Some(out) if out.length() >= len => {
                out.subarray(0, len).copy_from(&self.packed);
                Ok(out)
            }
            _ => Ok(js_sys::Float32Array::from(self.packed.as_slice())),
        }
    }

    /// Aspect ratio (width / height) of lane 0's frame.
    #[wasm_bindgen(js_name = aspectRatio)]
    pub fn aspect_ratio(&mut self) -> Result<f32, JsError> {
        Ok(self.inner.scene(0).map_err(|e| js_error(&e))?.aspect_ratio)
    }

    pub fn observation(&self, lane: u32) -> Vec<f32> {
        self.inner
            .observation(lane as usize)
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    #[wasm_bindgen(js_name = episodeReturn)]
    pub fn episode_return(&self, lane: u32) -> f32 {
        self.inner.episode_return(lane as usize).unwrap_or(0.0)
    }

    /// `lane`'s last step as `[reward, terminated, truncated, episode step, action...]`, flags as
    /// 0 or 1; empty before its first step since construction or the last reset.
    #[wasm_bindgen(js_name = lastTransition)]
    pub fn last_transition(&self, lane: u32) -> Vec<f64> {
        let Some(last) = self.inner.last_transition(lane as usize) else {
            return Vec::new();
        };
        let mut out = vec![
            f64::from(last.reward),
            f64::from(u8::from(last.terminated)),
            f64::from(u8::from(last.truncated)),
            last.episode_step as f64,
        ];
        out.extend(last.action.iter().copied().map(f64::from));
        out
    }

    /// One byte per lane, for the first `max_lanes` lanes: 1 when [`Swarm::fresh`] holds.
    #[wasm_bindgen(js_name = freshLanes)]
    pub fn fresh_lanes(&self, max_lanes: u32) -> Vec<u8> {
        let lanes = self.inner.lanes().min(max_lanes as usize);
        (0..lanes)
            .map(|lane| u8::from(self.inner.fresh(lane).unwrap_or(true)))
            .collect()
    }

    #[wasm_bindgen(js_name = recentReturns)]
    pub fn recent_returns(&self) -> Vec<f32> {
        self.inner.recent_returns().collect()
    }

    /// Environment steps taken since construction or the last reset. `f64` keeps it exact in JS.
    #[wasm_bindgen(js_name = totalSteps)]
    pub fn total_steps(&self) -> f64 {
        self.inner.total_steps() as f64
    }

    pub fn episodes(&self) -> f64 {
        self.inner.episodes() as f64
    }

    pub fn lanes(&self) -> u32 {
        self.inner.lanes() as u32
    }

    #[wasm_bindgen(js_name = envId)]
    pub fn env_id(&self) -> String {
        self.inner.env_id().to_owned()
    }

    /// Declared real-time rate, or 0 when the environment declares none.
    #[wasm_bindgen(js_name = renderFps)]
    pub fn render_fps(&self) -> u32 {
        self.inner.render_fps().unwrap_or(0)
    }

    #[wasm_bindgen(js_name = discreteActions)]
    pub fn discrete_actions(&self) -> u32 {
        self.inner.discrete_actions() as u32
    }

    #[wasm_bindgen(js_name = actionBounds)]
    pub fn action_bounds(&self) -> Vec<f32> {
        self.inner.action_bounds()
    }

    #[wasm_bindgen(js_name = schemaJson)]
    pub fn schema_json(&self) -> String {
        schema_json(self.inner.schema())
    }

    /// See [`Swarm::set_param`]; returns the canonical name, so an alias is recorded once.
    #[wasm_bindgen(js_name = setParam)]
    pub fn set_param(&mut self, name: &str, value: f64) -> Result<String, JsError> {
        self.inner
            .set_param(name, value)
            .map(str::to_owned)
            .map_err(|e| js_error(&e))
    }

    /// See [`Swarm::randomize`]; `spread` is a finite number, clamped to `[0, 1]`, and `roll` a
    /// JavaScript integer below 2^53.
    pub fn randomize(&mut self, spread: f64, roll: f64) -> Result<(), JsError> {
        if !spread.is_finite() {
            return Err(JsError::new(&format!(
                "spread must be a finite number, got {spread}"
            )));
        }
        if !(roll.is_finite()
            && roll >= 0.0
            && roll.fract() == 0.0
            && roll < 9_007_199_254_740_992.0)
        {
            return Err(JsError::new(&format!(
                "roll must be a non-negative integer, got {roll}"
            )));
        }
        self.inner
            .randomize(spread, roll as u64)
            .map_err(|e| js_error(&e))
    }

    /// Lane 0's current value of `name`, or NaN when unknown.
    pub fn param(&self, name: &str) -> f64 {
        self.inner.param(0, name).unwrap_or(f64::NAN)
    }

    /// `lane`'s current value of `name`, or NaN when unknown.
    #[wasm_bindgen(js_name = laneParam)]
    pub fn lane_param(&self, lane: u32, name: &str) -> f64 {
        self.inner.param(lane as usize, name).unwrap_or(f64::NAN)
    }

    /// Grid the lanes `columns` cells wide over two parameters; see [`Swarm::sweep`]. Returns
    /// the row count.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep(
        &mut self,
        x: &str,
        x_low: f64,
        x_high: f64,
        y: &str,
        y_low: f64,
        y_high: f64,
        columns: u32,
    ) -> Result<u32, JsError> {
        let rows = self
            .inner
            .sweep(
                &SweepAxis {
                    name: x,
                    low: x_low,
                    high: x_high,
                },
                &SweepAxis {
                    name: y,
                    low: y_low,
                    high: y_high,
                },
                columns as usize,
            )
            .map_err(|e| js_error(&e))?;
        Ok(rows as u32)
    }

    /// Each lane's mean completed-episode return since the last reset or accepted parameter
    /// write, NaN before its first.
    #[wasm_bindgen(js_name = laneMeanReturns)]
    pub fn lane_mean_returns(&self) -> Vec<f32> {
        self.inner
            .lane_mean_returns()
            .map(|mean| mean.unwrap_or(f32::NAN))
            .collect()
    }

    /// Each lane's completed episodes since the last reset or accepted parameter write.
    #[wasm_bindgen(js_name = laneEpisodes)]
    pub fn lane_episodes(&self) -> Vec<u32> {
        self.inner.lane_episodes().collect()
    }

    /// One lane's current frame, packed like [`WebSwarm::scenes`] with a count of 1.
    #[wasm_bindgen(js_name = sceneOf)]
    pub fn scene_of(&mut self, lane: u32) -> Result<js_sys::Float32Array, JsError> {
        self.packed.clear();
        self.packed.push(1.0);
        let scene = self.inner.scene(lane as usize).map_err(|e| js_error(&e))?;
        pack_scene(&scene, &mut self.packed);
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }
}

impl WebSwarm {
    /// Pack the first `max_lanes` lanes' frames into `self.packed`, preceded by their count.
    fn pack_scenes(&mut self, max_lanes: u32) -> Result<(), JsError> {
        self.packed.clear();
        let lanes = self.inner.lanes().min(max_lanes as usize);
        self.packed.push(lanes as f32);
        for lane in 0..lanes {
            let scene = self.inner.scene(lane).map_err(|e| js_error(&e))?;
            pack_scene(&scene, &mut self.packed);
        }
        Ok(())
    }
}
