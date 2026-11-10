# gymnasium_rs

Rust-first [Gymnasium](https://gymnasium.farama.org) environment contracts,
native environments, Python adapters, datasets and terminal tools. Version 0.1
is **pre-release**.

## Workspace

| Package | Responsibility |
| --- | --- |
| [gymnasium](crates/gymnasium) | Public facade |
| [gymnasium_core](crates/gymnasium_core) | Environment, space, vector, wrapper, dataset and backend contracts |
| [gymnasium_envs](crates/gymnasium_envs) | Native environments and resident implementations |
| [gymnasium_sys](crates/gymnasium_sys) | Generated Python registration bindings |
| [gymnasium_tui](crates/gymnasium_tui) | Terminal widgets and optional runner |
| [gymnasium_cli](crates/gymnasium_cli) | gymnasium executable |
| [gymnasium_py](crates/gymnasium_py) | gymnasium_rs Python extension/package |

[web/](web/) holds the detached browser demo site (not a workspace member).

### Browser policy controls

The browser demo features 13 environments. Its JavaScript/WASM bridge supports
editable parametric heuristics for 21 of the 71 native environments (all but the
four continuous-control tasks below, DoubleCartPole, BallBeam, FurutaPendulum and
Quadrotor2D, the 26 Gymnasium MuJoCo-style and Control Suite tasks, the seven
board-game, block-tower, combinatorial and swarm tasks, the three arcade tasks and the ten
device tasks). In Lab, the nine curated environments offer
**RL policy**, **Heuristic**, **Random**, or **You**; the four Control Suite
cartpole tasks offer **Heuristic**, **Random**, or **You**. Automated cards and
Robustness omit **You**. The Lab and Robustness policy editors expose
heuristic settings and the RL network graph. Robustness-map physics parameters
remain separate from policy settings.

The network editor starts from a copy of the shipped trained network where an
RL actor is available; otherwise it starts from a deterministic, untrained
network. Drag graph weights and biases, or use keyboard controls and exact-number
inputs. Valid edits take effect immediately. These edits do not train a network
or guarantee better performance, and never change the immutable shipped
baseline. **Restore defaults** restores the selected policy's defaults. Policy
settings remain independent for each Lab or Robustness view and environment.

Policy changes and live edits clear completed return statistics; episodes
already in progress are excluded from later score aggregation. Versioned JSON
policy snapshots are limited to 64 KiB. Setup-sharing links include the full
policy settings and are limited to 24 KiB; export JSON for larger settings.

## Rust and Python

The workspace uses Rust edition 2024 and requires Rust 1.95 or newer. No toolchain
file pins a version, so local builds use your rustup default; run
`cargo +1.95.0 check --locked --workspace` as the local MSRV preflight before
pushing. CI's MSRV job remains the proof. The release dependency spelling is:

```toml
[dependencies]
gymnasium = "0.1"
```

Until publication, use this checkout as a path dependency and enable `envs` for
the native implementations. Start from the [Rust examples](crates/gymnasium/examples/),
the [registration tests](crates/gymnasium_core/tests/registration.rs) and the
[rollout API](crates/gymnasium_envs/src/rollout/mod.rs), which drives the core
[dataset recorders](crates/gymnasium_core/src/dataset/mod.rs).

Build the Python package from this checkout with Python >=3.10:

```bash
python3 -m pip install '.[test]'
```

```python
import gymnasium_rs

env = gymnasium_rs.make("rs/classic_control/cart_pole", render_mode="ansi")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
print(env.render())
env.close()

vec = gymnasium_rs.make_vec("rs/classic_control/point_mass", num_envs=2)
observations, infos = vec.reset(seed=42)
observations, rewards, terminated, truncated, infos = vec.step([[0.0, 0.0], [0.0, 0.0]])
vec.close()
```

Importing `gymnasium_rs` also registers every native ID with Gymnasium under a
folded name, so `gymnasium.make("rs/ClassicControlCartPole-v0")` works; there
Gymnasium owns the time limit. The package exports `make`, `make_vec`,
`available_env_ids`, `has_envs`/`HAS_ENVS` (whether the wheel bundles native
environments), `RustEnv`/`RustVectorEnv` (Gymnasium-compatible wrappers) and the
low-level `NativeEnv`/`NativeVectorEnv`.

Every native row follows the same episode conventions.
`tests/episode_conventions.rs` checks each registration's reward range, terminal
absorption and action admission; the family contract suites cover the rest:

- `terminated` marks a task's terminal state; `truncated` comes only from the
  registered time limit (`max_episode_steps`), which rows without one do not
  apply.
- A native task's terminal state absorbs: until the next reset, a step pays
  `0`, reports `terminated` again and returns the terminal observation. Rows
  with a Gymnasium or DeepMind Control reference (CartPole, MountainCar,
  MountainCarContinuous, Acrobot, Pendulum, the articulated `rs/physics` rows,
  `rs/control_suite`) reproduce the reference instead; Gymnasium leaves steps
  after termination undefined, and CartPole, for example, keeps integrating
  and pays `0`.
- A step before the first reset, a discrete action outside `[0, n)` and a
  non-finite continuous action are refused without changing the episode.
  Finite continuous actions outside the box are clipped to it (see Known
  limits for which rows price the raw action in their costs).
- The spec's reward range bounds every in-space step of a live episode at the
  default parameters (absorbing steps pay `0`; a bound is `None` only where it
  is unbounded or the reference publishes none, as for the articulated rows).
  `decision_interval` is the simulated time per decision for physical rows and
  the presentation pace for turn-based ones; MountainCar and
  MountainCarContinuous declare none, as their references have no time step.
- Every row's start can be pinned through its reset fields (a configured
  initial state, or a one-shot `initial_state` reset option; see Parameters and
  wrappers). Masked rows publish `action_mask` in the info and the observation
  tail, and device tasks publish their episode `key`.

The native catalog includes the original CartPole, MountainCar, Acrobot,
Pendulum, MountainCarContinuous, PointMass and Flappy tasks, plus the following
native tasks. Shapes below are exact; `Discrete(n)` actions are one-element
integer tensors and `Box(shape)` values are `f32` tensors.

Rust consumers matching `NativeEnvKind` exhaustively must handle the new
discrete variants. `NativeEnvDescriptor` supports discovery across both action
families.

| ID | Action | Observation | Time limit |
| --- | --- | --- | ---: |
| `rs/toy_text/frozen_lake` | `Discrete(4)`: left, down, right, up | `Box([16])`, row-major one-hot tile | 100 |
| `rs/toy_text/cliff_walking` | `Discrete(4)`: up, right, down, left | `Box([1])`, row-major tile index | 200 |
| `rs/toy_text/taxi` | `Discrete(6)`: south, north, east, west, pickup, drop-off | `Box([4])`, row, column, passenger location (`4` = aboard), destination | 200 |
| `rs/toy_text/blackjack` | `Discrete(2)`: stick, hit | `Box([3])`, player sum, dealer upcard, usable ace | 100 |
| `rs/toy_text/grid_world` | `Discrete(4)`: up, right, down, left | `Box([5, 5, 5])`, wall, hazard, goal, start, agent planes | 100 |
| `rs/classic_control/cart_pole_swing_up` | `Box([1])`, `[-1, 1]` | `Box([5])`, `[x, ẋ, cos θ, sin θ, θ̇]` | 500 |
| `rs/classic_control/double_cart_pole` | `Box([1])`, `[-1, 1]` cart force | `Box([8])`, `[x, ẋ, cos θ₁, sin θ₁, cos θ₂, sin θ₂, θ̇₁, θ̇₂]` | 500 |
| `rs/classic_control/ball_beam` | `Box([1])`, `[-1, 1]` pivot torque | `Box([5])`, `[r, ṙ, α, α̇, target]` | 500 |
| `rs/classic_control/furuta_pendulum` | `Box([1])`, `[-1, 1]` motor voltage | `Box([6])`, `[cos θ, sin θ, cos α, sin α, θ̇, α̇]` | 500 |
| `rs/classic_control/quadrotor_2d` | `Box([2])`, `[left, right]` rotor commands in `[-1, 1]²` | `Box([9])`, `[x, z, ẋ, ż, cos φ, sin φ, φ̇, target x, target z]` | 500 |
| `rs/board_games/four_in_a_row` | `Discrete(7)`: drop into column | `Box([91])`, agent and opponent planes (42 each), action mask (7) | 50 |
| `rs/board_games/reversi` | `Discrete(65)`: place at `8 row + column`, `64` passes | `Box([193])`, agent and opponent planes (64 each), action mask (65) | 100 |
| `rs/board_games/block_tower` | `Discrete(108)`: pull the block in slot `3 level + slot` | `Box([505])`, blocks with grades, long offsets, load shares (108 each), level offsets, stability margins (36 each), outcome, action mask (108) | 54 |
| `rs/combinatorial/tsp` | `Discrete(20)`: next city | `Box([100])`, city x, city y, visit order, current city (20 each), action mask (20) | 20 |
| `rs/combinatorial/knapsack` | `Discrete(30)`: pack item | `Box([122])`, weights, values, packed flags (30 each), remaining fraction, capacity / 30, action mask (30) | 30 |
| `rs/swarm/flocking` | `Box([64, 2])`, per-agent acceleration in `[-1, 1]²` | `Box([64, 34])`, per agent: position, velocity, 6 nearest sensed neighbours | 500 |
| `rs/swarm/target_tracking` | `Box([16, 2])`, per-tracker acceleration in `[-1, 1]²` | `Box([16, 36])`, per tracker: position, velocity, 4 nearest targets, 4 nearest trackers | 500 |
| `rs/arcade/volleyball` | `Discrete(6)`: no-op, forward, forward + jump, jump, backward + jump, backward | `Box([12])`, unbounded: agent, ball and opponent `[x, y, vx, vy]` / 10, agent's frame | 3000 |
| `rs/arcade/air_hockey` | `Box([2])`, mallet target velocity in `[-1, 1]²` (unit disc) | `Box([15])`, mallet, puck, opponent `[x, 2y, vx, vy]` (scaled), possession clock, both scores | 3600 |
| `rs/arcade/paddle_ball` | `Discrete(3)`: hold, up, down | `Box([11])`, ball `[x, y, vx, vy]`, both paddles `[y, vy]` (scaled), serve hold, both scores | 10000 |
| `rs/maze/beacon` | `Discrete(3)`: forward, turn left, turn right | `Box([3, 32, 32])` in `[0, 1]`, first-person raycast RGB view | 500 |
| `rs/maze/keys` | `Discrete(3)`: forward, turn left, turn right | `Box([3, 32, 32])` in `[0, 1]`, first-person raycast RGB view | 500 |
| `rs/maze/recall` | `Discrete(3)`: forward, turn left, turn right | `Box([3, 32, 32])` in `[0, 1]`, first-person raycast RGB view, cue bar for 8 steps | 500 |
| `rs/fields/fluid_herding` | `Box([4])`, jet motion and push in `[-1, 1]` | `Box([3, 32, 32])` in `[0, 1]`: tracers, target, jet | 300 |
| `rs/fields/wildfire` | `Discrete(5)`: stay, north, east, south, west | `Box([3, 32, 32])` in `[0, 1]`: fire, fuel, spent ground, crew | 400 |
| `rs/fields/pattern_sculpting` | `Box([3])`, brush motion and deposit in `[-1, 1]` | `Box([3, 32, 32])` in `[0, 1]`: activator, target, brush | 400 |
| `rs/fields/cell_garden` | `Discrete(6)`: stay, north, east, south, west, toggle | `Box([3, 32, 32])` in `[0, 1]`: garden and weed cells, garden ground, cursor | 600 |
| `rs/fields/echo_locate` | `Box([3])`, probe motion and ping in `[-1, 1]` | `Box([35])` in `[-1, 1]`: probe position, ping ready, 4 microphones × 8 readings | 400 |
| `rs/swarm/shepherd` | `Box([2])`, dog velocity in `[-1, 1]²` | `Box([103])` in `[-1, 1]`: dog position and velocity, pen, 48 sheep positions, penned fraction | 600 |
| `rs/meta/hidden_lander` | `Box([2])`, throttle and torque in `[-1, 1]` | `Box([7])` in `[-1, 1]`: pad offset, height, velocity, `sin`/`cos` tilt, spin | 500 |
| `rs/physics/lander`¹ | `Discrete(4)`: no-op, left torque, main throttle, right torque | `Box([9])`, `[x, height, vx, vy, sin angle, cos angle, angular velocity, left contact, right contact]` | 600 |
| `rs/physics/lander_continuous`¹ | `Box([2])`, `[throttle, torque]` in `[0, 1] × [-1, 1]` | `Box([9])`, `[x, height, vx, vy, sin angle, cos angle, angular velocity, left contact, right contact]` | 600 |
| `rs/physics/reacher`¹ | `Box([2])`, `[shoulder, elbow]` in `[-1, 1]²` | `Box([14])`, `[link1 x, y, angle, vx, vy, omega, link2 x, y, angle, vx, vy, omega, target x, y]` | 200 |
| `rs/physics/pusher`¹ | `Box([2])`, `[x force, y force]` in `[-1, 1]²` | `Box([10])`, `[pusher x, y, vx, vy, puck x, y, vx, vy, target x, y]` | 300 |
| `rs/physics/half_cheetah`¹ | `Box([6])`, thigh/shin/foot torques in `[-1, 1]⁶` | `Box([17])`, `qpos[1:]` then `qvel` | 1000 |
| `rs/physics/hopper`¹ | `Box([3])`, thigh/leg/foot torques in `[-1, 1]³` | `Box([11])`, `qpos[1:]` then clipped `qvel` | 1000 |
| `rs/physics/walker2d`¹ | `Box([6])`, two legs' thigh/leg/foot torques in `[-1, 1]⁶` | `Box([17])`, `qpos[1:]` then clipped `qvel` | 1000 |
| `rs/physics/ant`² | `Box([8])`, hip/ankle torques in `[-1, 1]⁸` | `Box([27])`, `qpos[2:]` then `qvel` | 1000 |
| `rs/physics/humanoid`² | `Box([17])`, joint torques in `[-0.4, 0.4]¹⁷` | `Box([45])`, `qpos[2:]` then `qvel` | 1000 |
| `rs/physics/humanoid_standup`² | `Box([17])`, joint torques in `[-0.4, 0.4]¹⁷` | `Box([45])`, `qpos[2:]` then `qvel` | 1000 |
| `rs/physics/inverted_pendulum`¹ | `Box([1])`, cart force in `[-3, 3]` | `Box([4])`, `qpos` then `qvel` | 1000 |
| `rs/physics/inverted_double_pendulum`¹ | `Box([1])`, cart force in `[-1, 1]` | `Box([11])`, `[x, sin q₁, sin q₂, cos q₁, cos q₂]`, clipped `qvel` (3), clipped constraint forces (3) | 1000 |
| `rs/physics/swimmer`¹ | `Box([2])`, two hinge torques in `[-1, 1]²` | `Box([8])`, `qpos[2:]` then `qvel` | 1000 |
| `rs/control_suite/cartpole_swingup` | `Box([1])`, `[-1, 1]` cart force | `Box([5])`, `[x, cos θ, sin θ, ẋ, θ̇]` | 1000 |
| `rs/control_suite/cartpole_swingup_sparse` | `Box([1])`, `[-1, 1]` cart force | `Box([5])`, `[x, cos θ, sin θ, ẋ, θ̇]` | 1000 |
| `rs/control_suite/cartpole_balance` | `Box([1])`, `[-1, 1]` cart force | `Box([5])`, `[x, cos θ, sin θ, ẋ, θ̇]` | 1000 |
| `rs/control_suite/cartpole_balance_sparse` | `Box([1])`, `[-1, 1]` cart force | `Box([5])`, `[x, cos θ, sin θ, ẋ, θ̇]` | 1000 |
| `rs/control_suite/pendulum_swingup`¹ | `Box([1])`, `[-1, 1]` torque | `Box([3])`, `orientation` (2), `velocity` | 1000 |
| `rs/control_suite/acrobot_swingup`¹ | `Box([1])`, `[-1, 1]` elbow torque | `Box([6])`, `orientations` (4), `velocity` (2) | 1000 |
| `rs/control_suite/acrobot_swingup_sparse`¹ | `Box([1])`, `[-1, 1]` elbow torque | `Box([6])`, `orientations` (4), `velocity` (2) | 1000 |
| `rs/control_suite/reacher_easy`¹ | `Box([2])`, `[-1, 1]²` | `Box([6])`, `position` (2), `to_target` (2), `velocity` (2) | 1000 |
| `rs/control_suite/reacher_hard`¹ | `Box([2])`, `[-1, 1]²` | `Box([6])`, `position` (2), `to_target` (2), `velocity` (2) | 1000 |
| `rs/control_suite/point_mass_easy`¹ | `Box([2])`, `[-1, 1]²` | `Box([4])`, `position` (2), `velocity` (2) | 1000 |
| `rs/control_suite/walker_stand`¹ | `Box([6])`, `[-1, 1]⁶` | `Box([24])`, `orientations` (14), `height`, `velocity` (9) | 1000 |
| `rs/control_suite/cheetah_run`¹ | `Box([6])`, `[-1, 1]⁶` | `Box([17])`, `position` (8) then `velocity` (9) | 1000 |
| `rs/control_suite/walker_walk`¹ | `Box([6])`, `[-1, 1]⁶` | `Box([24])`, `orientations` (14), `height`, `velocity` (9) | 1000 |
| `rs/control_suite/walker_run`¹ | `Box([6])`, `[-1, 1]⁶` | `Box([24])`, `orientations` (14), `height`, `velocity` (9) | 1000 |
| `rs/control_suite/finger_spin`¹ | `Box([2])`, proximal/distal torques in `[-1, 1]²` | `Box([9])`, `position` (4), `velocity` (3), `touch` (2) | 1000 |
| `rs/control_suite/swimmer_swimmer6`¹ | `Box([5])`, joint torques in `[-1, 1]⁵` | `Box([25])`, `joints` (5), `to_target` (2), `body_velocities` (18) | 1000 |
| `rs/control_suite/swimmer_swimmer15`¹ | `Box([14])`, joint torques in `[-1, 1]¹⁴` | `Box([61])`, `joints` (14), `to_target` (2), `body_velocities` (45) | 1000 |
| `rs/control_suite/cartpole_two_poles`¹ | `Box([1])`, `[-1, 1]` cart force | `Box([8])`, `position` (5), `velocity` (3) | 1000 |
| `rs/control_suite/cartpole_three_poles`¹ | `Box([1])`, `[-1, 1]` cart force | `Box([11])`, `position` (7), `velocity` (4) | 1000 |
| `rs/control_suite/hopper_stand`¹ | `Box([4])`, waist/hip/knee/ankle torques in `[-1, 1]⁴` | `Box([15])`, `position` (6), `velocity` (7), `touch` (2) | 1000 |
| `rs/control_suite/hopper_hop`¹ | `Box([4])`, waist/hip/knee/ankle torques in `[-1, 1]⁴` | `Box([15])`, `position` (6), `velocity` (7), `touch` (2) | 1000 |

¹ Rapier tasks require the optional `rapier` feature. The native toy tasks use
Rust `StdRng`: seeding makes runs reproducible within this implementation, but
does not promise Gymnasium seeded-draw or trajectory parity. Toy observations
are native `f32` Box encodings, even where upstream Gymnasium uses discrete or
structured spaces. The Lander, Reacher and Pusher tasks use custom Rapier 2D
dynamics with f64 solver state and f32 observations; no physics task claims
Box2D or MuJoCo numerical or trajectory parity. ² Ant, Humanoid and
HumanoidStandup also require the optional `rapier3d` feature (it implies
`rapier`), which adds the Rapier 3D solver.

The articulated tasks follow Gymnasium's MuJoCo `v4` definitions (HalfCheetah,
Hopper, Walker2d, Ant, Humanoid, HumanoidStandup, InvertedPendulum,
InvertedDoublePendulum, Swimmer) and the DeepMind Control Suite tasks (`cartpole-balance`,
`cartpole-balance_sparse`, `cartpole-swingup`, `cartpole-swingup_sparse`,
`pendulum-swingup`, `acrobot-swingup`, `acrobot-swingup_sparse`,
`reacher-easy`, `reacher-hard`, `point_mass-easy`, `cheetah-run`,
`walker-stand`, `walker-walk`, `walker-run`, `finger-spin`, `swimmer-swimmer6`,
`swimmer-swimmer15`, `cartpole-two_poles`, `cartpole-three_poles`,
`hopper-stand`, `hopper-hop`) for morphology,
action and observation layout, reward terms, health and termination rules,
reset noise, decision interval and episode length; their IDs carry no version
suffix. The four single-pole Cartpole tasks are analytic (f64 RK4, host batch,
default features; the slider's ±1.8 m ends are soft limits). The contact-free
MuJoCo models (InvertedPendulum, InvertedDoublePendulum, Swimmer and the
Control Suite pendulum, acrobot, reacher, point mass, swimmers and multi-pole
cart-poles) run on an analytic reduced-coordinate planar multibody solver with
MuJoCo's RK4 integrator, damping, armature, capsule, sphere and box inertia and
inertia-box fluid drag; its joint limits are soft critically damped springs
with each joint's `solreflimit` time constant rather than MuJoCo's constraint
solver, and InvertedDoublePendulum's constraint-force entries are those
springs' forces. The Control Suite swimmers integrate six 0.005 s RK4 substeps
per decision instead of the file's fifteen 0.002 s Euler steps. The
contact-rich tasks run on Rapier impulse joints transcribed from each task's
own MuJoCo XML (the Control Suite cheetah, walker, hopper and finger from the
suite's files, not Gymnasium's). Returns are comparable in kind, not value,
and there is no MuJoCo trajectory parity. Known differences: joint damping and
limits are solver-implicit and dry joint friction (`frictionloss`) is
regularized near zero rate; armature is approximated as extra inertia about
each hinge; a randomized Control Suite pose that would start inside the floor
is lifted clear of it (MuJoCo's soft contacts push it out instead), and the
suite cheetah's back-foot limit is cut from `-230` to `-176` degrees because
Rapier hinge limits stay within a half turn; Ant uses a body density of 100
instead of MuJoCo's 5 plus armature, which Rapier cannot stabilize; Ant
excludes contact forces from its observation, as Gymnasium's default does;
Humanoid observes `qpos[2:]` and `qvel` only (45 values) because `cinert`,
`cvel`, `qfrc_actuator` and `cfrc_ext` have no Rapier counterpart, and its
reward omits the contact cost; HumanoidStandup uses `humanoidstandup.xml`'s
lying model, observes the same 45 values and omits the impact cost; touch
sensors count ground (Hopper) or spinner (Finger) contacts only. Gymnasium
tasks emit their `v4` reward terms and positions in step info (InvertedPendulum
has none); Control Suite tasks never terminate. Both families price the action
as given in their control costs (Gymnasium's `data.ctrl`, the suite's
`physics.control()`) and actuate it clipped to the action space.

The four continuous-control tasks are host-only (no resident implementation)
and integrate fixed 0.02 s decisions with f64 Runge-Kutta substeps.
DoubleCartPole balances two uniform rods in series on a cart from near upright
(absolute angles; leaving the track or either pole passing `angle_threshold`
terminates). BallBeam tilts a beam between inelastic stops so a rolling solid
ball settles on a target drawn at reset; the ball leaving the beam terminates.
FurutaPendulum swings a rotary inverted pendulum up from hanging through a DC
motor whose back-EMF damps the arm (QUBE-Servo 2 masses, lengths and motor
constants by default); the arm passing
`arm_angle_limit` terminates. Quadrotor2D flies a planar two-rotor vehicle to a
target drawn at reset; action `0` is hover at the default thrust-to-weight ratio
of 2, and leaving the arena terminates. Rewards use the pre-step state and
effort (Quadrotor2D's is relative to the zero action); per-step rewards lie in `[-0.01, 1]` (BallBeam, Quadrotor2D),
`[-0.06, 1]` (FurutaPendulum) and above 0.8 while DoubleCartPole stays inside its
default thresholds, so surviving is rewarded; a step taken after termination
absorbs (it pays 0 and holds the terminal state until reset). BallBeam's beam inertia stands for the beam and the
ball's spin (Hauser's `J + J_b`); FurutaPendulum and Quadrotor2D add RK4
substeps for parameter sets stiff enough to need them. None of them claims
trajectory parity with another implementation.

The board-game, block-tower, combinatorial and swarm tasks are native designs
with no upstream counterpart or trajectory-parity claim; all seven have host
batches and default features. The five discrete ones mask their actions: the last `n`
observation values are the action mask (`1` legal), repeated as
`info["action_mask"]` (a `0`/`1` list, Gymnasium's `int8` convention) on every
scalar reset and step, and a step terminates when it leaves the mask empty. A
masked action inside the action space is not an error: it forfeits (the state
stays, the step pays the row's forfeit reward and terminates, and
`info["illegal_action"]` is `true`); steps after the end pay `0`. FourInARow
(6 x 7, gravity) and Reversi (8 x 8) play against a built-in opponent inside the
step, so every observation has the agent to move: `opponent_depth` plies of
alpha-beta negamax on the rows' bitboards (`0` is uniformly random), uniform
tie-breaking, `opponent_noise` random moves and `agent_first_probability` set
the curriculum; a win pays `1`, a loss `-1`, a draw `0`. BlockTower is a
tumbling block tower of 54 blocks in 18 crosswise levels of three: a move pulls a
block from below the highest complete level and restacks it on top (centre,
then left, then right; capped at 36 levels). After the pull and again after the
placement, every interface must carry the centre of mass of everything above it
inside the convex hull of its contact patches, or the tower topples; the
signed distance to that hull is the published stability margin. Blocks have
four thickness grades and each level's thickest grip the levels above:
pulling one of these load-bearing blocks drags the tower above along the pull by
up to `extraction_drag` widths (scaled by the load it carries), loose blocks
slide out freely (the grades govern this drag only; every present block is a
contact for the statics), and each placement lands off by up to `placement_noise` widths. State is
`u128` occupancy and grade bitboards plus `i8` offsets in 1/64 widths. Solo
(default) pays `1` per standing move and `0` for a topple; with `versus`, a
built-in opponent moves after the agent inside the step (the move whose
worst-case drag keeps the largest margin, or a random one with probability
`opponent_noise`), and the step pays `-1` when the agent topples the tower and
`1` when the opponent does. Info reports `height` and `min_margin`. Tsp (20 cities in the
unit square) and Knapsack (30 items, `capacity` 7.5) draw a fresh `f32` instance
at every reset, or pin one through `initial_state`; Tsp pays minus each leg (the
last step also closes the tour, so the return is minus its length) and a forfeit
`illegal_penalty` per leg left, Knapsack pays each packed item's value and ends
when nothing fits; their info reports the nearest-neighbour tour and greedy
packing as baselines. The swarm tasks control `N` point-mass agents at once:
`Box([N, 2])` commands, a `Box([N, K])` observation whose row `i` is agent `i`'s
egocentric view (so one policy can be shared across rows), the agents' mean
reward, and `info["agent_rewards"]` in agent order beside swarm metrics.
Flocking rewards each agent's velocity alignment with its sensed neighbours on a
periodic square and penalizes isolation, crowding within `collision_distance`
and effort; TargetTracking pays every tracker the fraction of eight wandering
targets within `tracking_radius` of some tracker, less crowding and effort.
Swarm steps use only `+ - * / sqrt` on `f32` structure-of-arrays state, so they
are bit-identical across targets, and Flocking's neighbour queries use a
counting-sorted uniform cell grid. The swarm reward ranges are declared
unbounded. All seven rows' `LANE_STEP_NS` thread-split hints are cloud-host
release smoke timings, not reference-host records.

The arcade tasks are two-player ball games on the generic host engine
(`HostTaskEnv`, shared with the device tasks below):
the agent plays the right side against a built-in scripted opponent inside the
step, each point won pays `1` and each point lost `-1` (plus optional shaping),
the step that ends the match terminates and later steps pay `0`, and physics
runs in `f64` with `+ - * / sqrt` only, so seeded trajectories are
bit-identical across targets. Volleyball follows the open-source
`slimevolleygym` benchmark (Apache-2.0): its court, physics constants, `1/30 s`
step, nudge-out circle bounces, 30-step serve hold, `Discrete(6)` Atari action
table, 12-value state observation in the agent's frame, five lives a side and
3,000-step limit, so its state-observation policies transfer; the suite replays
every transition against a transcription of its Python game loop. Its opponent
is a scripted predictor (it stands behind the ball's predicted landing point and
jumps under it), not `slimevolleygym`'s recurrent baseline, so scores against
the two differ; the step that scores publishes the new serve instead of
repeating the previous observation, and `survival_bonus` reproduces the 0.01
survival wrapper. Info adds lives, the serve hold, the opponent's action and its
12-value observation. AirHockey drives a mallet towards a commanded velocity
under an acceleration limit, four substeps per decision, against a puck that
glides with `puck_friction`, keeps `wall_restitution` of its normal speed off the
rails and bounces off mallets as off infinitely heavy discs (contacts are swept
within each substep, so a fast puck cannot pass through a mallet); goals need the puck's centre across
the end line inside the mouth, the conceding side receives the next puck at
rest, and a puck held in one half for `possession_limit` seconds goes to the
other side. Its opponent guards its goal while the puck is away and otherwise
lines up behind the puck and shoots at the half of the goal away from the
agent's mallet, at `opponent_speed` of the agent's top speed. PaddleBall is the
two-paddle table-tennis video game: returns leave at up to 60 degrees by where
they strike the paddle and `speed_up` faster, the ball's flight is solved
exactly between wall, paddle and goal-line crossings, and the opponent moves at
`opponent_speed` towards the predicted intercept once the ball enters its half.
First to `points_to_win` (7 and 11) wins. All three have host batches and
default features; their `LANE_STEP_NS` hints are cloud-host release smoke
timings, not reference-host records.

The device tasks are written for lane-parallel hardware: each episode's whole
state is one flat `f32` row in the layout a GPU kernel holds, every random draw
is a counter hash of a per-episode key (the `key` reset field pins an episode),
and the host step is a scalar transcription of the device step over the same
values, so host and device agree to `f32` rounding rather than bit for bit. The
mazes are 8 × 8-cell binary-tree mazes computed from the key on demand (no
stored map) and rendered by a per-column DDA raycast; Beacon pays `1` at the
green cell, Keys pays `key_reward` for the yellow key and `1` at the exit once it
is held, and Recall shows a red or blue bar for its first 8 steps and then pays
`1` at the named one of two identical white cells and `-wrong_penalty` at the
other. FluidHerding steps a 32 × 32 stable-fluids grid (semi-Lagrangian velocity
advection with the jet's force, then a warm-started Gauss-Seidel projection) and
herds 32 tracer particles; it pays the change in the fraction inside the target
and `1` more on reaching `success_fraction`. Wildfire spreads fire with one
hashed draw per cell and step, biased downwind; the crew clears every cell it
walks, each new ignition costs `burn_cost`, and the episode ends when the fire is
out or the crew stands in it, which costs `crew_penalty` plus `burn_cost` for
every fuelled cell not yet burning (so sacrificing the crew never pays). PatternSculpting runs four Gray-Scott substeps per
decision on a periodic grid and pays the change in the activator contrast
between the keyed target shape and the rest. CellGarden ticks B3/S23 every
`tick_every` decisions, sprouts weeds outside the 12 × 12 garden and pays each
tick the garden's live fraction minus `weed_penalty` times the ring's around it.
EchoLocate advances a 2D wave field four leapfrog substeps per decision, with a
border sponge and a hidden sound-soft reflector, and pays `1` once the probe is
within `find_radius` of it. Shepherd moves 48 sheep by all-pairs flocking and
flight from the dog and pays `1/48` per penned sheep. HiddenLander redraws
gravity, wind and engine efficiency from the key every episode, never observed,
and pays `1` for a soft touchdown on the pad and `-1` for a crash. All ten have
host batches and default features; their `LANE_STEP_NS` hints are cloud-host
release smoke timings, not reference-host records. Under `cubecl-wgpu` or `cubecl-cpu`, `Resident*`
versions (`ResidentMazeBeacon`, ..., with `Wgpu*` and `Cpu*` aliases) keep every lane's row on the
device and run the `#[cube]` transcription of the host step, one GPU thread per lane, with next-step
autoreset, the end flag split into terminated and truncated, and the observation written on the
device; the discrete pixel rows implement `ResidentPixelEnv` and the continuous rows
`ResidentContinuousEnv`. Their kernels have only been compiled so far: their host-parity suite
(`device_task_resident`) awaits a CubeCL CPU or GPU run.

Lander and LanderContinuous classify a new foot contact as an impact crash when
downward center-of-mass speed exceeds 2.0 m/s at the start of that physics
substep. The boundary is inclusive: 2.0 m/s remains admissible. Each foot and
recontact is assessed; solver deceleration cannot turn a hard impact into a
success. Success still requires both feet fully on the pad, an upright hull,
and low settled linear and angular speeds.

Discrete and continuous families have typed scalar/vector factories; PointMass
has two-dimensional actions with independent bounds, and Flappy observes one
`[1, 16, 16]` pixel frame. Upstream Gymnasium registration is scalar-only;
native vectors use `gymnasium_rs.make_vec`. Default native resets return empty
info, except the masked and swarm tasks above (their mask or agent rewards and
metrics). Python `render_mode="scene"` returns aspect_ratio and typed primitive
dictionaries; `render_mode="rgb_array"` returns a `(height, width, 3)` uint8
array of that scene (CartPole 600x400, Pendulum 500x500, as in Gymnasium).

The `rapier` and `rapier3d` features are forwarded by the Rust facade, CLI and
Python package. For a Rust facade dependency, enable `features = ["envs", "rapier"]` (or `"rapier3d"` for Ant, Humanoid and HumanoidStandup); for CLI
use, for example:

```bash
cargo run --locked -p gymnasium_cli --features rapier -- params rs/physics/lander
cargo run --locked -p gymnasium_cli --features rapier,dataset -- record rs/physics/reacher reacher.jsonl --steps 200 --seed 42
cargo run --locked -p gymnasium_cli --features rapier3d -- params rs/physics/ant
```

To build the Python extension from this checkout with the optional tasks:

```bash
maturin develop --features python,envs,rapier3d,pyo3/extension-module
```

```python
env = gymnasium_rs.make("rs/physics/lander")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
env.close()
```

| Feature | Scope |
| --- | --- |
| ndarray | Facade default CPU tensor storage |
| envs | Native environments |
| rapier | Optional Rapier physics environments; implies envs |
| rapier3d | Ant, Humanoid and HumanoidStandup on the Rapier 3D solver; implies rapier |
| python | Object-backed PyO3 interop without the Rust NumPy feature |
| numpy | NumPy array tensors; implies python |
| dataset | Scalar/vector trajectory recording and JSONL |
| arrow | Experimental Arrow interchange and summaries; implies dataset |
| burn | Tensor conversion, not a complete training backend |
| cubecl-wgpu | Facade native resident environments on WGPU; implies envs |
| cubecl-cpu | Facade native resident environments on CubeCL CPU (LLVM JIT, host threads); implies envs |
| serde | Serialize/Deserialize for Info, parameter schemas and wrapper statistics snapshots (dataset enables it in core) |
| envs (CLI, default) | Native catalog commands |
| dataset, arrow (CLI) | `record`, `rollout` recording and (with ratatui) `watch`; arrow adds Arrow output, `dataset inspect` and Arrow watch summaries |
| python (CLI) | `check` and `rollout` of Python-hosted Gymnasium IDs from the `gymnasium` executable |
| ratatui (CLI) | Headless and interactive `view` |
| cubecl-wgpu, cubecl-cpu (CLI) | `view --resident` on WGPU or CubeCL CPU (`--runtime`) |

Same-step terminal `final_obs` is a one-dimensional object array holding one
observation array per completed lane, with its numeric dtype.

## Parameters and wrappers

Each environment publishes an ordered parameter schema (`gymnasium params`).
Dynamic writes preserve spaces, shapes, EnvSpec and render_fps; Static values are
construction-only, and resident environments keep them at defaults.
Catalog capability FPS describes the default configuration; the constructed
environment's `render_fps()` reflects its construction-time `dt` value.

```python
env = gymnasium_rs.make("rs/classic_control/pendulum", gravity=5.0)
env.set_params({"gravity": 8.0})
env.reset(seed=1, options={"params": {"gravity": 12.0}})
print(env.params_schema())
env.close()
```

Parameters persist across resets; reset options also take a one-shot
initial_state and an opaque tag, and reset info reports supplied tags and
non-default parameters. `gymnasium_core` provides Gymnasium-style wrappers
(including domain randomization), `space::flat`, reward composition (`reward`),
episode metrics (`metrics`) and checkers (`check_env`, `check_vector_env`,
`check_parameterized_env`). Examples:

```bash
cargo run --locked -p gymnasium --features envs --example reward_composition
cargo run --locked -p gymnasium --features envs,dataset --example episode_metrics
cargo run --locked -p gymnasium --features envs --example curriculum_inputs
```

## CLI and terminal rendering

The executable is `gymnasium` (`cargo run --locked -p gymnasium_cli --features ratatui,dataset,arrow -- --help` from the checkout). Commands include:

```bash
gymnasium params rs/classic_control/cart_pole
gymnasium list --params
gymnasium rollout rs/classic_control/cart_pole --param gravity=5
gymnasium record rs/classic_control/pendulum out.jsonl --param gravity=5
gymnasium dataset inspect rollout.arrow
gymnasium view rs/classic_control/pendulum --interactive --count 4
```

`--param` applies to native IDs (not `view --resident`) and is recorded as
`env_params`, shown by `dataset inspect` and Arrow `watch` but not JSONL `watch`.
The TUI's experimental terminal-image protocols (kitty/sixel/iTerm2) are not
enabled by the CLI. `auto` colour is detected only in interactive runs, so
headless output is deterministic.

```bash
cargo run --locked -p gymnasium_tui --features envs,runner --example dashboard
cargo run --locked -p gymnasium_cli --features cubecl-wgpu -- view rs/classic_control/flappy --resident --count 4
cargo run --locked -p gymnasium_cli --features ratatui -- view rs/classic_control/cart_pole --render rgb --pixels braille
```

## Batch and resident environments

`NativeEnvCatalog::make_batch` returns optimized host batches for the 41
default-feature catalog environments. They step every lane in one call and match
their catalog vector workers bit for bit. The 30 optional `rapier` and `rapier3d`
environments support scalar and sync/async vector host execution, but have no
optimized batch or device-resident implementation. Their trace-path math uses
`libm`, as Rapier's `enhanced-determinism` does, so traces are meant to match bit
for bit on x86_64 and aarch64; pinned digests check this for the original rows,
and digests of the rows added since have run on x86_64 only. The original seven environments and the ten device tasks have resident implementations,
which keep state on WGPU (`cubecl-wgpu`) or CubeCL CPU (`cubecl-cpu`, native
only). CubeCL CPU fetches an LLVM bundle at build time. This repository retains
support for Linux x86_64/aarch64, macOS arm64 and Windows x86_64; Intel macOS
remains unsupported. Binaries linked by mold 1.0.3 crash in its JIT; link those
builds with another linker.
`view --resident` displays through host readback; live viewing of opaque render
output is unsupported. `WgpuHostCartPoleVectorEnv` and `CpuHostCartPoleVectorEnv`
keep host state and transfer physics columns each step; they are not resident.
Browser callers must not block on a device read; use `step_device_async`.

## Datasets and resource limits

`watch` reads completed files offline; there is no growing-file follow mode or
Arrow replay control. Tuple/Dict spaces are flattened homogeneous tensors; experimental Arrow
stores tensor/info payloads as JSON in Utf8 columns.

`DatasetLimits` (rustdoc, `watch`/`record --help`) bound each recording; reading a
large one back needs matching `watch` limits. No limit bounds total process memory.

Path-based create writers require a trusted, stable, pre-existing real parent
(no aliases or symlinks) and stage, sync and verify before replacing the target;
Windows claims no crash atomicity. `append` is non-transactional and takes no
interprocess lock.

## Operations and release limits

The CLI logs to stderr filtered by RUST_LOG; mandatory errors remain visible with
telemetry disabled.

The Dockerfile builds the locked checkout with every feature except `cubecl-cpu`,
so `docker build` downloads no LLVM bundle, and installs its wheel. The
[.docker](.docker/) and [Dev Container](.devcontainer/devcontainer.json) helpers
are for trusted development, with host/device access opt-in. For gate runs,
bound the container's memory and CPUs, since host swap hides memory pressure.
`DOCKER_RUN_OPTS` replaces the helper's default flags, so pass them in full, as
in `DOCKER_RUN_OPTS='--interactive --tty --rm --memory 16g --memory-swap 16g --cpus 8' .docker/run.bash`;
the Dev Container takes the same flags in `runArgs`. The
[host installer](.docker/host/install_docker.bash) requires explicit
`DOCKER_INSTALL_ALLOW_SUDO=true` before making any host change.

`ENABLE_GUI=true` requires `DISPLAY` and Python 3.10 or newer, mounts a
per-launch Xauthority file read-only and accepts only `--restart no`. These
credentials grant access to the selected X server, so only use GUI mode with
trusted images and container users.

The configured wheel matrix is manylinux_2_28_x86_64, Windows x86_64, macOS x86_64
and macOS arm64, each with `cp310-cp310` for CPython 3.10 and `cp311-abi3` for
GIL-enabled CPython 3.11 and newer. CI tests CPython 3.10–3.14. PyPy and
free-threaded CPython wheels are not provided. CI selects self-hosted
OS/architecture runner labels; Windows/macOS validation is deferred.
Rust/dataset/PTY evidence is Linux-only.

## Known limits

- Atari and upstream Box2D/MuJoCo environments are reachable only through the
  Python adapter. Native toy tasks use the Box encodings listed above and do not
  reproduce upstream Gymnasium observation or seeded-trajectory contracts.
- Vectors default to synchronous execution; use Rust `AsyncVectorEnv` or
  `gymnasium_rs.make_vec(..., vectorization_mode="async")` for one persistent
  OS thread per native worker. Split-phase `step_async`/`step_wait` and
  `reset_async`/`reset_wait` permit one pending call. Wait timeouts retain it for
  a later wait; Python raises `multiprocessing.TimeoutError`. Native wait calls
  release the GIL. `close()` and Drop join every thread; a provider stuck in a
  call can block destruction indefinitely. Rust `close_timeout` bounds waiting,
  retains unfinished workers, and leaves the vector closing. Async vectors are
  unavailable on wasm32 and for resident/GPU batches. Opaque render values
  cannot cross worker threads; normalized text, scenes and RGB are supported.
  Synchronous Rapier vectors and classic-control host batches split a step
  over host threads once its lanes' work outweighs the cost of starting them
  (for CartPole from 8,422 lanes); outputs are identical for every thread
  count. Direct `gymnasium_rs.make` keeps its
  existing unwrapped default; pass `order_enforce=True` to add Gymnasium's
  `OrderEnforcing`, and `disable_env_checker=False` to add its
  `PassiveEnvChecker`. Registered environments used through `gym.make` follow
  Gymnasium's default spec settings for both wrappers. The Rust registry's
  `make` applies only TimeLimit.
- Rust Discrete spaces have shape `[1]`; Text is ASCII alphanumeric with
  `min_len >= 1`.
- Rewards are f32 (Python vector rewards are float32). `NativeEnv` and
  `NativeVectorEnv` stay on their creating thread and cannot be pickled. A
  synchronous vector step or reset releases the GIL once the previous one of
  its kind ran natively for at least the interpreter's switch interval
  (`sys.getswitchinterval()` when the vector was built). Shorter calls, scalar
  calls and asynchronous dispatch keep it: reattaching after a short call can
  wait a whole interval behind a busy Python thread. Each Python conversion is
  capped at 1,000,000 elements (rustdoc documents the budgets); the caps bound
  conversion work, not provider-side peak memory.
- `rgb_array` frames are rasterized scenes, not Gymnasium's pygame pixels.
- Native options intentionally differ from references: no CartPole
  semi-implicit Euler, Acrobot torque noise or `nips` mode; PointMass has no
  terminal goal; MountainCar goal/reset bounds keep the default track; Pendulum
  reset velocity bounds stay narrower than configurable max speed.
- Native scalar and optimized host-batch continuous actions clip finite
  out-of-bounds values; `SyncVectorEnv` and resident admission are strict.
  One rule decides what the rest of the step sees: a row with a Gymnasium or
  DeepMind Control reference reproduces it, so MountainCarContinuous and the
  articulated rows price the raw admitted action in their control costs (as
  `data.ctrl` and `physics.control()` do) while actuating it clipped; every
  native task (PointMass, CartPoleSwingUp, Reacher, Pusher, the device tasks,
  swarm and arcade rows, ...) behaves exactly as if given the action clipped to
  its space, costs included, so its reward stays inside the published range.
  Pendulum and LanderContinuous price clipped controls, as their references
  do; LanderContinuous's `fuel_used` info field accumulates main-engine impulse
  only.
- Ragged Text batches and heterogeneous Tuple/Dict tensors are unsupported;
  `record --num-envs` has no upper cap.
- On Unix the TUI runner restores the terminal before SIGTERM, SIGHUP or an
  external SIGINT ends the process. Its first session claims all three signals
  for the rest of the process, so a SIGHUP ignored under `nohup`, or a SIGINT
  an embedding application handles itself, then ends the process; other signals and Windows consoles get no restore. Debug stderr tracing can draw over it.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).
Unless explicitly stated otherwise, contributions intentionally submitted for
inclusion are dual-licensed under those terms without additional conditions.
