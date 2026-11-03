#![cfg(feature = "ndarray")]

// Integration suite for the host-only continuous-control rows (DoubleCartPole, BallBeam,
// FurutaPendulum, Quadrotor2D). Each module checks its environment against mechanics derived
// independently of the environment's own solver (energy, momentum and closed-form motion), its
// symmetries, its parameter endpoints, and controllability under a controller designed only from
// the public step (`lqr`).
//
// Seam map:
// - `cartpole_swingup`  — energy, the Control Suite reward from observations, LQR hold
// - `contracts`         — strict env checker, parameter contract and reset-stream stability
// - `lqr`               — finite-difference linearization and a discrete LQR designer (no tests)
// - `double_cart_pole`  — energy and momentum, mirror symmetry, LQR balance
// - `ball_beam`         — energy, beam stops, LQR set-point regulation
// - `furuta_pendulum`   — energy and vertical angular momentum, energy swing-up then LQR catch
// - `quadrotor_2d`      — closed-form free fall and hover, LQR flight to the target

mod ball_beam;
mod cartpole_swingup;
mod contracts;
mod double_cart_pole;
mod furuta_pendulum;
mod lqr;
mod quadrotor_2d;
