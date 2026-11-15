//! A small discrete-time LQR designer for feasibility checks.
//!
//! The plant is linearized by central finite differences of a caller-supplied one-step map, the
//! discrete algebraic Riccati equation is solved by fixed-point iteration, and the gain is
//! returned. This is deliberately independent of the environments' own solvers: it only sees the
//! public step, so a controller it designs balancing the nonlinear plant is evidence that the
//! published dynamics are the physical system they claim to be, with the declared actuator
//! authority.

pub(crate) type Matrix = Vec<Vec<f64>>;

/// A one-step plant map: `(state, action) -> next state`.
pub(crate) type StepMap<'plant> = dyn Fn(&[f64], &[f64]) -> Vec<f64> + 'plant;

fn zeros(rows: usize, columns: usize) -> Matrix {
    vec![vec![0.0; columns]; rows]
}

fn transpose(a: &Matrix) -> Matrix {
    let mut out = zeros(a[0].len(), a.len());
    for (i, row) in a.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            out[j][i] = *value;
        }
    }
    out
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = zeros(a.len(), b[0].len());
    for i in 0..a.len() {
        for k in 0..b.len() {
            for j in 0..b[0].len() {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

fn add(a: &Matrix, b: &Matrix, scale: f64) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + scale * q).collect())
        .collect()
}

/// Invert a 1x1 or 2x2 matrix (the input dimensions used here).
fn invert_small(a: &Matrix) -> Matrix {
    match a.len() {
        1 => vec![vec![1.0 / a[0][0]]],
        2 => {
            let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            vec![
                vec![a[1][1] / det, -a[0][1] / det],
                vec![-a[1][0] / det, a[0][0] / det],
            ]
        }
        other => panic!("invert_small supports 1x1 and 2x2, got {other}x{other}"),
    }
}

/// Linearize `step(x, u)` around `(x0, u0)` by central differences.
pub(crate) fn linearize(
    step: &StepMap<'_>,
    x0: &[f64],
    u0: &[f64],
    epsilon: f64,
) -> (Matrix, Matrix) {
    let n = x0.len();
    let m = u0.len();
    let mut a = zeros(n, n);
    let mut b = zeros(n, m);
    for j in 0..n {
        let mut plus = x0.to_vec();
        let mut minus = x0.to_vec();
        plus[j] += epsilon;
        minus[j] -= epsilon;
        let (high, low) = (step(&plus, u0), step(&minus, u0));
        for i in 0..n {
            a[i][j] = (high[i] - low[i]) / (2.0 * epsilon);
        }
    }
    for j in 0..m {
        let mut plus = u0.to_vec();
        let mut minus = u0.to_vec();
        plus[j] += epsilon;
        minus[j] -= epsilon;
        let (high, low) = (step(x0, &plus), step(x0, &minus));
        for i in 0..n {
            b[i][j] = (high[i] - low[i]) / (2.0 * epsilon);
        }
    }
    (a, b)
}

/// The infinite-horizon discrete LQR gain `K` (so `u = u0 - K (x - x0)`) for diagonal weights.
pub(crate) fn gain(a: &Matrix, b: &Matrix, q: &[f64], r: &[f64]) -> Matrix {
    let n = a.len();
    let m = b[0].len();
    let mut q_matrix = zeros(n, n);
    for (i, weight) in q.iter().enumerate() {
        q_matrix[i][i] = *weight;
    }
    let mut r_matrix = zeros(m, m);
    for (i, weight) in r.iter().enumerate() {
        r_matrix[i][i] = *weight;
    }
    let bt = transpose(b);
    let mut p = q_matrix.clone();
    let mut k = zeros(m, n);
    for _ in 0..5000 {
        let pb = multiply(&p, b);
        let s = add(&r_matrix, &multiply(&bt, &pb), 1.0);
        k = multiply(&invert_small(&s), &multiply(&bt, &multiply(&p, a)));
        let closed = add(a, &multiply(b, &k), -1.0);
        let next = add(
            &add(
                &q_matrix,
                &multiply(&transpose(&k), &multiply(&r_matrix, &k)),
                1.0,
            ),
            &multiply(&transpose(&closed), &multiply(&p, &closed)),
            1.0,
        );
        let change = next
            .iter()
            .flatten()
            .zip(p.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        p = next;
        if change < 1.0e-10 {
            break;
        }
    }
    k
}

/// `u0 - K (x - x0)`, each element clipped to `[-1, 1]`.
pub(crate) fn control(k: &Matrix, x: &[f64], x0: &[f64], u0: &[f64]) -> Vec<f32> {
    k.iter()
        .zip(u0)
        .map(|(row, nominal)| {
            let feedback: f64 = row
                .iter()
                .zip(x.iter().zip(x0))
                .map(|(gain, (value, reference))| gain * (value - reference))
                .sum();
            (nominal - feedback).clamp(-1.0, 1.0) as f32
        })
        .collect()
}
