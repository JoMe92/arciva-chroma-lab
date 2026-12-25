//! Small problems of least squares.

/// Solves `a x = b`. `a` is square, in rows. None if there is no single answer.
pub fn linear(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let pivot = (i..n).max_by(|x, y| a[x * n + i].abs().total_cmp(&a[y * n + i].abs()))?;
        if a[pivot * n + i].abs() < 1e-14 {
            return None;
        }
        if pivot != i {
            for k in 0..n {
                a.swap(i * n + k, pivot * n + k);
            }
            b.swap(i, pivot);
        }
        for row in i + 1..n {
            let factor = a[row * n + i] / a[i * n + i];
            if factor != 0.0 {
                for k in i..n {
                    a[row * n + k] -= factor * a[i * n + k];
                }
                b[row] -= factor * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let known: f64 = (i + 1..n).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - known) / a[i * n + i];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

/// Finds values for which all of `misses` are small.
///
/// The first `free` misses are measurements, of which single ones may be wrong: beyond
/// `usual` they count less. The others always count fully.
pub fn least_squares(
    mut x: Vec<f64>,
    free: usize,
    usual: f64,
    rounds: usize,
    misses: impl Fn(&[f64]) -> Vec<f64> + Sync,
) -> Vec<f64> {
    let n = x.len();
    let trust = |i: usize, r: f64| {
        if i < free {
            1.0 / (1.0 + (r / usual).powi(2)).sqrt()
        } else {
            1.0
        }
    };
    let cost = |r: &[f64]| -> f64 {
        let part = |(i, r): (usize, &f64)| {
            if i < free {
                2.0 * usual * usual * ((1.0 + (r / usual).powi(2)).sqrt() - 1.0)
            } else {
                r * r
            }
        };
        r.iter().enumerate().map(part).sum()
    };
    const STEP: f64 = 1e-6;
    let mut miss = misses(&x);
    let (mut best, mut damping) = (cost(&miss), 1e-3);
    for _ in 0..rounds {
        let columns = crate::each(n, |i| {
            let mut near = x.clone();
            near[i] += STEP;
            let mut column = misses(&near);
            for (c, m) in column.iter_mut().zip(&miss) {
                *c = (*c - m) / STEP;
            }
            column
        });
        let weights: Vec<f64> = miss.iter().enumerate().map(|(i, r)| trust(i, *r)).collect();
        let weighted: Vec<Vec<f64>> = columns
            .iter()
            .map(|c| c.iter().zip(&weights).map(|(c, w)| c * w).collect())
            .collect();
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        let mut square = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..=i {
                let value = dot(&weighted[i], &columns[k]);
                square[i * n + k] = value;
                square[k * n + i] = value;
            }
        }
        let slope: Vec<f64> = weighted.iter().map(|c| dot(c, &miss)).collect();
        let before = best;
        for _ in 0..8 {
            let mut damped = square.clone();
            for i in 0..n {
                damped[i * n + i] += damping * (square[i * n + i] + 1e-6);
            }
            if let Some(change) = linear(damped, slope.clone()) {
                let tried: Vec<f64> = x.iter().zip(change).map(|(x, c)| x - c).collect();
                let missed = misses(&tried);
                let value = cost(&missed);
                if value < best {
                    (x, miss, best) = (tried, missed, value);
                    damping = (damping / 5.0).max(1e-12);
                    break;
                }
            }
            damping *= 5.0;
        }
        if before - best <= 1e-5 * before {
            break;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equations_are_solved() {
        let x = linear(vec![0.0, 2.0, 3.0, 1.0], vec![4.0, 5.0]).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
        assert!(linear(vec![1.0, 2.0, 2.0, 4.0], vec![1.0, 2.0]).is_none());
    }

    #[test]
    fn one_wrong_value_does_little() {
        let mut points: Vec<(f64, f64)> =
            (0..20).map(|i| (i as f64, 3.0 * i as f64 + 1.0)).collect();
        points[7].1 += 500.0;
        let line = least_squares(vec![0.0, 0.0], 20, 0.1, 60, |x| {
            points.iter().map(|p| x[0] * p.0 + x[1] - p.1).collect()
        });
        assert!(
            (line[0] - 3.0).abs() < 0.01 && (line[1] - 1.0).abs() < 0.05,
            "{line:?}"
        );
    }
}
