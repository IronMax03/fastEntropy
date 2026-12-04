use crate::core::{
    apen::Algorithm::{Exact, Pincus},
    utils::{SP, chebyshev_distance},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    Pincus,
    Exact, // the fastest exact method implemented (may change from with versions)
}

#[derive(Debug, Clone, PartialEq)]
pub enum ApEnError {
    InvalidM, // m == 0
    SeriesTooShort { len: usize, m: usize },
    InvalidR,                 // r < 0 or NaN
    UnknownAlgorithm(String), // only needed if you keep string parsing
}

/// Φ^m(r) from Pincus (1991)
fn naive_phi<T: SP>(x: &[T], m: usize, r: T) -> T {
    let n = x.len() - m + 1; // number of m-length vectors
    let n_t = T::from(n).unwrap();
    let mut sum = T::zero();

    for i in 0..n {
        let xi = &x[i..i + m];
        let mut count = 0usize; // includes self-match, so ≥ 1
        for j in 0..n {
            if chebyshev_distance(xi, &x[j..j + m]) <= r {
                count += 1;
            }
        }
        sum = sum + (T::from(count).unwrap() / n_t).ln(); // ln C_i^m(r)
    }
    sum / n_t
}

/// ApEn algorithm from Pincus (1991)
fn naive<T: SP>(x: &[T], m: usize, r: T) -> T {
    naive_phi(x, m, r) - naive_phi(x, m + 1, r)
}

pub fn apen_algo<T: SP>(x: &[T], m: usize, r: T, algorithm: Algorithm) -> Result<T, ApEnError> {
    if m == 0 {
        return Err(ApEnError::InvalidM);
    }
    if x.len() <= m {
        return Err(ApEnError::SeriesTooShort { len: x.len(), m });
    }
    if !(r >= T::zero()) {
        // also catches NaN, since NaN >= 0 is false
        return Err(ApEnError::InvalidR);
    }

    match algorithm {
        Exact => Ok(naive(x, m, r)),
        Pincus => Ok(naive(x, m, r)),
    }
}
