pub fn chebyshev_distance(x1: &[f64], x2: &[f64]) -> f64 {
    assert_eq!(x1.len(), x2.len(), "vectors must have the same length");

    x1.iter()
        .zip(x2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/*
pub fn naive(x: &[f32], m: &i32, r: &f32) -> f32 {
    const N:i32 = x.len();

    let mut phi1 = 0;
    let mut phi2 = 0;

    for i in [1..(N-m+1)]{
        for j in [1..(N-m+1)]{
            if
        }
    }
} */
