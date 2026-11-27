use fastentropy::core::apen::chebyshev_distance;

#[test]
fn max_abs_difference() {
    assert_eq!(chebyshev_distance(&[1.0, 5.0, 2.0], &[4.0, 3.0, 2.5]), 3.0);
}

#[test]
fn identical_vectors_are_zero() {
    assert_eq!(chebyshev_distance(&[0.3, 0.4, 0.13], &[0.3, 0.4, 0.13]), 0.0);
}

#[test]
fn negative_values() {
    assert_eq!(chebyshev_distance(&[-1.0, -2.0], &[2.0, -6.0]), 4.0);
}

#[test]
fn symmetric() {
    let (a, b) = ([0.3, 0.4, 0.13], [5.0, 3.14, 2.0]);
    assert_eq!(chebyshev_distance(&a, &b), chebyshev_distance(&b, &a));
}

#[test]
fn empty_vectors_are_zero() {
    assert_eq!(chebyshev_distance(&[], &[]), 0.0);
}

#[test]
#[should_panic(expected = "vectors must have the same length")]
fn mismatched_lengths_panic() {
    chebyshev_distance(&[1.0, 2.0], &[1.0]);
}
