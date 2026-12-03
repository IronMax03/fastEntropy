use fastentropy::core::utils::chebyshev_distance;
use half::f16;

// Generates one test module per float type.
// Values are written as f64 and cast to $t, since float literals don't infer to half::f16.
macro_rules! chebyshev_tests {
    ($($mod_name:ident: $t:ty),*) => {$(
        mod $mod_name {
            use super::*;

            fn c(x: f64) -> $t {
                num_traits::cast(x).unwrap()
            }

            fn v<const N: usize>(a: [f64; N]) -> [$t; N] {
                a.map(c)
            }

            #[test]
            fn max_abs_difference() {
                let (a, b) = (v([1.0, 5.0, 2.0]), v([4.0, 3.0, 2.5]));
                assert_eq!(chebyshev_distance(&a, &b), c(3.0));
            }

            #[test]
            fn identical_vectors_are_zero() {
                let a = v([0.3, 0.4, 0.13]);
                assert_eq!(chebyshev_distance(&a, &a), c(0.0));
            }

            #[test]
            fn negative_values() {
                let (a, b) = (v([-1.0, -2.0]), v([2.0, -6.0]));
                assert_eq!(chebyshev_distance(&a, &b), c(4.0));
            }

            #[test]
            fn symmetric() {
                let (a, b) = (v([0.3, 0.4, 0.13]), v([5.0, 3.14, 2.0]));
                assert_eq!(chebyshev_distance(&a, &b), chebyshev_distance(&b, &a));
            }

            #[test]
            fn empty_vectors_are_zero() {
                assert_eq!(chebyshev_distance::<$t>(&[], &[]), c(0.0));
            }

            #[test]
            #[should_panic(expected = "vectors must have the same length")]
            fn mismatched_lengths_panic() {
                chebyshev_distance(&v([1.0, 2.0]), &v([1.0]));
            }
        }
    )*};
}

// f128 left out: unstable on stable Rust, and num-traits has no Float impl for it.
chebyshev_tests!(f16_tests: f16, f32_tests: f32, f64_tests: f64);
