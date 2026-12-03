use fastentropy::core::utils::{SP, chebyshev_distance};
use half::f16;
use std::panic::{AssertUnwindSafe, catch_unwind};
use yaml_rust2::{Yaml, YamlLoader};

const CASES: &str = include_str!("../cases/chebyshev.yaml");

fn num(y: &Yaml) -> f64 {
    y.as_f64()
        .or(y.as_i64().map(|i| i as f64))
        .unwrap_or_else(|| panic!("not a number: {y:?}"))
}

fn cast<T: SP>(x: f64) -> T {
    num_traits::cast(x).unwrap()
}

fn vals<T: SP>(y: &Yaml) -> Vec<T> {
    y.as_vec().unwrap().iter().map(|v| cast(num(v))).collect()
}

/// Runs every case in test/cases/chebyshev.yaml with type T.
fn run_yaml_cases<T: SP + std::fmt::Debug>() {
    let docs = YamlLoader::load_from_str(CASES).unwrap();
    for case in docs[0]["cases"].as_vec().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (a, b) = (vals::<T>(&case["x1"]), vals::<T>(&case["x2"]));
        match case["error"].as_str() {
            Some(err) => {
                let payload = catch_unwind(AssertUnwindSafe(|| chebyshev_distance(&a, &b)))
                    .expect_err(&format!("{name}: expected a panic"));
                let msg = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or(payload.downcast_ref::<&str>().copied())
                    .unwrap_or("");
                assert!(msg.contains(err), "{name}: panic message {msg:?} lacks {err:?}");
            }
            None => assert_eq!(
                chebyshev_distance(&a, &b),
                cast::<T>(num(&case["expected"])),
                "{name}"
            ),
        }
    }
}

// Generates one test module per float type.
// Values are written as f64 and cast to $t, since float literals don't infer to half::f16.
macro_rules! chebyshev_tests {
    ($($mod_name:ident: $t:ty),*) => {$(
        mod $mod_name {
            use super::*;

            #[test]
            fn yaml_cases() {
                run_yaml_cases::<$t>();
            }

            #[test]
            fn symmetric() {
                let (a, b): (Vec<$t>, Vec<$t>) = (
                    [0.3, 0.4, 0.13].map(cast).to_vec(),
                    [5.0, 3.14, 2.0].map(cast).to_vec(),
                );
                assert_eq!(chebyshev_distance(&a, &b), chebyshev_distance(&b, &a));
            }
        }
    )*};
}

// f128 left out: unstable on stable Rust, and num-traits has no Float impl for it.
chebyshev_tests!(f16_tests: f16, f32_tests: f32, f64_tests: f64);
