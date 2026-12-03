use num_traits::Float;

pub trait SP: Float + Send + Sync {}
impl<T: Float + Send + Sync> SP for T {}

pub fn chebyshev_distance<T: SP>(x1: &[T], x2: &[T]) -> T {
    assert_eq!(x1.len(), x2.len(), "vectors must have the same length");
    x1.iter()
        .zip(x2)
        .map(|(&a, &b)| (a - b).abs())
        .fold(T::zero(), T::max)
}
