//! Core 0.9 native identity and dynamics qualification controls.

#[cfg(feature = "kernel-data")]
use adam_assist::AssistPropagator;
use adam_core_rs_coords::propagation::{Propagator, TwoBodyPropagator};
#[cfg(feature = "kernel-data")]
use adam_core_rs_coords::Epoch;

#[test]
fn direct_backend_identity_cannot_confuse_assist_with_core_two_body() {
    let two_body = TwoBodyPropagator::default();
    let identity = two_body.backend();
    assert_eq!(identity.name, "adam_core.two_body");
    assert_eq!(identity.version, "0.9.1");
    assert!(identity.two_body_dynamics);
}

#[test]
#[cfg(feature = "kernel-data")]
#[ignore = "kernel-backed qualification; explicitly executed with pinned installed kernels"]
fn direct_assist_science_is_distinct_from_core_two_body_science() {
    let assist = AssistPropagator::from_default_kernels().unwrap();
    let assist_identity = assist.backend();
    let two_body = TwoBodyPropagator::default();
    let two_body_identity = two_body.backend();

    assert_eq!(assist_identity.name, "adam_assist");
    assert_eq!(assist_identity.version, env!("CARGO_PKG_VERSION"));
    assert!(!assist_identity.two_body_dynamics);
    assert_eq!(two_body_identity.name, "adam_core.two_body");
    assert_eq!(two_body_identity.version, "0.9.1");
    assert!(two_body_identity.two_body_dynamics);

    let state = [1.2, 0.1, 0.05, -0.002, 0.016, 0.001];
    let epoch = Epoch::new(60_000, 0);
    let target = Epoch::new(60_030, 0);
    let assist_row = assist.propagate_stm(state, None, epoch, &[target]).unwrap()[0];
    let two_body_row = two_body
        .propagate_stm(state, None, epoch, &[target])
        .unwrap()[0];
    assert!(assist_row.valid && two_body_row.valid);
    assert!(assist_row.state.iter().all(|value| value.is_finite()));
    assert!(two_body_row.state.iter().all(|value| value.is_finite()));
    let max_abs = assist_row
        .state
        .iter()
        .zip(two_body_row.state.iter())
        .map(|(assist_value, two_body_value)| (assist_value - two_body_value).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs > 1.0e-12,
        "ASSIST unexpectedly matched Core two-body science: {max_abs}"
    );
}
