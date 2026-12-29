use crate::AssistData;
use crate::AssistPropagator as RustAssistPropagator;
use crate::{map_origin_code_to_assist_body, CollisionConditionSpec, CollisionDetectionOutput};
use adam_core_rs_coords::propagation::{
    CovariancePropagation, EpochPolicy, PropagationOptions, PropagationRequest, PropagationResult,
    Propagator,
};
use adam_core_rs_coords::types::Frame;
use adam_core_rs_coords::types::{SchemaResult, TimeScaleProvider};
use adam_core_rs_coords::{
    collapse_propagated_variants_to_orbits, collapse_variant_ephemeris,
    create_sampled_orbit_variants, CoordinateBatch, CoordinateRepresentation, CovarianceBatch,
    CovarianceUnits, EphemerisOptions, EphemerisPhotometryOptions, EphemerisResult,
    NonGravitationalParametersBatch, ObjectId, ObservatoryCode, ObserverBatch, OrbitBatch, OrbitId,
    OrbitVariantBatch, OrbitVariantSamplingMethod, OriginArray, OriginId, SchemaError, TimeArray,
    TimeScale, VariantId,
};
use adam_core_rs_spice::AdamCoreSpiceBackend;
use librebound_sys::{Ias15AdaptiveMode, IntegratorConfig};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use std::hint::black_box;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct PythonTimeProvider;

impl TimeScaleProvider for PythonTimeProvider {
    fn rescale(&self, times: &TimeArray, new_scale: TimeScale) -> SchemaResult<TimeArray> {
        Err(SchemaError::InvalidRecordBatch(format!(
            "adam_assist cannot rescale {} to {} without an explicit provider",
            times.scale.as_str(),
            new_scale.as_str()
        )))
    }
}

#[derive(Clone)]
enum PreparedPropagationInput {
    Orbits(OrbitBatch),
    Variants(OrbitVariantBatch),
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum NativeBenchmark {
    Propagation {
        input: PreparedPropagationInput,
        target_times: TimeArray,
        options: PropagationOptions,
        covariance_method: OrbitVariantSamplingMethod,
        num_samples: usize,
        seed: Option<u64>,
        sampled_covariance: bool,
    },
    Ephemeris {
        orbits: OrbitBatch,
        observers: ObserverBatch,
        options: EphemerisOptions,
        covariance_method: OrbitVariantSamplingMethod,
        num_samples: usize,
        seed: Option<u64>,
        sampled_covariance: bool,
    },
    Collisions {
        states: Vec<[f64; 6]>,
        non_gravitational_parameters: Vec<Option<crate::assist_propagation::NonGravParams>>,
        epoch_jd_tdb: f64,
        final_jd_tdb: f64,
        conditions: Vec<CollisionConditionSpec>,
    },
}

impl NativeBenchmark {
    fn operation(&self) -> &'static str {
        match self {
            Self::Propagation {
                sampled_covariance: true,
                ..
            } => "sampled_covariance",
            Self::Propagation { .. } => "propagation",
            Self::Ephemeris { .. } => "ephemeris",
            Self::Collisions { .. } => "collisions",
        }
    }
}

#[pyclass]
struct NativeAssistPropagator {
    inner: RustAssistPropagator,
    spice: AdamCoreSpiceBackend,
    benchmark: Mutex<Option<NativeBenchmark>>,
}

#[pymethods]
impl NativeAssistPropagator {
    #[new]
    #[pyo3(signature = (planets_path, asteroids_path, *, min_dt=1.0e-9, initial_dt=1.0e-6, adaptive_mode=1, epsilon=1.0e-6))]
    fn new(
        planets_path: &str,
        asteroids_path: &str,
        min_dt: f64,
        initial_dt: f64,
        adaptive_mode: i32,
        epsilon: f64,
    ) -> PyResult<Self> {
        if min_dt <= 0.0 {
            return Err(PyValueError::new_err("min_dt must be positive"));
        }
        if initial_dt <= 0.0 {
            return Err(PyValueError::new_err("initial_dt must be positive"));
        }
        if min_dt > initial_dt {
            return Err(PyValueError::new_err(
                "min_dt must be smaller than initial_dt",
            ));
        }
        let adaptive_mode = parse_adaptive_mode(adaptive_mode)?;
        let data = AssistData::from_paths(Path::new(planets_path), Path::new(asteroids_path))
            .map_err(|err| {
                PyRuntimeError::new_err(format!("failed to load ASSIST kernels: {err}"))
            })?;
        let integrator = IntegratorConfig {
            initial_dt: Some(initial_dt),
            min_dt: Some(min_dt),
            adaptive_mode: Some(adaptive_mode),
            epsilon: Some(epsilon),
        };
        let mut spice = AdamCoreSpiceBackend::new();
        spice.furnsh(Path::new(planets_path)).map_err(|err| {
            PyRuntimeError::new_err(format!("failed to load SPICE planets kernel: {err}"))
        })?;
        Ok(Self {
            inner: RustAssistPropagator::with_integrator(Arc::new(data), integrator),
            spice,
            benchmark: Mutex::new(None),
        })
    }

    /// Private adam-core external-propagator capsule
    /// (``adam_core.propagator.v2``). It exposes batched ASSIST propagation
    /// and optional STMs only; adam-core owns every consuming algorithm. Its
    /// append-only suffix carries immutable IAS15 configuration and kernel
    /// content fingerprints. The capsule owns a clone of the propagator
    /// (shared ephemeris data).
    fn propagator_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let name =
            std::ffi::CString::new(adam_core_rs_coords::propagation::EXTERNAL_PROPAGATOR_CAPSULE)
                .expect("no NUL");
        let configuration_fingerprint = self.inner.configuration_fingerprint();
        let data_fingerprint = self
            .inner
            .data_fingerprint()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        PyCapsule::new(
            py,
            adam_core_rs_coords::propagation::OwnedExternalPropagator::new_with_fingerprints(
                self.inner.clone(),
                "adam_assist",
                env!("CARGO_PKG_VERSION"),
                &configuration_fingerprint,
                data_fingerprint,
            ),
            Some(name),
        )
    }

    /// Time the most recently prepared public ASSIST operation entirely in
    /// Rust. PyO3/NumPy input and output conversion stay outside samples.
    #[pyo3(signature = (reps, trials, warmup_reps=1))]
    fn benchmark_last_native(
        &self,
        py: Python<'_>,
        reps: usize,
        trials: usize,
        warmup_reps: usize,
    ) -> PyResult<(String, Vec<Vec<f64>>)> {
        if reps == 0 || trials == 0 {
            return Err(PyValueError::new_err("reps and trials must be >= 1"));
        }
        let benchmark = self
            .benchmark
            .lock()
            .map_err(|_| PyRuntimeError::new_err("native benchmark lock is poisoned"))?
            .clone()
            .ok_or_else(|| {
                PyValueError::new_err(
                    "no prepared ASSIST operation; call a public backend method first",
                )
            })?;
        let operation = benchmark.operation().to_string();
        let samples = py
            .detach(|| {
                let mut trial_samples = Vec::with_capacity(trials);
                for _ in 0..trials {
                    for _ in 0..warmup_reps {
                        run_native_benchmark(self, &benchmark)?;
                    }
                    let mut samples = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        let started = Instant::now();
                        run_native_benchmark(self, &benchmark)?;
                        samples.push(started.elapsed().as_secs_f64());
                    }
                    trial_samples.push(samples);
                }
                Ok::<_, String>(trial_samples)
            })
            .map_err(py_runtime_error)?;
        Ok((operation, samples))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        orbit_ids,
        object_ids,
        orbit_states,
        orbit_origin_codes,
        orbit_frame,
        orbit_time_scale,
        orbit_time_days,
        orbit_time_nanos,
        observer_codes,
        observer_states,
        observer_origin_codes,
        observer_frame,
        observer_time_scale,
        observer_time_days,
        observer_time_nanos,
        output_time_scale,
        lt_tol=1.0e-12,
        max_iter=1000,
        tol=1.0e-15,
        stellar_aberration=false,
        max_lt_iter=10,
        predict_magnitude_v=false,
        predict_phase_angle=false,
        h_v=None,
        g=None,
        chunk_size=None,
        thread_limit=None,
        covariance=false,
        covariances=None,
        covariance_method="monte-carlo",
        num_samples=1000,
        seed=None,
        nongrav_source=None,
        nongrav_a1=None,
        nongrav_a2=None,
        nongrav_a3=None,
        nongrav_aln=None,
        nongrav_nk=None,
        nongrav_nm=None,
        nongrav_nn=None,
        nongrav_r0=None
    ))]
    fn generate_ephemeris<'py>(
        &self,
        py: Python<'py>,
        orbit_ids: Vec<String>,
        object_ids: Vec<Option<String>>,
        orbit_states: PyReadonlyArray2<'py, f64>,
        orbit_origin_codes: Vec<String>,
        orbit_frame: &str,
        orbit_time_scale: &str,
        orbit_time_days: Vec<i64>,
        orbit_time_nanos: Vec<i64>,
        observer_codes: Vec<String>,
        observer_states: PyReadonlyArray2<'py, f64>,
        observer_origin_codes: Vec<String>,
        observer_frame: &str,
        observer_time_scale: &str,
        observer_time_days: Vec<i64>,
        observer_time_nanos: Vec<i64>,
        output_time_scale: &str,
        lt_tol: f64,
        max_iter: usize,
        tol: f64,
        stellar_aberration: bool,
        max_lt_iter: usize,
        predict_magnitude_v: bool,
        predict_phase_angle: bool,
        h_v: Option<Vec<Option<f64>>>,
        g: Option<Vec<Option<f64>>>,
        chunk_size: Option<usize>,
        thread_limit: Option<usize>,
        covariance: bool,
        covariances: Option<PyReadonlyArray2<'py, f64>>,
        covariance_method: &str,
        num_samples: usize,
        seed: Option<u64>,
        nongrav_source: Option<Vec<Option<String>>>,
        nongrav_a1: Option<Vec<Option<f64>>>,
        nongrav_a2: Option<Vec<Option<f64>>>,
        nongrav_a3: Option<Vec<Option<f64>>>,
        nongrav_aln: Option<Vec<Option<f64>>>,
        nongrav_nk: Option<Vec<Option<f64>>>,
        nongrav_nm: Option<Vec<Option<f64>>>,
        nongrav_nn: Option<Vec<Option<f64>>>,
        nongrav_r0: Option<Vec<Option<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let orbit_state_rows = states_from_pyarray(orbit_states)?;
        let orbit_covariance_batch = match covariances {
            Some(covariances) => Some(covariance_from_pyarray(
                covariances,
                orbit_state_rows.len(),
            )?),
            None => None,
        };
        let orbit_coordinates = CoordinateBatch::cartesian(
            orbit_state_rows,
            Frame::parse(orbit_frame).map_err(py_value_error)?,
            OriginArray::new(
                orbit_origin_codes
                    .into_iter()
                    .map(OriginId::from_code)
                    .collect(),
            ),
            Some(time_array(
                orbit_time_scale,
                orbit_time_days,
                orbit_time_nanos,
            )?),
            orbit_covariance_batch,
        )
        .map_err(py_value_error)?;
        let nongrav = non_gravitational_parameters_batch(
            nongrav_source,
            nongrav_a1,
            nongrav_a2,
            nongrav_a3,
            nongrav_aln,
            nongrav_nk,
            nongrav_nm,
            nongrav_nn,
            nongrav_r0,
            orbit_coordinates.len(),
        )?;
        let orbits = OrbitBatch::new(
            orbit_ids.into_iter().map(OrbitId).collect(),
            object_ids
                .into_iter()
                .map(|value| value.map(ObjectId))
                .collect(),
            orbit_coordinates,
        )
        .map_err(py_value_error)?;
        let orbits = match nongrav {
            Some(parameters) => orbits
                .with_non_gravitational_parameters(parameters)
                .map_err(py_value_error)?,
            None => orbits,
        };
        let observer_coordinates = CoordinateBatch::cartesian(
            states_from_pyarray(observer_states)?,
            Frame::parse(observer_frame).map_err(py_value_error)?,
            OriginArray::new(
                observer_origin_codes
                    .into_iter()
                    .map(OriginId::from_code)
                    .collect(),
            ),
            Some(time_array(
                observer_time_scale,
                observer_time_days,
                observer_time_nanos,
            )?),
            None,
        )
        .map_err(py_value_error)?;
        let observers = ObserverBatch::new(
            observer_codes.into_iter().map(ObservatoryCode).collect(),
            observer_coordinates,
        )
        .map_err(py_value_error)?;
        let options = EphemerisOptions {
            propagation: PropagationOptions {
                chunk_size,
                thread_limit,
                epoch_policy: EpochPolicy::CrossProduct,
                covariance: CovariancePropagation::None,
            },
            lt_tol,
            max_iter,
            tol,
            stellar_aberration,
            max_lt_iter,
            output_time_scale: TimeScale::parse(output_time_scale).map_err(py_value_error)?,
            include_aberrated_coordinates: true,
            photometry: EphemerisPhotometryOptions {
                predict_magnitude_v,
                predict_phase_angle,
                h_v,
                g,
            },
        };
        let benchmark = NativeBenchmark::Ephemeris {
            orbits,
            observers,
            options,
            covariance_method: parse_covariance_method(covariance_method)?,
            num_samples,
            seed,
            sampled_covariance: covariance,
        };
        let result = py
            .detach(|| run_ephemeris_benchmark(self, &benchmark))
            .map_err(py_propagation_error)?;
        self.store_benchmark(benchmark)?;
        ephemeris_result_to_dict(py, &result)
    }

    /// Same-epoch collision detection mirroring
    /// `adam_assist.ASSISTPropagator._detect_collisions`. `states` must be
    /// barycentric equatorial (N, 6) at one shared TDB epoch; the epoch and
    /// horizon are TDB Julian dates computed by the Python boundary exactly
    /// as legacy does. Returns per-row survivor states/indices at the final
    /// executed (overshooting) step plus one impact record per
    /// condition-step detection, all in barycentric equatorial with TDB
    /// Julian-date times.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        orbit_ids,
        states,
        epoch_jd_tdb,
        final_jd_tdb,
        condition_bodies,
        condition_distances_km,
        condition_stopping,
        nongrav_source=None,
        nongrav_a1=None,
        nongrav_a2=None,
        nongrav_a3=None,
        nongrav_aln=None,
        nongrav_nk=None,
        nongrav_nm=None,
        nongrav_nn=None,
        nongrav_r0=None
    ))]
    fn detect_collisions<'py>(
        &self,
        py: Python<'py>,
        orbit_ids: Vec<String>,
        states: PyReadonlyArray2<'py, f64>,
        epoch_jd_tdb: f64,
        final_jd_tdb: f64,
        condition_bodies: Vec<String>,
        condition_distances_km: Vec<f64>,
        condition_stopping: Vec<bool>,
        nongrav_source: Option<Vec<Option<String>>>,
        nongrav_a1: Option<Vec<Option<f64>>>,
        nongrav_a2: Option<Vec<Option<f64>>>,
        nongrav_a3: Option<Vec<Option<f64>>>,
        nongrav_aln: Option<Vec<Option<f64>>>,
        nongrav_nk: Option<Vec<Option<f64>>>,
        nongrav_nm: Option<Vec<Option<f64>>>,
        nongrav_nn: Option<Vec<Option<f64>>>,
        nongrav_r0: Option<Vec<Option<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if condition_bodies.len() != condition_distances_km.len()
            || condition_bodies.len() != condition_stopping.len()
        {
            return Err(PyValueError::new_err(
                "collision condition arrays must share one length",
            ));
        }
        let mut conditions = Vec::with_capacity(condition_bodies.len());
        for ((code, distance_km), stopping) in condition_bodies
            .iter()
            .zip(condition_distances_km)
            .zip(condition_stopping)
        {
            let body = map_origin_code_to_assist_body(code).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported collision object code for ASSIST ephemeris: {code}"
                ))
            })?;
            conditions.push(CollisionConditionSpec {
                body,
                distance_km,
                stopping,
            });
        }
        let states = states_from_pyarray(states)?;
        if orbit_ids.len() != states.len() {
            return Err(PyValueError::new_err(
                "collision orbit IDs must match state rows",
            ));
        }
        let nongrav = non_gravitational_parameters_batch(
            nongrav_source,
            nongrav_a1,
            nongrav_a2,
            nongrav_a3,
            nongrav_aln,
            nongrav_nk,
            nongrav_nm,
            nongrav_nn,
            nongrav_r0,
            states.len(),
        )?;
        let non_gravitational_parameters = (0..states.len())
            .map(|row| {
                crate::assist_non_gravitational_parameters(
                    nongrav.as_ref().map(|parameters| parameters.row(row)),
                    &orbit_ids[row],
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(py_value_error)?;
        let benchmark = NativeBenchmark::Collisions {
            states,
            non_gravitational_parameters,
            epoch_jd_tdb,
            final_jd_tdb,
            conditions,
        };
        let output = py
            .detach(|| run_collision_benchmark(self, &benchmark))
            .map_err(py_runtime_error)?;
        self.store_benchmark(benchmark)?;

        let dict = PyDict::new(py);
        dict.set_item(
            "final_indices",
            output
                .final_indices
                .iter()
                .map(|&index| index as i64)
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "final_states",
            shaped_states_array(py, &output.final_states)?,
        )?;
        dict.set_item("final_time_jd_tdb", output.final_time_jd_tdb)?;
        dict.set_item("final_times_jd_tdb", output.final_times_jd_tdb.clone())?;
        dict.set_item(
            "impact_indices",
            output
                .impact_indices
                .iter()
                .map(|&index| index as i64)
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "impact_condition_indices",
            output
                .impact_condition_indices
                .iter()
                .map(|&index| index as i64)
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "impact_states",
            shaped_states_array(py, &output.impact_states)?,
        )?;
        dict.set_item("impact_times_jd_tdb", output.impact_times_jd_tdb.clone())?;
        Ok(dict)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        orbit_ids,
        object_ids,
        states,
        origin_codes,
        frame,
        time_scale,
        time_days,
        time_nanos,
        target_scale,
        target_days,
        target_nanos,
        covariance,
        covariances=None,
        covariance_method="monte-carlo",
        num_samples=1000,
        seed=None,
        chunk_size=None,
        thread_limit=None,
        variant_ids=None,
        weights=None,
        weights_cov=None,
        nongrav_source=None,
        nongrav_a1=None,
        nongrav_a2=None,
        nongrav_a3=None,
        nongrav_aln=None,
        nongrav_nk=None,
        nongrav_nm=None,
        nongrav_nn=None,
        nongrav_r0=None
    ))]
    fn propagate_orbits<'py>(
        &self,
        py: Python<'py>,
        orbit_ids: Vec<String>,
        object_ids: Vec<Option<String>>,
        states: PyReadonlyArray2<'py, f64>,
        origin_codes: Vec<String>,
        frame: &str,
        time_scale: &str,
        time_days: Vec<i64>,
        time_nanos: Vec<i64>,
        target_scale: &str,
        target_days: Vec<i64>,
        target_nanos: Vec<i64>,
        covariance: bool,
        covariances: Option<PyReadonlyArray2<'py, f64>>,
        covariance_method: &str,
        num_samples: usize,
        seed: Option<u64>,
        chunk_size: Option<usize>,
        thread_limit: Option<usize>,
        variant_ids: Option<Vec<Option<String>>>,
        weights: Option<Vec<Option<f64>>>,
        weights_cov: Option<Vec<Option<f64>>>,
        nongrav_source: Option<Vec<Option<String>>>,
        nongrav_a1: Option<Vec<Option<f64>>>,
        nongrav_a2: Option<Vec<Option<f64>>>,
        nongrav_a3: Option<Vec<Option<f64>>>,
        nongrav_aln: Option<Vec<Option<f64>>>,
        nongrav_nk: Option<Vec<Option<f64>>>,
        nongrav_nm: Option<Vec<Option<f64>>>,
        nongrav_nn: Option<Vec<Option<f64>>>,
        nongrav_r0: Option<Vec<Option<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let state_rows = states_from_pyarray(states)?;
        let input_times = time_array(time_scale, time_days, time_nanos)?;
        let target_times = time_array(target_scale, target_days, target_nanos)?;
        let covariance_batch = match covariances {
            Some(covariances) => Some(covariance_from_pyarray(covariances, state_rows.len())?),
            None => None,
        };
        let nongrav = non_gravitational_parameters_batch(
            nongrav_source,
            nongrav_a1,
            nongrav_a2,
            nongrav_a3,
            nongrav_aln,
            nongrav_nk,
            nongrav_nm,
            nongrav_nn,
            nongrav_r0,
            state_rows.len(),
        )?;
        let coordinates = CoordinateBatch::cartesian(
            state_rows,
            Frame::parse(frame).map_err(py_value_error)?,
            OriginArray::new(origin_codes.into_iter().map(OriginId::from_code).collect()),
            Some(input_times),
            covariance_batch,
        )
        .map_err(py_value_error)?;
        let options = PropagationOptions {
            chunk_size,
            thread_limit,
            epoch_policy: EpochPolicy::CrossProduct,
            covariance: CovariancePropagation::None,
        };
        let input = match variant_ids {
            Some(variant_ids) => {
                if covariance {
                    return Err(PyValueError::new_err(
                        "covariance=True is not supported for VariantOrbits",
                    ));
                }
                let weights = weights
                    .ok_or_else(|| PyValueError::new_err("variant propagation requires weights"))?;
                let weights_cov = weights_cov.ok_or_else(|| {
                    PyValueError::new_err("variant propagation requires weights_cov")
                })?;
                let variants = OrbitVariantBatch::new(
                    orbit_ids.into_iter().map(OrbitId).collect(),
                    object_ids
                        .into_iter()
                        .map(|value| value.map(ObjectId))
                        .collect(),
                    variant_ids
                        .into_iter()
                        .map(|value| value.map(VariantId))
                        .collect(),
                    weights,
                    weights_cov,
                    coordinates,
                )
                .map_err(py_value_error)?;
                PreparedPropagationInput::Variants(match nongrav {
                    Some(parameters) => variants
                        .with_non_gravitational_parameters(parameters)
                        .map_err(py_value_error)?,
                    None => variants,
                })
            }
            None => {
                let orbits = OrbitBatch::new(
                    orbit_ids.into_iter().map(OrbitId).collect(),
                    object_ids
                        .into_iter()
                        .map(|value| value.map(ObjectId))
                        .collect(),
                    coordinates,
                )
                .map_err(py_value_error)?;
                PreparedPropagationInput::Orbits(match nongrav {
                    Some(parameters) => orbits
                        .with_non_gravitational_parameters(parameters)
                        .map_err(py_value_error)?,
                    None => orbits,
                })
            }
        };
        let benchmark = NativeBenchmark::Propagation {
            input,
            target_times,
            options,
            covariance_method: parse_covariance_method(covariance_method)?,
            num_samples,
            seed,
            sampled_covariance: covariance,
        };
        let result = py
            .detach(|| run_propagation_benchmark(self, &benchmark))
            .map_err(py_propagation_error)?;
        self.store_benchmark(benchmark)?;
        propagation_result_to_dict(py, &result)
    }
}

impl NativeAssistPropagator {
    fn store_benchmark(&self, benchmark: NativeBenchmark) -> PyResult<()> {
        *self
            .benchmark
            .lock()
            .map_err(|_| PyRuntimeError::new_err("native benchmark lock is poisoned"))? =
            Some(benchmark);
        Ok(())
    }
}

fn propagate_with_sampled_covariance_native(
    propagator: &RustAssistPropagator,
    orbits: &OrbitBatch,
    target_times: &TimeArray,
    mut options: PropagationOptions,
    method: OrbitVariantSamplingMethod,
    num_samples: usize,
    seed: Option<u64>,
) -> Result<PropagationResult, String> {
    if orbits.coordinates.covariance.is_none() {
        return Err("covariance=True requires input coordinate covariance rows".to_string());
    }
    options.covariance = CovariancePropagation::None;
    let variant_samples =
        create_sampled_orbit_variants(orbits, method, num_samples, seed, 1.0, 0.0, 0.0)
            .map_err(|err| err.to_string())?;
    let nominal_request = PropagationRequest::new(orbits, target_times, options.clone())
        .map_err(|err| err.to_string())?;
    let nominal = propagator
        .propagate(&nominal_request, &PythonTimeProvider)
        .map_err(|err| err.to_string())?;
    let variant_request =
        PropagationRequest::new_variants(&variant_samples.variants, target_times, options)
            .map_err(|err| err.to_string())?;
    let propagated_variants = propagator
        .propagate(&variant_request, &PythonTimeProvider)
        .map_err(|err| err.to_string())?;
    collapse_propagated_variants_to_orbits(
        &nominal,
        &propagated_variants,
        &variant_samples.source_orbit_indices,
        &variant_samples.source_covariance_dimensions,
    )
    .map_err(|err| err.to_string())
}

fn run_propagation_benchmark(
    propagator: &NativeAssistPropagator,
    benchmark: &NativeBenchmark,
) -> Result<PropagationResult, String> {
    let NativeBenchmark::Propagation {
        input,
        target_times,
        options,
        covariance_method,
        num_samples,
        seed,
        sampled_covariance,
    } = benchmark
    else {
        return Err("prepared benchmark is not propagation".to_string());
    };
    match input {
        PreparedPropagationInput::Orbits(orbits) if *sampled_covariance => {
            propagate_with_sampled_covariance_native(
                &propagator.inner,
                orbits,
                target_times,
                options.clone(),
                *covariance_method,
                *num_samples,
                *seed,
            )
        }
        PreparedPropagationInput::Orbits(orbits) => {
            let request = PropagationRequest::new(orbits, target_times, options.clone())
                .map_err(|err| err.to_string())?;
            propagator
                .inner
                .propagate(&request, &PythonTimeProvider)
                .map_err(|err| err.to_string())
        }
        PreparedPropagationInput::Variants(variants) => {
            let request = PropagationRequest::new_variants(variants, target_times, options.clone())
                .map_err(|err| err.to_string())?;
            propagator
                .inner
                .propagate(&request, &PythonTimeProvider)
                .map_err(|err| err.to_string())
        }
    }
}

// Covariance collapse is positional. Keep each propagation's source map
// local to that call, never on the reusable Python provider or benchmark.
fn indexed_ephemeris(
    propagator: &NativeAssistPropagator,
    orbits: &OrbitBatch,
    observers: &ObserverBatch,
    options: &EphemerisOptions,
) -> Result<(EphemerisResult, Vec<usize>), String> {
    let mut inner = propagator.inner.clone();
    inner.ephemeris_order = Some(std::sync::OnceLock::new());
    let result = inner
        .generate_ephemeris(
            orbits,
            observers,
            options,
            &PythonTimeProvider,
            &propagator.spice,
        )
        .map_err(|err| err.to_string())?;
    let order = inner
        .ephemeris_order
        .and_then(std::sync::OnceLock::into_inner)
        .ok_or_else(|| "missing ephemeris block order".to_string())?;
    Ok((result, order))
}

fn run_ephemeris_benchmark(
    propagator: &NativeAssistPropagator,
    benchmark: &NativeBenchmark,
) -> Result<EphemerisResult, String> {
    let NativeBenchmark::Ephemeris {
        orbits,
        observers,
        options,
        covariance_method,
        num_samples,
        seed,
        sampled_covariance,
    } = benchmark
    else {
        return Err("prepared benchmark is not ephemeris".to_string());
    };
    if !sampled_covariance {
        return propagator
            .inner
            .generate_ephemeris(
                orbits,
                observers,
                options,
                &PythonTimeProvider,
                &propagator.spice,
            )
            .map_err(|err| err.to_string());
    }
    let (nominal, nominal_order) = indexed_ephemeris(propagator, orbits, observers, options)?;
    let variant_samples = create_sampled_orbit_variants(
        orbits,
        *covariance_method,
        *num_samples,
        *seed,
        1.0,
        0.0,
        0.0,
    )
    .map_err(|err| err.to_string())?;
    // Keep both sampled accelerations and fixed per-source Marsden laws.
    let variant_orbits = variant_samples
        .variants
        .to_orbit_batch()
        .map_err(|err| err.to_string())?;
    let mut variant_options = options.clone();
    if let Some(h_v) = options.photometry.h_v.as_ref() {
        variant_options.photometry.h_v = Some(
            variant_samples
                .source_orbit_indices
                .iter()
                .map(|&index| h_v[index])
                .collect(),
        );
    }
    if let Some(g) = options.photometry.g.as_ref() {
        variant_options.photometry.g = Some(
            variant_samples
                .source_orbit_indices
                .iter()
                .map(|&index| g[index])
                .collect(),
        );
    }
    let (variant_result, variant_order) =
        indexed_ephemeris(propagator, &variant_orbits, observers, &variant_options)?;
    // Core samples extended rows first. ASSIST groups and sorts both
    // propagations independently. Translate both sides of the linkage.
    let mut nominal_position = vec![0; nominal_order.len()];
    for (position, source) in nominal_order.into_iter().enumerate() {
        nominal_position[source] = position;
    }
    let mut sources = Vec::with_capacity(variant_order.len());
    let mut weights_cov = Vec::with_capacity(variant_order.len());
    for sample in variant_order {
        sources.push(nominal_position[variant_samples.source_orbit_indices[sample]]);
        weights_cov
            .push(variant_samples.variants.weights_cov[sample].ok_or("missing covariance weight")?);
    }
    let observer_count = observers.coordinates.len();
    let mut collapsed = collapse_variant_ephemeris(
        &nominal,
        &variant_result,
        &sources,
        &weights_cov,
        observer_count,
    )
    .map_err(|err| err.to_string())?;
    // Core checks nominal validity, but not the variant validity mask.
    // A failed sample invalidates only this solution/observer's covariance,
    // not its nominal prediction or any sibling prediction.
    for failure in variant_result.diagnostics.failed_rows() {
        let row = sources[failure.output_row / observer_count] * observer_count
            + failure.output_row % observer_count;
        let batch = &mut collapsed.ephemeris;
        for coordinates in
            std::iter::once(&mut batch.coordinates).chain(batch.aberrated_coordinates.iter_mut())
        {
            if let Some(covariance) = &mut coordinates.covariance {
                covariance.values_row_major[row * 36..(row + 1) * 36].fill(f64::NAN);
            }
        }
    }
    Ok(collapsed)
}

fn run_collision_benchmark(
    propagator: &NativeAssistPropagator,
    benchmark: &NativeBenchmark,
) -> Result<CollisionDetectionOutput, String> {
    let NativeBenchmark::Collisions {
        states,
        non_gravitational_parameters,
        epoch_jd_tdb,
        final_jd_tdb,
        conditions,
    } = benchmark
    else {
        return Err("prepared benchmark is not collision detection".to_string());
    };
    let model_key = |parameters: Option<&crate::assist_propagation::NonGravParams>| {
        let mut key = parameters.map_or([1.0, 0.0, 2.0, 5.093, 1.0], |parameters| {
            [
                parameters.alpha.unwrap_or(1.0),
                parameters.nk.unwrap_or(0.0),
                parameters.nm.unwrap_or(2.0),
                parameters.nn.unwrap_or(5.093),
                parameters.r0.unwrap_or(1.0),
            ]
        });
        if key[1] == 0.0 {
            key[3] = 5.093;
        }
        key
    };
    let mut groups: Vec<([f64; 5], Vec<usize>)> = Vec::new();
    for (row, parameters) in non_gravitational_parameters.iter().enumerate() {
        let key = model_key(parameters.as_ref());
        if let Some((_, indices)) = groups.iter_mut().find(|(existing, _)| *existing == key) {
            indices.push(row);
        } else {
            groups.push((key, vec![row]));
        }
    }
    let mut combined = CollisionDetectionOutput {
        final_time_jd_tdb: *epoch_jd_tdb,
        ..CollisionDetectionOutput::default()
    };
    for (_, indices) in groups {
        let group_states = indices.iter().map(|&row| states[row]).collect::<Vec<_>>();
        let group_parameters = indices
            .iter()
            .map(|&row| non_gravitational_parameters[row].clone())
            .collect::<Vec<_>>();
        let output = propagator
            .inner
            .detect_collisions_same_epoch(
                &group_states,
                &group_parameters,
                *epoch_jd_tdb,
                *final_jd_tdb,
                conditions,
            )
            .map_err(|err| err.to_string())?;
        combined.final_time_jd_tdb = output.final_time_jd_tdb;
        combined
            .final_indices
            .extend(output.final_indices.iter().map(|&row| indices[row]));
        combined.final_states.extend(output.final_states);
        combined
            .final_times_jd_tdb
            .extend(output.final_times_jd_tdb);
        combined
            .impact_indices
            .extend(output.impact_indices.iter().map(|&row| indices[row]));
        combined
            .impact_condition_indices
            .extend(output.impact_condition_indices);
        combined.impact_states.extend(output.impact_states);
        combined
            .impact_times_jd_tdb
            .extend(output.impact_times_jd_tdb);
    }
    Ok(combined)
}

fn run_native_benchmark(
    propagator: &NativeAssistPropagator,
    benchmark: &NativeBenchmark,
) -> Result<(), String> {
    match benchmark {
        NativeBenchmark::Propagation { .. } => {
            black_box(run_propagation_benchmark(propagator, benchmark)?);
        }
        NativeBenchmark::Ephemeris { .. } => {
            black_box(run_ephemeris_benchmark(propagator, benchmark)?);
        }
        NativeBenchmark::Collisions { .. } => {
            black_box(run_collision_benchmark(propagator, benchmark)?);
        }
    }
    Ok(())
}

fn parse_covariance_method(value: &str) -> PyResult<OrbitVariantSamplingMethod> {
    match value {
        "auto" => Ok(OrbitVariantSamplingMethod::Auto),
        "sigma-point" => Ok(OrbitVariantSamplingMethod::SigmaPoint),
        "monte-carlo" => Ok(OrbitVariantSamplingMethod::MonteCarlo),
        other => Err(PyValueError::new_err(format!(
            "covariance_method must be one of 'auto', 'sigma-point', or 'monte-carlo'; got {other:?}"
        ))),
    }
}

fn parse_adaptive_mode(value: i32) -> PyResult<Ias15AdaptiveMode> {
    match value {
        0 => Ok(Ias15AdaptiveMode::Individual),
        1 => Ok(Ias15AdaptiveMode::Global),
        2 => Ok(Ias15AdaptiveMode::Prs23),
        3 => Ok(Ias15AdaptiveMode::Aarseth85),
        _ => Err(PyValueError::new_err(format!(
            "adaptive_mode must be one of 0, 1, 2, or 3; got {value}"
        ))),
    }
}

fn shaped_states_array<'py>(
    py: Python<'py>,
    states: &[[f64; 6]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let flat: Vec<f64> = states
        .iter()
        .flat_map(|state| state.iter().copied())
        .collect();
    let shaped = ndarray::Array2::from_shape_vec((states.len(), 6), flat)
        .map_err(|err| PyRuntimeError::new_err(format!("failed to shape states: {err}")))?;
    Ok(shaped.into_pyarray(py))
}

fn states_from_pyarray(states: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 6]>> {
    let array = states.as_array();
    if array.ncols() != 6 {
        return Err(PyValueError::new_err(format!(
            "states must have shape (N, 6); got ({}, {})",
            array.nrows(),
            array.ncols()
        )));
    }
    let mut rows = Vec::with_capacity(array.nrows());
    for row in array.rows() {
        rows.push([row[0], row[1], row[2], row[3], row[4], row[5]]);
    }
    Ok(rows)
}

fn time_array(scale: &str, days: Vec<i64>, nanos: Vec<i64>) -> PyResult<TimeArray> {
    TimeArray::from_parts(
        TimeScale::parse(scale).map_err(py_value_error)?,
        days,
        nanos,
    )
    .map_err(py_value_error)
}

#[allow(clippy::too_many_arguments)]
fn non_gravitational_parameters_batch(
    source: Option<Vec<Option<String>>>,
    a1: Option<Vec<Option<f64>>>,
    a2: Option<Vec<Option<f64>>>,
    a3: Option<Vec<Option<f64>>>,
    aln: Option<Vec<Option<f64>>>,
    nk: Option<Vec<Option<f64>>>,
    nm: Option<Vec<Option<f64>>>,
    nn: Option<Vec<Option<f64>>>,
    r0: Option<Vec<Option<f64>>>,
    rows: usize,
) -> PyResult<Option<NonGravitationalParametersBatch>> {
    let batch = match (source, a1, a2, a3, aln, nk, nm, nn, r0) {
        (
            Some(source),
            Some(a1),
            Some(a2),
            Some(a3),
            Some(aln),
            Some(nk),
            Some(nm),
            Some(nn),
            Some(r0),
        ) => NonGravitationalParametersBatch {
            source,
            a1,
            a2,
            a3,
            aln,
            nk,
            nm,
            nn,
            r0,
        },
        (None, None, None, None, None, None, None, None, None) => return Ok(None),
        _ => {
            return Err(PyValueError::new_err(
                "non-gravitational parameter columns must be provided together",
            ));
        }
    };
    batch.validate(rows).map_err(py_value_error)?;
    Ok(Some(batch))
}

fn covariance_from_pyarray(
    covariances: PyReadonlyArray2<'_, f64>,
    rows: usize,
) -> PyResult<CovarianceBatch> {
    let array = covariances.as_array();
    let dimension = match array.ncols() {
        36 => 6,
        81 => 9,
        columns => {
            return Err(PyValueError::new_err(format!(
                "covariances must have shape ({rows}, 36) or ({rows}, 81); got ({}, {columns})",
                array.nrows()
            )));
        }
    };
    if array.nrows() != rows {
        return Err(PyValueError::new_err(format!(
            "covariances must have {rows} rows; got {}",
            array.nrows()
        )));
    }
    CovarianceBatch::new(
        rows,
        dimension,
        array.iter().copied().collect(),
        CovarianceUnits::Coordinate(CoordinateRepresentation::Cartesian),
    )
    .map_err(py_value_error)
}

fn propagation_result_to_dict<'py>(
    py: Python<'py>,
    result: &adam_core_rs_coords::propagation::PropagationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let (orbit_ids, object_ids, variant_ids, weights, weights_cov, coordinates) =
        if let Some(variants) = &result.variants {
            (
                variants
                    .orbit_id
                    .iter()
                    .map(|value| value.0.clone())
                    .collect::<Vec<_>>(),
                variants
                    .object_id
                    .iter()
                    .map(|value| value.as_ref().map(|item| item.0.clone()))
                    .collect::<Vec<_>>(),
                Some(
                    variants
                        .variant_id
                        .iter()
                        .map(|value| value.as_ref().map(|item| item.0.clone()))
                        .collect::<Vec<_>>(),
                ),
                Some(variants.weights.clone()),
                Some(variants.weights_cov.clone()),
                &variants.coordinates,
            )
        } else {
            (
                result
                    .orbits
                    .orbit_id
                    .iter()
                    .map(|value| value.0.clone())
                    .collect::<Vec<_>>(),
                result
                    .orbits
                    .object_id
                    .iter()
                    .map(|value| value.as_ref().map(|item| item.0.clone()))
                    .collect::<Vec<_>>(),
                None,
                None,
                None,
                &result.orbits.coordinates,
            )
        };

    let states = coordinates.values.cartesian().ok_or_else(|| {
        PyRuntimeError::new_err("assist propagation returned non-Cartesian coordinates")
    })?;
    let flat_states = states
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let shaped_states = ndarray::Array2::from_shape_vec((states.len(), 6), flat_states)
        .map_err(|err| PyRuntimeError::new_err(format!("failed to shape states: {err}")))?;
    let times = coordinates.times.as_ref().ok_or_else(|| {
        PyRuntimeError::new_err("assist propagation returned coordinates without times")
    })?;
    let input_orbit_indices = result
        .diagnostics
        .convergence
        .iter()
        .map(|row| row.input_orbit_index)
        .collect::<Vec<_>>();
    let validity = (0..result.validity.len())
        .map(|index| result.validity.is_valid(index))
        .collect::<Vec<_>>();
    let messages = result
        .diagnostics
        .convergence
        .iter()
        .map(|row| row.message.clone())
        .collect::<Vec<_>>();

    dict.set_item("orbit_id", orbit_ids)?;
    dict.set_item("object_id", object_ids)?;
    dict.set_item("variant_id", variant_ids)?;
    dict.set_item("weights", weights)?;
    dict.set_item("weights_cov", weights_cov)?;
    dict.set_item("states", shaped_states.into_pyarray(py))?;
    match &coordinates.covariance {
        Some(covariance) => {
            let shaped_covariance = ndarray::Array2::from_shape_vec(
                (covariance.rows, covariance.dimension * covariance.dimension),
                covariance.values_row_major.clone(),
            )
            .map_err(|err| PyRuntimeError::new_err(format!("failed to shape covariance: {err}")))?;
            dict.set_item("covariances", shaped_covariance.into_pyarray(py))?;
        }
        None => dict.set_item("covariances", py.None())?,
    }
    dict.set_item(
        "origin_codes",
        coordinates
            .origins
            .origins
            .iter()
            .map(OriginId::code)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("frame", coordinates.frame.as_str())?;
    dict.set_item("time_scale", times.scale.as_str())?;
    dict.set_item(
        "time_days",
        times
            .epochs
            .iter()
            .map(|epoch| epoch.days)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item(
        "time_nanos",
        times
            .epochs
            .iter()
            .map(|epoch| epoch.nanos)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("input_orbit_indices", input_orbit_indices)?;
    dict.set_item("validity", validity)?;
    dict.set_item("messages", messages)?;
    Ok(dict)
}

fn ephemeris_result_to_dict<'py>(
    py: Python<'py>,
    result: &EphemerisResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let ephemeris = &result.ephemeris;
    dict.set_item(
        "orbit_id",
        ephemeris
            .orbit_id
            .iter()
            .map(|value| value.0.clone())
            .collect::<Vec<_>>(),
    )?;
    dict.set_item(
        "object_id",
        ephemeris
            .object_id
            .iter()
            .map(|value| value.as_ref().map(|item| item.0.clone()))
            .collect::<Vec<_>>(),
    )?;
    let coordinates = &ephemeris.coordinates;
    let states = coordinates
        .values
        .spherical()
        .ok_or_else(|| PyRuntimeError::new_err("ephemeris coordinates must be spherical"))?;
    let flat = states
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let shaped = ndarray::Array2::from_shape_vec((states.len(), 6), flat).map_err(|err| {
        PyRuntimeError::new_err(format!("failed to shape ephemeris states: {err}"))
    })?;
    dict.set_item("states", shaped.into_pyarray(py))?;
    match &coordinates.covariance {
        Some(cov) => {
            let cov_shaped = ndarray::Array2::from_shape_vec(
                (coordinates.len(), 36),
                cov.values_row_major.clone(),
            )
            .map_err(|err| {
                PyRuntimeError::new_err(format!("failed to shape ephemeris covariance: {err}"))
            })?;
            dict.set_item("covariance", cov_shaped.into_pyarray(py))?;
        }
        None => {
            dict.set_item("covariance", py.None())?;
        }
    }
    dict.set_item(
        "origin_codes",
        coordinates
            .origins
            .origins
            .iter()
            .map(OriginId::code)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("frame", coordinates.frame.as_str())?;
    let times = coordinates
        .times
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("ephemeris coordinates missing times"))?;
    dict.set_item("time_scale", times.scale.as_str())?;
    dict.set_item(
        "time_days",
        times
            .epochs
            .iter()
            .map(|epoch| epoch.days)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item(
        "time_nanos",
        times
            .epochs
            .iter()
            .map(|epoch| epoch.nanos)
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("light_time", ephemeris.light_time_days.clone())?;
    match &ephemeris.alpha_deg {
        Some(values) => dict.set_item("alpha", values.clone())?,
        None => dict.set_item("alpha", py.None())?,
    }
    match &ephemeris.predicted_magnitude_v {
        Some(values) => dict.set_item("predicted_magnitude_v", values.clone())?,
        None => dict.set_item("predicted_magnitude_v", py.None())?,
    }
    match &ephemeris.aberrated_coordinates {
        Some(aberrated) => {
            let aberrated_states = aberrated.values.cartesian().ok_or_else(|| {
                PyRuntimeError::new_err("aberrated coordinates must be Cartesian")
            })?;
            let aberrated_flat = aberrated_states
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect::<Vec<_>>();
            let aberrated_shaped =
                ndarray::Array2::from_shape_vec((aberrated_states.len(), 6), aberrated_flat)
                    .map_err(|err| {
                        PyRuntimeError::new_err(format!("failed to shape aberrated states: {err}"))
                    })?;
            dict.set_item("aberrated_states", aberrated_shaped.into_pyarray(py))?;
            dict.set_item(
                "aberrated_origin_codes",
                aberrated
                    .origins
                    .origins
                    .iter()
                    .map(OriginId::code)
                    .collect::<Vec<_>>(),
            )?;
            let aberrated_times = aberrated
                .times
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("aberrated coordinates missing times"))?;
            dict.set_item("aberrated_time_scale", aberrated_times.scale.as_str())?;
            dict.set_item(
                "aberrated_time_days",
                aberrated_times
                    .epochs
                    .iter()
                    .map(|epoch| epoch.days)
                    .collect::<Vec<_>>(),
            )?;
            dict.set_item(
                "aberrated_time_nanos",
                aberrated_times
                    .epochs
                    .iter()
                    .map(|epoch| epoch.nanos)
                    .collect::<Vec<_>>(),
            )?;
            match &aberrated.covariance {
                Some(cov) => {
                    let cov_shaped = ndarray::Array2::from_shape_vec(
                        (aberrated.len(), 36),
                        cov.values_row_major.clone(),
                    )
                    .map_err(|err| {
                        PyRuntimeError::new_err(format!(
                            "failed to shape aberrated covariance: {err}"
                        ))
                    })?;
                    dict.set_item("aberrated_covariance", cov_shaped.into_pyarray(py))?;
                }
                None => {
                    dict.set_item("aberrated_covariance", py.None())?;
                }
            }
        }
        None => {
            dict.set_item("aberrated_states", py.None())?;
            dict.set_item("aberrated_origin_codes", py.None())?;
            dict.set_item("aberrated_time_scale", py.None())?;
            dict.set_item("aberrated_time_days", py.None())?;
            dict.set_item("aberrated_time_nanos", py.None())?;
            dict.set_item("aberrated_covariance", py.None())?;
        }
    }
    let validity = (0..ephemeris.validity.len())
        .map(|index| ephemeris.validity.is_valid(index))
        .collect::<Vec<_>>();
    dict.set_item("validity", validity)?;
    Ok(dict)
}

fn py_value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn py_runtime_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn py_propagation_error(error: impl std::fmt::Display) -> PyErr {
    let message = error.to_string();
    if message.starts_with("invalid propagation request:") {
        PyValueError::new_err(message)
    } else {
        PyRuntimeError::new_err(message)
    }
}

#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CARGO_VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<NativeAssistPropagator>()?;
    Ok(())
}
