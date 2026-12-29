#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

//! GPL ASSIST adapter for adam-core Rust propagation contracts.
//!
//! This crate is the deliberate GPL boundary for ASSIST/REBOUND-backed
//! propagation. The permissive core crates expose only backend-generic
//! contracts; this crate owns domain orchestration over the canonical
//! `libassist-sys` and `librebound-sys` binding layers.

use adam_core_rs_coords::propagation::{
    CovariancePropagation, EpochPolicy, ExternalPropagator, OrbitRow, OwnedExternalPropagator,
    PropagationConvergence, PropagationConvergenceStatus, PropagationDiagnostics, PropagationError,
    PropagationFailureCode, PropagationRequest, PropagationResult, PropagationResultValue,
    Propagator, PropagatorShard, RowOutput,
};
use adam_core_rs_coords::types::Frame;
use adam_core_rs_coords::{
    generate_ephemeris_barycentric, rotate_ecliptic_to_equatorial6, rotate_equatorial_to_ecliptic6,
    CoordinateBatch, CovarianceBatch, CovarianceUnits, EphemerisOptions, EphemerisResult, Epoch,
    NonGravitationalParametersBatch, NonGravitationalParametersRow, ObserverBatch, OrbitBatch,
    OrbitId, OrbitVariantBatch, OriginArray, OriginId, OriginTranslationProvider, TimeArray,
    TimeScale, TimeScaleProvider, Validity, VariantId, KM_PER_AU, NANOS_PER_DAY,
};
use libassist_sys::{ffi, AssistSim};
use librebound_sys::Simulation;
pub use librebound_sys::{Ias15AdaptiveMode, IntegratorConfig};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::sync::Arc;

mod assist_error;
pub use assist_error::{AssistError, AssistResult};
mod ephemeris;
pub use ephemeris::Ephemeris;

pub mod assist_propagation;
pub use assist_propagation::AssistData;
use assist_propagation::{
    apply_nongrav_scalars, assist_propagate, assist_propagate_orbits_same_epoch, nongrav_model_key,
    NonGravParams, Orbit as AssistOrbit,
};

#[cfg(feature = "python")]
mod python;

const BACKEND_NAME: &str = "assist_rs";

/// ASSIST-backed implementation of adam-core propagation, ephemeris,
/// covariance, and collision contracts.
#[derive(Clone)]
pub struct AssistPropagator {
    data: Arc<AssistData>,
    integrator: IntegratorConfig,
    // Set only on a private, single-call clone for sampled ephemerides.
    // Core's ephemeris result does not forward the propagation permutation.
    #[cfg(feature = "python")]
    ephemeris_order: Option<std::sync::OnceLock<Vec<usize>>>,
}

/// Stable owner and validated view of ASSIST's propagation-only ABI-v2 table.
///
/// Keep this value alive while borrowing [`Self::external`]. Standalone Rust
/// callers can pass that view to `adam_core::od::OdPropagator::external` and
/// invoke Core's canonical `run_iod`, `run_od`, `refine`, or
/// `evaluate_orbits` workflow without Python or PyO3.
///
/// The table captures the fingerprint of the exact retained kernel handles
/// used to construct ASSIST. Kernel files are immutable resources for the
/// provider lifetime; ordinary detectable changes are rejected before
/// dynamics. Concurrent mutation is unsupported and these consistency checks
/// are not an adversarial filesystem security boundary. Construct a new
/// provider after any legitimate kernel update.
pub struct AssistExternalPropagator {
    external: ExternalPropagator,
    _owner: Box<OwnedExternalPropagator<AssistPropagator>>,
}

impl AssistExternalPropagator {
    /// Borrow the validated external provider for adam-core integration.
    pub fn external(&self) -> &ExternalPropagator {
        &self.external
    }
}

impl AssistPropagator {
    /// Construct a propagator from already-loaded, shareable ASSIST data and
    /// the public default IAS15 configuration.
    pub fn new(data: Arc<AssistData>) -> Self {
        Self::with_integrator(data, python_default_integrator())
    }

    /// Load explicit ASSIST ephemeris paths and construct a propagator with
    /// the public default integrator configuration.
    pub fn from_paths(
        planets_path: impl AsRef<std::path::Path>,
        asteroids_path: impl AsRef<std::path::Path>,
    ) -> AssistResult<Self> {
        Ok(Self::new(Arc::new(AssistData::from_paths(
            planets_path,
            asteroids_path,
        )?)))
    }

    /// Resolve DE440 and SB441-n16 with adam-core's pure-Rust kernel-data
    /// policy and construct a propagator with the public default integrator.
    #[cfg(feature = "kernel-data")]
    pub fn from_default_kernels() -> AssistResult<Self> {
        Ok(Self::new(Arc::new(AssistData::from_default_kernels()?)))
    }

    /// Construct a propagator with an explicit IAS15 configuration.
    pub fn with_integrator(data: Arc<AssistData>, integrator: IntegratorConfig) -> Self {
        Self {
            data,
            integrator,
            #[cfg(feature = "python")]
            ephemeris_order: None,
        }
    }

    /// Return the shared ASSIST ephemeris data.
    pub fn data(&self) -> &Arc<AssistData> {
        &self.data
    }

    /// Return this propagator's IAS15 configuration.
    pub fn integrator(&self) -> IntegratorConfig {
        self.integrator
    }

    /// Return the canonical identity of every dynamics-affecting IAS15 option.
    pub fn configuration_fingerprint(&self) -> String {
        integrator_configuration_fingerprint(self.integrator)
    }

    /// Return the lazily computed content identity of the loaded kernel bytes.
    ///
    /// The first actual propagation, shard call, or explicit fingerprint
    /// request hashes a stable snapshot of both retained handles and matching
    /// paths. Kernel files must remain immutable for the provider lifetime.
    /// Later calls reuse that digest after consistency checks for ordinary
    /// detectable changes; concurrent mutation is unsupported.
    pub fn data_fingerprint(&self) -> AssistResult<&str> {
        self.data.data_fingerprint()
    }

    /// Build a provenance-complete ABI-v2 provider for standalone adam-core OD.
    pub fn external_propagator(&self) -> AssistResult<AssistExternalPropagator> {
        let configuration_fingerprint = self.configuration_fingerprint();
        let data_fingerprint = self.data_fingerprint()?;
        let owner = Box::new(OwnedExternalPropagator::new_with_fingerprints(
            self.clone(),
            "adam_assist",
            env!("CARGO_PKG_VERSION"),
            &configuration_fingerprint,
            data_fingerprint,
        ));
        // SAFETY: `owner` is boxed before decoding, so its table and context
        // remain at stable addresses until the returned wrapper is dropped.
        // The wrapper keeps `owner` alive longer than `external`.
        let external = unsafe { ExternalPropagator::from_raw(owner.table()) }
            .map_err(|error| AssistError::Other(error.to_string()))?;
        Ok(AssistExternalPropagator {
            external,
            _owner: owner,
        })
    }

    fn propagate_with_stm(
        &self,
        request: &PropagationRequest<'_>,
        orbit_times_tdb: &TimeArray,
        target_times_tdb: &TimeArray,
        target_output_times: &TimeArray,
        compute_stm: bool,
    ) -> PropagationResultValue<PropagationResult> {
        verify_claimed_kernel_identity(&self.data)?;
        validate_request_scope(request, compute_stm)?;
        let input_coordinates = request.input.coordinates();
        let states = input_coordinates.values.cartesian().ok_or_else(|| {
            PropagationError::InvalidRequest(
                "AssistPropagator requires Cartesian orbit coordinates".to_string(),
            )
        })?;
        let covariance = input_coordinates.covariance.as_ref();
        let include_covariance = compute_stm && covariance.is_some();
        let normalized_states = normalize_input_states(
            self.data.as_ref(),
            states,
            input_coordinates.frame,
            &input_coordinates.origins,
            orbit_times_tdb,
        )?;
        let orbit_indices = (0..request.input.len()).collect::<Vec<_>>();
        let policy = request.options.epoch_policy.clone();
        let requested_chunk_size = request.options.chunk_size;

        run_with_thread_limit(request.options.thread_limit, || {
            let chunk_size = normalized_chunk_size(requested_chunk_size, request.input.len());
            let context = AssistChunkContext {
                data: &self.data,
                integrator: self.integrator,
                compute_stm,
                request,
                normalized_states: &normalized_states,
                orbit_times_tdb,
                target_times_tdb,
                covariance,
                include_covariance,
                policy: &policy,
                frame: input_coordinates.frame,
                origins: &input_coordinates.origins,
            };
            let chunk_results = orbit_indices
                .par_chunks(chunk_size)
                .map(|chunk| propagate_assist_chunk(&context, chunk))
                .collect::<Vec<_>>();

            let mut blocks = Vec::with_capacity(request.input.len());
            for chunk in chunk_results {
                blocks.extend(chunk?);
            }
            assemble_result(request, target_output_times, blocks)
        })
    }
}

impl AssistPropagator {
    /// Generate ephemerides natively over this ASSIST propagator, translating
    /// the observers to the orbits' origin and ecliptic frame via
    /// `translation_provider` (for example an
    /// `adam_core_rs_spice::AdamCoreSpiceBackend`). The orbits propagate in
    /// their own origin, so this is the Rust-native ASSIST ephemeris path that
    /// replaces the Python observer-state / `get_perturber_state` glue.
    pub fn generate_ephemeris<T>(
        &self,
        orbits: &OrbitBatch,
        observers: &ObserverBatch,
        options: &EphemerisOptions,
        time_provider: &dyn TimeScaleProvider,
        translation_provider: &T,
    ) -> PropagationResultValue<EphemerisResult>
    where
        T: OriginTranslationProvider,
    {
        // Core's generic ephemeris composition consumes H/G by propagated
        // orbit group. ASSIST deliberately emits those groups in public
        // orbit-id order, which can differ from caller order. Associate the
        // per-source photometry columns with that native output order before
        // composition; do not reorder either the inputs or the output rows.
        let associated_options =
            ephemeris_options_with_source_associated_photometry(orbits, options);
        generate_ephemeris_barycentric(
            self,
            orbits,
            observers,
            &associated_options,
            time_provider,
            translation_provider,
        )
    }
}

impl Propagator for AssistPropagator {
    type Shard = AssistShard;

    fn backend(&self) -> adam_core_rs_coords::propagation::BackendIdentity {
        adam_core_rs_coords::propagation::BackendIdentity {
            name: "adam_assist".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            two_body_dynamics: false,
        }
    }

    fn supports_stm(&self) -> bool {
        true
    }

    fn supports_non_gravitational_parameters(&self) -> bool {
        true
    }

    /// ASSIST's variational equations: the heliocentric ecliptic state at
    /// each target time with its state-transition matrix (REBOUND's
    /// first-order variational particles). Targets are integrated in time
    /// order and returned in the caller's order.
    fn propagate_stm(
        &self,
        state: [f64; 6],
        non_gravitational_parameters: Option<NonGravitationalParametersRow>,
        epoch_tdb: Epoch,
        times_tdb: &[Epoch],
    ) -> PropagationResultValue<Vec<adam_core_rs_coords::propagation::StmRow>> {
        verify_claimed_kernel_identity(&self.data)?;
        if !state_is_finite(&state) {
            return Err(PropagationError::InvalidRequest(
                "assist-rs STM propagation input state was non-finite".to_string(),
            ));
        }
        let non_gravitational_parameters =
            assist_non_gravitational_parameters(non_gravitational_parameters, "STM state")?;
        let orbit = match non_gravitational_parameters {
            Some(parameters) => AssistOrbit::with_non_grav(state, epoch_tdb.mjd(), parameters),
            None => AssistOrbit::new(state, epoch_tdb.mjd()),
        };
        let mut order: Vec<usize> = (0..times_tdb.len()).collect();
        order.sort_by(|&a, &b| times_tdb[a].mjd().total_cmp(&times_tdb[b].mjd()));
        let sorted: Vec<f64> = order.iter().map(|&i| times_tdb[i].mjd()).collect();
        let propagated = assist_propagation::assist_propagate_single(
            &self.data,
            &orbit,
            &sorted,
            true,
            &self.integrator,
        )
        .map_err(|err| PropagationError::Backend(format!("assist-rs STM propagation: {err}")))?;
        if propagated.len() != sorted.len() {
            return Err(PropagationError::BackendProtocol(format!(
                "assist-rs returned {} STM rows for {} target epochs",
                propagated.len(),
                sorted.len()
            )));
        }
        let mut rows = vec![
            adam_core_rs_coords::propagation::StmRow {
                state: [f64::NAN; 6],
                stm: [f64::NAN; 36],
                valid: false,
            };
            times_tdb.len()
        ];
        for (position, row) in propagated.into_iter().enumerate() {
            let stm: [f64; 36] = match row.stm {
                Some(matrix) => std::array::from_fn(|index| matrix[index / 6][index % 6]),
                None => [f64::NAN; 36],
            };
            let valid = state_is_finite(&row.state) && stm.iter().all(|v| v.is_finite());
            rows[order[position]] = adam_core_rs_coords::propagation::StmRow {
                state: row.state,
                stm,
                valid,
            };
        }
        Ok(rows)
    }

    fn integration_time_scale(&self) -> TimeScale {
        TimeScale::Tdb
    }

    // RM-STANDALONE-007B decision (2026-06-21): `CovariancePropagation::Linearized`
    // is a deliberately separate, lower-level Rust-typed-trait surface that transports
    // covariance with the ASSIST state-transition matrix (first-order linearization).
    // It is intentionally NOT the public `adam_assist` covariance behavior: the Python
    // public path samples variants and collapses them, so the public PyO3 boundary
    // (`python.rs`) mirrors that sampled/collapse semantics and forces
    // `CovariancePropagation::None`. Keep Linearized reachable only through the typed
    // Rust trait for callers that explicitly want STM transport; do not wire it into
    // the drop-in public covariance API without an explicit, separately-labeled surface.
    fn supports(&self, mode: CovariancePropagation) -> bool {
        matches!(
            mode,
            CovariancePropagation::None | CovariancePropagation::Linearized
        )
    }

    fn create_shard(&self) -> Self::Shard {
        AssistShard::new(Arc::clone(&self.data), self.integrator, false)
    }

    fn propagate(
        &self,
        request: &PropagationRequest<'_>,
        provider: &dyn TimeScaleProvider,
    ) -> PropagationResultValue<PropagationResult> {
        request.input.validate()?;
        request.times.validate()?;
        request.options.validate()?;
        if !self.supports(request.options.covariance) {
            return Err(PropagationError::UnsupportedCovarianceMode(
                request.options.covariance,
            ));
        }
        let input_orbit_times = request
            .input
            .coordinates()
            .times
            .as_ref()
            .ok_or(PropagationError::MissingOrbitTimes)?;
        let orbit_times_tdb =
            rescale_for_assist(input_orbit_times, provider, "orbit coordinate times")?;
        let target_times_tdb = rescale_for_assist(request.times, provider, "target times")?;
        let target_output_times = restore_from_assist_scale(
            &target_times_tdb,
            request.times.scale,
            provider,
            "target times",
        )?;
        let compute_stm = request.options.covariance == CovariancePropagation::Linearized
            && request.input.coordinates().covariance.is_some();
        let result = self.propagate_with_stm(
            request,
            &orbit_times_tdb,
            &target_times_tdb,
            &target_output_times,
            compute_stm,
        )?;
        #[cfg(feature = "python")]
        if let Some(order) = &self.ephemeris_order {
            let indices = ephemeris_block_order(request, &result)?;
            order.set(indices).map_err(|_| {
                PropagationError::InvalidRequest("duplicate ephemeris propagation".to_string())
            })?;
        }
        Ok(result)
    }
}

// A cross-product ephemeris has one block per input orbit, with observer
// rows in caller order. Read the actual permutation after epoch/model grouping
// and public sorting; neither orbit_id nor (orbit_id, object_id) is unique.
#[cfg(feature = "python")]
fn ephemeris_block_order(
    request: &PropagationRequest<'_>,
    result: &PropagationResult,
) -> PropagationResultValue<Vec<usize>> {
    let observers = request.times.len();
    let rows = &result.diagnostics.convergence;
    let invalid = || PropagationError::InvalidRequest("invalid ephemeris block order".to_string());
    if observers == 0 || request.input.len().checked_mul(observers) != Some(rows.len()) {
        return Err(invalid());
    }
    let mut seen = vec![false; request.input.len()];
    let mut order = Vec::with_capacity(request.input.len());
    for block in rows.chunks_exact(observers) {
        let input = block[0].input_orbit_index;
        if input >= seen.len()
            || seen[input]
            || block.iter().enumerate().any(|(i, row)| {
                row.input_orbit_index != input
                    || (row.input_time_index != i && result.validity.is_valid(row.output_row))
            })
        {
            return Err(invalid());
        }
        seen[input] = true;
        order.push(input);
    }
    Ok(order)
}

struct AssistChunkContext<'a, 'request> {
    data: &'a Arc<AssistData>,
    integrator: IntegratorConfig,
    compute_stm: bool,
    request: &'a PropagationRequest<'request>,
    normalized_states: &'a [[f64; 6]],
    orbit_times_tdb: &'a TimeArray,
    target_times_tdb: &'a TimeArray,
    covariance: Option<&'a CovarianceBatch>,
    include_covariance: bool,
    policy: &'a EpochPolicy,
    frame: Frame,
    origins: &'a OriginArray,
}

#[derive(Debug, Clone)]
struct SameEpochStateGroup {
    epoch: Epoch,
    time_indices: Vec<usize>,
    sorted_time_indices: Vec<usize>,
    model_key: [f64; 5],
    orbit_indices: Vec<usize>,
}

fn propagate_assist_chunk(
    context: &AssistChunkContext<'_, '_>,
    chunk: &[usize],
) -> PropagationResultValue<Vec<AssistOrbitBlock>> {
    let has_non_gravitational_forces = context
        .request
        .input
        .non_gravitational_parameters()
        .is_some_and(NonGravitationalParametersBatch::has_values);
    if context.include_covariance {
        return propagate_assist_chunk_one_by_one(context, chunk);
    }
    propagate_state_only_chunk(context, chunk, has_non_gravitational_forces)
}

fn propagate_assist_chunk_one_by_one(
    context: &AssistChunkContext<'_, '_>,
    chunk: &[usize],
) -> PropagationResultValue<Vec<AssistOrbitBlock>> {
    let mut shard = AssistShard::new(
        Arc::clone(context.data),
        context.integrator,
        context.compute_stm,
    );
    let mut blocks = Vec::with_capacity(chunk.len());
    for &orbit_index in chunk {
        let row = orbit_row(
            context.request,
            context.normalized_states,
            context.orbit_times_tdb,
            context.covariance,
            orbit_index,
            context.include_covariance,
        );
        let time_indices =
            time_indices_for_policy(context.policy, orbit_index, context.target_times_tdb.len())?;
        let sorted_time_indices = sorted_time_indices(&time_indices, context.target_times_tdb);
        let sorted_times = sorted_time_indices
            .iter()
            .map(|&time_index| context.target_times_tdb.epochs[time_index])
            .collect::<Vec<_>>();
        let sorted_output = shard.propagate_one(row, &sorted_times)?;
        // Restore CALLER epoch order (typed CrossProduct contract): the
        // shard integrates in sorted time order, but downstream consumers
        // (the backend-generic ephemeris workflow pairs propagated rows with
        // observer rows positionally) require caller order per orbit.
        let mut block = reorder_output(
            time_indices,
            sorted_time_indices,
            orbit_index,
            sorted_output,
        )?;
        restore_output_block(
            context.data.as_ref(),
            context.frame,
            &context.origins.origins[orbit_index],
            context.target_times_tdb,
            &mut block,
        )?;
        blocks.push(block);
    }
    Ok(blocks)
}

fn propagate_state_only_chunk(
    context: &AssistChunkContext<'_, '_>,
    chunk: &[usize],
    has_non_gravitational_forces: bool,
) -> PropagationResultValue<Vec<AssistOrbitBlock>> {
    let mut blocks = Vec::with_capacity(chunk.len());
    let mut groups: Vec<SameEpochStateGroup> = Vec::new();

    for &orbit_index in chunk {
        let time_indices =
            time_indices_for_policy(context.policy, orbit_index, context.target_times_tdb.len())?;
        let sorted_time_indices = sorted_time_indices(&time_indices, context.target_times_tdb);
        if !state_is_finite(&context.normalized_states[orbit_index]) {
            blocks.push(state_only_failure_block(
                orbit_index,
                sorted_time_indices,
                Some(PropagationFailureCode::NonFiniteInputState),
                "assist-rs propagation input state was non-finite".to_string(),
            ));
            continue;
        }
        let epoch = context.orbit_times_tdb.epochs[orbit_index];
        let non_grav = if has_non_gravitational_forces {
            assist_non_gravitational_parameters(
                context
                    .request
                    .input
                    .non_gravitational_parameters()
                    .map(|parameters| parameters.row(orbit_index)),
                &context.request.input.orbit_id()[orbit_index].0,
            )?
        } else {
            None
        };
        let model_key = nongrav_model_key(non_grav.as_ref());
        if let Some(group) = groups.iter_mut().find(|group| {
            group.epoch == epoch
                && group.time_indices == time_indices
                && group.sorted_time_indices == sorted_time_indices
                && group.model_key == model_key
        }) {
            group.orbit_indices.push(orbit_index);
        } else {
            groups.push(SameEpochStateGroup {
                epoch,
                time_indices,
                sorted_time_indices,
                model_key,
                orbit_indices: vec![orbit_index],
            });
        }
    }

    for group in groups {
        blocks.extend(propagate_same_epoch_state_group(context, &group)?);
    }

    Ok(blocks)
}

fn propagate_same_epoch_state_group(
    context: &AssistChunkContext<'_, '_>,
    group: &SameEpochStateGroup,
) -> PropagationResultValue<Vec<AssistOrbitBlock>> {
    let sorted_times = group
        .sorted_time_indices
        .iter()
        .map(|&time_index| context.target_times_tdb.epochs[time_index])
        .collect::<Vec<_>>();
    let orbits = group
        .orbit_indices
        .iter()
        .map(|&orbit_index| {
            let non_grav = assist_non_gravitational_parameters(
                context
                    .request
                    .input
                    .non_gravitational_parameters()
                    .map(|parameters| parameters.row(orbit_index)),
                &context.request.input.orbit_id()[orbit_index].0,
            )?;
            Ok(match non_grav {
                Some(parameters) => AssistOrbit::with_non_grav(
                    context.normalized_states[orbit_index],
                    group.epoch.mjd(),
                    parameters,
                ),
                None => AssistOrbit::new(context.normalized_states[orbit_index], group.epoch.mjd()),
            })
        })
        .collect::<PropagationResultValue<Vec<_>>>()?;

    match propagate_same_epoch_orbits(
        context.data.as_ref(),
        context.integrator,
        &orbits,
        &sorted_times,
    ) {
        Ok(group_states) => {
            let mut blocks = Vec::with_capacity(group.orbit_indices.len());
            for (group_row, orbit_index) in group.orbit_indices.iter().copied().enumerate() {
                let sorted_output = state_only_output_from_states(group_states[group_row].clone());
                // Restore CALLER epoch order (typed CrossProduct contract);
                // see the per-row path above.
                let mut block = reorder_output(
                    group.time_indices.clone(),
                    group.sorted_time_indices.clone(),
                    orbit_index,
                    sorted_output,
                )?;
                restore_output_block(
                    context.data.as_ref(),
                    context.frame,
                    &context.origins.origins[orbit_index],
                    context.target_times_tdb,
                    &mut block,
                )?;
                blocks.push(block);
            }
            Ok(blocks)
        }
        Err(err) => {
            let (failure_code, message) = classify_assist_error(err)?;
            Ok(group
                .orbit_indices
                .iter()
                .map(|&orbit_index| {
                    state_only_failure_block(
                        orbit_index,
                        group.sorted_time_indices.clone(),
                        Some(failure_code),
                        message.clone(),
                    )
                })
                .collect())
        }
    }
}

/// Joint single-simulation propagation of same-epoch rows sharing a canonical
/// Marsden model. Per-particle A1/A2/A3 values stay attached to each orbit.
fn propagate_same_epoch_orbits(
    data: &AssistData,
    integrator: IntegratorConfig,
    orbits: &[AssistOrbit],
    target_times: &[Epoch],
) -> Result<Vec<Vec<[f64; 6]>>, AssistError> {
    let target_mjds = target_times
        .iter()
        .map(|time| time.mjd())
        .collect::<Vec<_>>();
    assist_propagate_orbits_same_epoch(data, orbits, &target_mjds, &integrator)
}

fn particle_state(particle: ffi::reb_particle) -> [f64; 6] {
    [
        particle.x,
        particle.y,
        particle.z,
        particle.vx,
        particle.vy,
        particle.vz,
    ]
}

/// One collision condition mirrored from the adam-core `CollisionConditions`
/// row: an ASSIST ephemeris body, a collision distance in km, and whether a
/// detection removes the particle from the simulation.
#[derive(Debug, Clone, Copy)]
pub struct CollisionConditionSpec {
    /// ASSIST body identifier used for the distance check.
    pub body: i32,
    /// Collision threshold in kilometers.
    pub distance_km: f64,
    /// Whether detection removes the particle from the simulation.
    pub stopping: bool,
}

/// Output of [`AssistPropagator::detect_collisions_same_epoch`].
///
/// States are barycentric equatorial (ASSIST's native frame), exactly as the
/// Python `adam_assist.ASSISTPropagator._detect_collisions` step loop records
/// them; times are TDB Julian dates (`sim.t + jd_ref`) so the Python boundary
/// can mirror the legacy `Timestamp.from_jd(..., scale="tdb")` construction.
/// Survivors are reported at the final executed step time, which overshoots
/// the requested horizon exactly as the legacy step loop does.
///
/// IMPACT-TIME RESOLUTION: `impact_times_jd_tdb` is the IAS15
/// step time at which a particle was *first observed* inside a collision
/// body's radius, not the exact distance-crossing instant. It is therefore
/// step-resolution-limited, not physics-limited: the reported epoch can lag
/// the true crossing by up to one adaptive step. Because this backend and
/// Python `adam_assist` link different libassist C builds, their step
/// sequences differ, so their impact epochs differ at that scale (observed
/// ~5e-4 day / ~45 s over 30-day arcs, ~0.2 deg of Earth rotation / ~20 km
/// of ground corridor). The science-critical results are exact on both
/// sides: the impact/survivor sets match and each impact state is
/// independently verified to lie within the body radius. Consumers that need
/// a physics-limited impact epoch (e.g. corridor prediction) must root-polish
/// the Earth-distance crossing (bisect on distance == radius between the last
/// two step states) rather than trust the raw step epoch. Root-polishing only
/// this backend would not improve parity against step-limited Python, so the
/// gates stay at step resolution by design.
#[derive(Debug, Clone, Default)]
pub struct CollisionDetectionOutput {
    /// Input indices of particles that survived through their integration horizon.
    pub final_indices: Vec<usize>,
    /// Final barycentric-equatorial states for surviving particles.
    pub final_states: Vec<[f64; 6]>,
    /// Last simulation time, retained for compatibility with common-horizon calls.
    pub final_time_jd_tdb: f64,
    /// Per-survivor final simulation times as TDB Julian dates.
    pub final_times_jd_tdb: Vec<f64>,
    /// Input indices of particles detected inside a collision threshold.
    pub impact_indices: Vec<usize>,
    /// Condition index that detected each corresponding impact.
    pub impact_condition_indices: Vec<usize>,
    /// Barycentric-equatorial states at first in-threshold observation.
    pub impact_states: Vec<[f64; 6]>,
    /// Step-resolution first-observation times as TDB Julian dates.
    pub impact_times_jd_tdb: Vec<f64>,
}

/// Map an adam-core collision-object origin code to the ASSIST ephemeris
/// body constant used for per-step distance checks. Mirrors the body set the
/// Python `assist.Ephem.get_particle` name lookup accepts for the planets
/// plus SUN/MOON.
pub fn map_origin_code_to_assist_body(code: &str) -> Option<i32> {
    match code.to_ascii_uppercase().as_str() {
        "SUN" => Some(ffi::ASSIST_BODY_SUN),
        "MERCURY" => Some(ffi::ASSIST_BODY_MERCURY),
        "VENUS" => Some(ffi::ASSIST_BODY_VENUS),
        "EARTH" => Some(ffi::ASSIST_BODY_EARTH),
        "MOON" => Some(ffi::ASSIST_BODY_MOON),
        "MARS" => Some(ffi::ASSIST_BODY_MARS),
        "JUPITER" => Some(ffi::ASSIST_BODY_JUPITER),
        "SATURN" => Some(ffi::ASSIST_BODY_SATURN),
        "URANUS" => Some(ffi::ASSIST_BODY_URANUS),
        "NEPTUNE" => Some(ffi::ASSIST_BODY_NEPTUNE),
        "PLUTO" => Some(ffi::ASSIST_BODY_PLUTO),
        _ => None,
    }
}

fn build_collision_sim(
    data: &AssistData,
    integrator: IntegratorConfig,
    states_bary_eq: &[[f64; 6]],
    non_gravitational_parameters: &[Option<NonGravParams>],
    t: f64,
    backward: bool,
    dt_override: Option<f64>,
) -> Result<AssistSim, AssistError> {
    let mut sim = Simulation::new()?;
    sim.set_t(t);
    integrator.apply(&mut sim);
    if backward {
        let dt = sim.dt();
        sim.set_dt(-dt);
    }
    if let Some(dt) = dt_override {
        sim.set_dt(dt);
    }
    let mut asim = AssistSim::new(sim, &data.ephem)?;
    let has_non_gravitational_forces = non_gravitational_parameters.iter().any(Option::is_some);
    let forces = if has_non_gravitational_forces {
        ffi::ASSIST_FORCES_DEFAULT | ffi::ASSIST_FORCE_NON_GRAVITATIONAL
    } else {
        ffi::ASSIST_FORCES_DEFAULT
    };
    asim.set_forces(forces);
    for state in states_bary_eq {
        asim.sim_mut()
            .add_test_particle(state[0], state[1], state[2], state[3], state[4], state[5]);
    }
    if let Some(model) = non_gravitational_parameters.iter().flatten().next() {
        apply_nongrav_scalars(&mut asim, model);
        let mut particle_parameters = vec![0.0; 3 * states_bary_eq.len()];
        for (row, parameters) in non_gravitational_parameters.iter().enumerate() {
            if let Some(parameters) = parameters {
                particle_parameters[3 * row] = parameters.a1;
                particle_parameters[3 * row + 1] = parameters.a2;
                particle_parameters[3 * row + 2] = parameters.a3;
            }
        }
        asim.set_particle_params(particle_parameters);
    }
    Ok(asim)
}

impl AssistPropagator {
    /// Same-epoch collision detection mirroring the Python
    /// `adam_assist.ASSISTPropagator._detect_collisions` loop: one REBOUND +
    /// ASSIST simulation carrying every particle, advanced one IAS15 step at
    /// a time; at each step every condition body's barycentric state is read
    /// from the ephemeris and any particle within the condition distance is
    /// recorded as an impact (non-stopping conditions record an event on
    /// every step spent inside the radius, matching legacy). Particles
    /// hitting a stopping condition are dropped: legacy removes them from
    /// the simulation, and because the REBOUND bindings do not expose
    /// removal the simulation is rebuilt from the surviving particles at
    /// the current time and step size, matching the legacy IAS15
    /// reset-on-N-change behavior.
    ///
    /// `states_bary_eq` must already be barycentric equatorial with a shared
    /// TDB epoch; `epoch_jd_tdb` / `final_jd_tdb` are TDB Julian dates
    /// computed by the caller exactly as legacy does (`time.jd()`,
    /// `time.add_days(num_days).jd()`), and `final_jd_tdb < epoch_jd_tdb`
    /// selects backward integration.
    pub fn detect_collisions_same_epoch(
        &self,
        states_bary_eq: &[[f64; 6]],
        non_gravitational_parameters: &[Option<NonGravParams>],
        epoch_jd_tdb: f64,
        final_jd_tdb: f64,
        conditions: &[CollisionConditionSpec],
    ) -> Result<CollisionDetectionOutput, AssistError> {
        self.data.verify_claimed_kernel_identity()?;
        if non_gravitational_parameters.len() != states_bary_eq.len() {
            return Err(AssistError::Other(
                "collision non-gravitational parameter rows must match state rows".to_string(),
            ));
        }
        let ephem = &self.data.ephem;
        let jd_ref = ephem.jd_ref();
        let t0 = epoch_jd_tdb - jd_ref;
        let t_final = final_jd_tdb - jd_ref;
        let backward = t_final < t0;

        let mut output = CollisionDetectionOutput {
            final_time_jd_tdb: epoch_jd_tdb,
            ..CollisionDetectionOutput::default()
        };
        if states_bary_eq.is_empty() {
            return Ok(output);
        }

        let mut asim = build_collision_sim(
            self.data.as_ref(),
            self.integrator,
            states_bary_eq,
            non_gravitational_parameters,
            t0,
            backward,
            None,
        )?;
        let mut active: Vec<usize> = (0..states_bary_eq.len()).collect();
        let mut snapshot: Vec<[f64; 6]> = Vec::with_capacity(active.len());

        loop {
            unsafe {
                ffi::reb_simulation_step(asim.sim_mut().raw_ptr_mut());
            }
            let t = asim.sim().t();
            let past_final = if backward { t <= t_final } else { t >= t_final };

            snapshot.clear();
            snapshot.extend(
                asim.sim()
                    .particles()
                    .iter()
                    .map(|particle| particle_state(*particle)),
            );
            if snapshot.len() < active.len() {
                return Err(AssistError::Other(
                    "collision simulation lost particles".to_string(),
                ));
            }

            let mut remove = vec![false; active.len()];
            for (condition_index, condition) in conditions.iter().enumerate() {
                let body = particle_state(ephem.get_body_state(condition.body, t)?);
                for (slot, &row) in active.iter().enumerate() {
                    let state = snapshot[slot];
                    let dx = state[0] - body[0];
                    let dy = state[1] - body[1];
                    let dz = state[2] - body[2];
                    let distance_km = (dx * dx + dy * dy + dz * dz).sqrt() * KM_PER_AU;
                    if distance_km < condition.distance_km {
                        output.impact_indices.push(row);
                        output.impact_condition_indices.push(condition_index);
                        output.impact_states.push(state);
                        // Step-resolution-limited impact epoch: `t` is the
                        // first IAS15 step at which the particle is inside the
                        // body radius, not the exact crossing time. See the
                        // CollisionDetectionOutput docs.
                        output.impact_times_jd_tdb.push(t + jd_ref);
                        if condition.stopping {
                            remove[slot] = true;
                        }
                    }
                }
            }

            let survivor_slots: Vec<usize> =
                (0..active.len()).filter(|&slot| !remove[slot]).collect();
            if past_final || survivor_slots.is_empty() {
                output.final_time_jd_tdb = t + jd_ref;
                for &slot in &survivor_slots {
                    output.final_indices.push(active[slot]);
                    output.final_states.push(snapshot[slot]);
                    output.final_times_jd_tdb.push(t + jd_ref);
                }
                return Ok(output);
            }
            if survivor_slots.len() < active.len() {
                let dt = asim.sim().dt();
                let survivor_states: Vec<[f64; 6]> =
                    survivor_slots.iter().map(|&slot| snapshot[slot]).collect();
                let survivor_parameters = survivor_slots
                    .iter()
                    .map(|&slot| non_gravitational_parameters[active[slot]].clone())
                    .collect::<Vec<_>>();
                active = survivor_slots.iter().map(|&slot| active[slot]).collect();
                asim = build_collision_sim(
                    self.data.as_ref(),
                    self.integrator,
                    &survivor_states,
                    &survivor_parameters,
                    t,
                    backward,
                    Some(dt),
                )?;
            }
        }
    }
}

fn state_only_output_from_states(states: Vec<[f64; 6]>) -> RowOutput {
    let mut validity = Vec::with_capacity(states.len());
    let mut messages = Vec::with_capacity(states.len());
    let mut failure_codes = Vec::with_capacity(states.len());
    for state in &states {
        let failure_code = if state_is_finite(state) {
            None
        } else {
            Some(PropagationFailureCode::NonFiniteOutputState)
        };
        validity.push(failure_code.is_none());
        messages.push(failure_code.map(assist_failure_message));
        failure_codes.push(failure_code);
    }
    RowOutput {
        states,
        covariance: None,
        covariance_validity: None,
        validity,
        messages,
        backend: Some(BACKEND_NAME.to_string()),
        iterations: vec![None; failure_codes.len()],
        failure_codes,
    }
}

fn state_only_failure_block(
    orbit_index: usize,
    time_indices: Vec<usize>,
    failure_code: Option<PropagationFailureCode>,
    message: String,
) -> AssistOrbitBlock {
    let rows = time_indices.len();
    AssistOrbitBlock {
        orbit_index,
        time_indices,
        states: vec![[f64::NAN; 6]; rows],
        covariance: None,
        covariance_validity: None,
        validity: vec![false; rows],
        messages: vec![Some(message); rows],
        iterations: vec![None; rows],
        failure_codes: vec![failure_code; rows],
    }
}

fn assist_non_gravitational_parameters(
    row: Option<NonGravitationalParametersRow>,
    orbit_id: &str,
) -> PropagationResultValue<Option<NonGravParams>> {
    let Some(row) = row else {
        return Ok(None);
    };
    let a1 = row.a1.unwrap_or(0.0);
    let a2 = row.a2.unwrap_or(0.0);
    let a3 = row.a3.unwrap_or(0.0);
    if ![a1, a2, a3].iter().all(|value| value.is_finite()) {
        return Err(PropagationError::InvalidRequest(format!(
            "Non-finite non-gravitational A1/A2/A3 values for orbit {orbit_id}."
        )));
    }
    if a1 == 0.0 && a2 == 0.0 && a3 == 0.0 {
        return Ok(None);
    }
    // Match adam-core's `marsden_constants_array`: every null shape
    // constant independently takes the asteroid g(r) default. This matters
    // for partially populated source rows as well as the all-null case.
    let aln = row.aln.unwrap_or(1.0);
    let nk = row.nk.unwrap_or(0.0);
    let nm = row.nm.unwrap_or(2.0);
    let nn = row.nn.unwrap_or(5.093);
    let r0 = row.r0.unwrap_or(1.0);
    if ![aln, nk, nm, nn, r0].iter().all(|value| value.is_finite()) || aln <= 0.0 || r0 <= 0.0 {
        return Err(PropagationError::InvalidRequest(format!(
            "Invalid Marsden g(r) constants for orbit {orbit_id}: all values must be finite with ALN > 0 and R0 > 0."
        )));
    }
    Ok(Some(NonGravParams {
        a1,
        a2,
        a3,
        alpha: Some(aln),
        nk: Some(nk),
        nm: Some(nm),
        nn: Some(nn),
        r0: Some(r0),
    }))
}

/// Mutable per-worker ASSIST propagation state implementing adam-core's
/// [`PropagatorShard`] contract.
#[derive(Clone)]
pub struct AssistShard {
    data: Arc<AssistData>,
    integrator: IntegratorConfig,
    compute_stm: bool,
}

impl AssistShard {
    /// Construct a worker shard with shared ephemeris data, IAS15 settings,
    /// and an explicit state-transition-matrix policy.
    pub fn new(data: Arc<AssistData>, integrator: IntegratorConfig, compute_stm: bool) -> Self {
        Self {
            data,
            integrator,
            compute_stm,
        }
    }
}

impl PropagatorShard for AssistShard {
    fn propagate_one(
        &mut self,
        orbit: OrbitRow<'_>,
        times: &[Epoch],
    ) -> PropagationResultValue<RowOutput> {
        verify_claimed_kernel_identity(&self.data)?;
        let covariance_requested = self.compute_stm && orbit.covariance.is_some();
        if !state_is_finite(&orbit.state) {
            return Ok(row_failure_output(
                times.len(),
                covariance_requested,
                Some(PropagationFailureCode::NonFiniteInputState),
                "assist-rs propagation input state was non-finite".to_string(),
            ));
        }

        let non_grav = assist_non_gravitational_parameters(
            orbit.non_gravitational_parameters,
            &orbit.orbit_id.0,
        )?;
        let assist_orbit = match non_grav {
            Some(parameters) => {
                AssistOrbit::with_non_grav(orbit.state, orbit.time.mjd(), parameters)
            }
            None => AssistOrbit::new(orbit.state, orbit.time.mjd()),
        };
        let target_epochs = times.iter().map(|time| time.mjd()).collect::<Vec<_>>();
        let assist_orbits = [assist_orbit];
        let propagated = match assist_propagate(
            &self.data,
            &assist_orbits,
            &target_epochs,
            self.compute_stm,
            Some(1),
            &self.integrator,
        ) {
            Ok(mut values) => values.pop().unwrap_or_default(),
            Err(err) => {
                let (failure_code, message) = classify_assist_error(err)?;
                return Ok(row_failure_output(
                    times.len(),
                    covariance_requested,
                    Some(failure_code),
                    message,
                ));
            }
        };

        if propagated.len() != times.len() {
            return Err(PropagationError::BackendProtocol(format!(
                "assist-rs returned {} rows for {} target epochs",
                propagated.len(),
                times.len()
            )));
        }

        let mut states = Vec::with_capacity(propagated.len());
        let mut validity = Vec::with_capacity(propagated.len());
        let mut messages = Vec::with_capacity(propagated.len());
        let mut failure_codes = Vec::with_capacity(propagated.len());
        let mut covariance_rows =
            covariance_requested.then(|| Vec::with_capacity(propagated.len()));
        let mut covariance_validity =
            covariance_requested.then(|| Vec::with_capacity(propagated.len()));
        let input_covariance = match (covariance_requested, orbit.covariance_valid) {
            (true, true) => orbit.covariance.map(assist_input_covariance),
            _ => None,
        }
        .transpose()?;

        for state in propagated {
            let failure_code = if state_is_finite(&state.state) {
                None
            } else {
                Some(PropagationFailureCode::NonFiniteOutputState)
            };
            states.push(state.state);
            validity.push(failure_code.is_none());
            messages.push(failure_code.map(assist_failure_message));
            failure_codes.push(failure_code);

            if let (Some(rows), Some(row_validity)) =
                (&mut covariance_rows, &mut covariance_validity)
            {
                match input_covariance
                    .as_ref()
                    .and_then(|covariance| covariance.propagate(&state))
                {
                    Some(covariance) => {
                        rows.push(flatten_covariance(covariance));
                        row_validity.push(true);
                    }
                    None => {
                        rows.push([0.0; 36]);
                        row_validity.push(false);
                    }
                }
            }
        }

        Ok(RowOutput {
            states,
            covariance: covariance_rows,
            covariance_validity,
            validity,
            messages,
            backend: Some(BACKEND_NAME.to_string()),
            iterations: vec![None; times.len()],
            failure_codes,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
struct AssistOrbitBlock {
    orbit_index: usize,
    time_indices: Vec<usize>,
    states: Vec<[f64; 6]>,
    covariance: Option<Vec<[f64; 36]>>,
    covariance_validity: Option<Vec<bool>>,
    validity: Vec<bool>,
    messages: Vec<Option<String>>,
    iterations: Vec<Option<usize>>,
    failure_codes: Vec<Option<PropagationFailureCode>>,
}

fn python_default_integrator() -> IntegratorConfig {
    IntegratorConfig {
        initial_dt: Some(1.0e-6),
        min_dt: Some(1.0e-9),
        adaptive_mode: Some(Ias15AdaptiveMode::Global),
        epsilon: Some(1.0e-6),
    }
}

fn integrator_configuration_fingerprint(config: IntegratorConfig) -> String {
    fn float_option(value: Option<f64>) -> String {
        value.map_or_else(
            || "none".to_string(),
            |value| format!("some:{:016x}", value.to_bits()),
        )
    }

    let adaptive_mode = match config.adaptive_mode {
        None => "none",
        Some(Ias15AdaptiveMode::Individual) => "individual",
        Some(Ias15AdaptiveMode::Global) => "global",
        Some(Ias15AdaptiveMode::Prs23) => "prs23",
        Some(Ias15AdaptiveMode::Aarseth85) => "aarseth85",
    };
    let canonical = format!(
        "adam-assist-configuration-v1\nintegrator=ias15\ninitial_dt={}\nmin_dt={}\nadaptive_mode={}\nepsilon={}",
        float_option(config.initial_dt),
        float_option(config.min_dt),
        adaptive_mode,
        float_option(config.epsilon),
    );
    format!("{:x}", Sha256::digest(canonical.as_bytes()))
}

fn rescale_for_assist(
    times: &TimeArray,
    provider: &dyn TimeScaleProvider,
    field: &str,
) -> PropagationResultValue<TimeArray> {
    let rescaled = times.rescale_with_provider(TimeScale::Tdb, provider)?;
    rescaled.validate()?;
    if rescaled.scale != TimeScale::Tdb {
        return Err(PropagationError::InvalidRequest(format!(
            "{field} provider returned {} instead of required tdb",
            rescaled.scale.as_str()
        )));
    }
    if rescaled.len() != times.len() {
        return Err(PropagationError::InvalidRequest(format!(
            "{field} provider changed length from {} to {}",
            times.len(),
            rescaled.len()
        )));
    }
    Ok(rescaled)
}

fn restore_from_assist_scale(
    times_tdb: &TimeArray,
    target_scale: TimeScale,
    provider: &dyn TimeScaleProvider,
    field: &str,
) -> PropagationResultValue<TimeArray> {
    let backend_times_tdb = python_backend_output_times(times_tdb)?;
    let restored = backend_times_tdb.rescale_with_provider(target_scale, provider)?;
    restored.validate()?;
    if restored.scale != target_scale {
        return Err(PropagationError::InvalidRequest(format!(
            "{field} provider returned {} instead of requested {}",
            restored.scale.as_str(),
            target_scale.as_str()
        )));
    }
    if restored.len() != times_tdb.len() {
        return Err(PropagationError::InvalidRequest(format!(
            "{field} provider changed length from {} to {} while restoring public output scale",
            times_tdb.len(),
            restored.len()
        )));
    }
    Ok(restored)
}

fn python_backend_output_times(times_tdb: &TimeArray) -> PropagationResultValue<TimeArray> {
    // Python adam-assist rebuilds propagated timestamps from f64 Julian dates
    // returned to the public table. Preserve that caller-visible nanosecond
    // quantization so UTC outputs match the frozen public-semantics fixture.
    TimeArray::new(
        TimeScale::Tdb,
        times_tdb
            .epochs
            .iter()
            .map(|epoch| {
                let jd = epoch.mjd() + 2_400_000.5;
                epoch_from_mjd(jd - 2_400_000.5)
            })
            .collect(),
    )
    .map_err(PropagationError::from)
}

fn epoch_from_mjd(mjd: f64) -> Epoch {
    let days = mjd.floor() as i64;
    let nanos = ((mjd - days as f64) * NANOS_PER_DAY as f64).round() as i64;
    Epoch::new(days, nanos)
}

fn validate_request_scope(
    request: &PropagationRequest<'_>,
    compute_stm: bool,
) -> PropagationResultValue<()> {
    let coordinates = request.input.coordinates();
    if !matches!(coordinates.frame, Frame::Ecliptic | Frame::Equatorial) {
        return Err(PropagationError::InvalidRequest(format!(
            "AssistPropagator requires ecliptic or equatorial Cartesian input; got frame {}",
            coordinates.frame.as_str()
        )));
    }
    if coordinates.values.cartesian().is_none() {
        return Err(PropagationError::InvalidRequest(
            "AssistPropagator requires Cartesian coordinates".to_string(),
        ));
    }
    coordinates
        .times
        .as_ref()
        .ok_or(PropagationError::MissingOrbitTimes)?;
    for origin in &coordinates.origins.origins {
        if !is_supported_public_origin(origin) {
            return Err(PropagationError::InvalidRequest(format!(
                "AssistPropagator currently supports SUN and SOLAR_SYSTEM_BARYCENTER origins; got {}",
                origin.code()
            )));
        }
    }
    if compute_stm && !is_native_assist_scope(coordinates.frame, &coordinates.origins) {
        return Err(PropagationError::InvalidRequest(
            "AssistPropagator linearized covariance currently requires native SUN/ecliptic input; public covariance frame/origin transforms are not implemented yet"
                .to_string(),
        ));
    }
    Ok(())
}

fn is_native_assist_scope(frame: Frame, origins: &OriginArray) -> bool {
    frame == Frame::Ecliptic && origins.origins.iter().all(is_sun_origin)
}

fn is_supported_public_origin(origin: &OriginId) -> bool {
    is_sun_origin(origin) || is_solar_system_barycenter_origin(origin)
}

fn is_sun_origin(origin: &OriginId) -> bool {
    matches!(origin, OriginId::Naif(10))
        || matches!(origin, OriginId::Named(code) if code.eq_ignore_ascii_case("SUN"))
}

fn is_solar_system_barycenter_origin(origin: &OriginId) -> bool {
    matches!(origin, OriginId::SolarSystemBarycenter | OriginId::Naif(0))
        || matches!(origin, OriginId::Named(code) if code.eq_ignore_ascii_case("SOLAR_SYSTEM_BARYCENTER") || code.eq_ignore_ascii_case("SSB"))
}

fn verify_claimed_kernel_identity(data: &AssistData) -> PropagationResultValue<()> {
    data.verify_claimed_kernel_identity().map_err(|error| {
        PropagationError::Backend(format!(
            "ASSIST kernel provenance verification failed: {error}"
        ))
    })
}

fn normalize_input_states(
    data: &AssistData,
    states: &[[f64; 6]],
    frame: Frame,
    origins: &OriginArray,
    orbit_times_tdb: &TimeArray,
) -> PropagationResultValue<Vec<[f64; 6]>> {
    states
        .iter()
        .copied()
        .enumerate()
        .map(|(row, state)| {
            let origin = &origins.origins[row];
            let sun_bary_eq = if is_solar_system_barycenter_origin(origin) {
                sun_barycentric_equatorial(data, orbit_times_tdb.epochs[row])?
            } else {
                [0.0; 6]
            };
            normalize_state_to_assist_frame(state, frame, origin, sun_bary_eq)
        })
        .collect()
}

fn restore_output_block(
    data: &AssistData,
    frame: Frame,
    origin: &OriginId,
    target_times_tdb: &TimeArray,
    block: &mut AssistOrbitBlock,
) -> PropagationResultValue<()> {
    for (row_offset, state) in block.states.iter_mut().enumerate() {
        let time_index = block.time_indices[row_offset];
        let sun_bary_eq = if is_solar_system_barycenter_origin(origin) {
            sun_barycentric_equatorial(data, target_times_tdb.epochs[time_index])?
        } else {
            [0.0; 6]
        };
        *state = restore_state_from_assist_frame(*state, frame, origin, sun_bary_eq)?;
    }
    Ok(())
}

fn normalize_state_to_assist_frame(
    state: [f64; 6],
    frame: Frame,
    origin: &OriginId,
    sun_bary_eq: [f64; 6],
) -> PropagationResultValue<[f64; 6]> {
    let state_eq = state_to_equatorial(state, frame)?;
    let helio_eq = if is_sun_origin(origin) {
        state_eq
    } else if is_solar_system_barycenter_origin(origin) {
        subtract_state(state_eq, sun_bary_eq)
    } else {
        return Err(PropagationError::InvalidRequest(format!(
            "unsupported ASSIST input origin {}",
            origin.code()
        )));
    };
    Ok(rotate_equatorial_to_ecliptic6(&helio_eq))
}

fn restore_state_from_assist_frame(
    state: [f64; 6],
    frame: Frame,
    origin: &OriginId,
    sun_bary_eq: [f64; 6],
) -> PropagationResultValue<[f64; 6]> {
    let helio_eq = rotate_ecliptic_to_equatorial6(&state);
    let state_eq = if is_sun_origin(origin) {
        helio_eq
    } else if is_solar_system_barycenter_origin(origin) {
        add_state(helio_eq, sun_bary_eq)
    } else {
        return Err(PropagationError::InvalidRequest(format!(
            "unsupported ASSIST output origin {}",
            origin.code()
        )));
    };
    state_from_equatorial(state_eq, frame)
}

fn state_to_equatorial(state: [f64; 6], frame: Frame) -> PropagationResultValue<[f64; 6]> {
    match frame {
        Frame::Equatorial => Ok(state),
        Frame::Ecliptic => Ok(rotate_ecliptic_to_equatorial6(&state)),
        _ => Err(PropagationError::InvalidRequest(format!(
            "AssistPropagator does not support frame {}",
            frame.as_str()
        ))),
    }
}

fn state_from_equatorial(state: [f64; 6], frame: Frame) -> PropagationResultValue<[f64; 6]> {
    match frame {
        Frame::Equatorial => Ok(state),
        Frame::Ecliptic => Ok(rotate_equatorial_to_ecliptic6(&state)),
        _ => Err(PropagationError::InvalidRequest(format!(
            "AssistPropagator does not support frame {}",
            frame.as_str()
        ))),
    }
}

fn sun_barycentric_equatorial(
    data: &AssistData,
    epoch_tdb: Epoch,
) -> PropagationResultValue<[f64; 6]> {
    let t = mjd_tdb_to_assist_time(epoch_tdb.mjd(), data.ephem.jd_ref());
    let sun = data
        .ephem
        .get_body_state(ffi::ASSIST_BODY_SUN, t)
        .map_err(|err| {
            PropagationError::Backend(format!("assist-rs Sun state lookup failed: {err}"))
        })?;
    Ok([sun.x, sun.y, sun.z, sun.vx, sun.vy, sun.vz])
}

fn mjd_tdb_to_assist_time(mjd_tdb: f64, jd_ref: f64) -> f64 {
    (mjd_tdb + 2_400_000.5) - jd_ref
}

fn add_state(left: [f64; 6], right: [f64; 6]) -> [f64; 6] {
    [
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
        left[3] + right[3],
        left[4] + right[4],
        left[5] + right[5],
    ]
}

fn subtract_state(left: [f64; 6], right: [f64; 6]) -> [f64; 6] {
    [
        left[0] - right[0],
        left[1] - right[1],
        left[2] - right[2],
        left[3] - right[3],
        left[4] - right[4],
        left[5] - right[5],
    ]
}

fn normalized_chunk_size(chunk_size: Option<usize>, rows: usize) -> usize {
    let rows = rows.max(1);
    match chunk_size {
        Some(size) => size.max(1).min(rows),
        None => rows.div_ceil(rayon::current_num_threads().max(1)).max(1),
    }
}

fn time_indices_for_policy(
    policy: &EpochPolicy,
    orbit_index: usize,
    times_len: usize,
) -> PropagationResultValue<Vec<usize>> {
    match policy {
        // Preserve the caller's target-epoch order. The public adam_core
        // `Propagator.propagate_orbits` sorts target times ascending *above*
        // this backend (propagator.py: `times = times.sort_by([...])`), and the
        // backend-generic ephemeris pairing relies on this method emitting rows
        // in caller order so propagated states line up row-for-row with the
        // (caller-ordered) observers. Sorting here would break that pairing.
        EpochPolicy::CrossProduct => Ok((0..times_len).collect()),
        EpochPolicy::Pairwise => Ok(vec![orbit_index]),
        EpochPolicy::PerOrbit { .. } => Err(PropagationError::InvalidRequest(
            "PerOrbit epoch policy is not implemented by AssistPropagator".to_string(),
        )),
    }
}

fn sorted_time_indices(time_indices: &[usize], target_times: &TimeArray) -> Vec<usize> {
    let mut sorted = time_indices.to_vec();
    sorted.sort_by(|&left, &right| {
        target_times.epochs[left]
            .mjd()
            .partial_cmp(&target_times.epochs[right].mjd())
            .expect("epoch MJD values are finite")
    });
    sorted
}

/// Map shard output rows (in `sorted_time_indices` order) back to the
/// caller's epoch order (`time_indices`). The emitted block rows follow
/// `time_indices` exactly, which is what the typed `CrossProduct` contract
/// and the backend-generic ephemeris pairing require.
fn reorder_output(
    time_indices: Vec<usize>,
    sorted_time_indices: Vec<usize>,
    orbit_index: usize,
    sorted_output: RowOutput,
) -> PropagationResultValue<AssistOrbitBlock> {
    validate_row_output_lengths(sorted_time_indices.len(), &sorted_output)?;
    let mut states = Vec::with_capacity(time_indices.len());
    let mut covariance = sorted_output
        .covariance
        .as_ref()
        .map(|_| Vec::with_capacity(time_indices.len()));
    let mut covariance_validity = sorted_output
        .covariance_validity
        .as_ref()
        .map(|_| Vec::with_capacity(time_indices.len()));
    let mut validity = Vec::with_capacity(time_indices.len());
    let mut messages = Vec::with_capacity(time_indices.len());
    let mut iterations = Vec::with_capacity(time_indices.len());
    let mut failure_codes = Vec::with_capacity(time_indices.len());

    for &time_index in &time_indices {
        let sorted_position = sorted_time_indices
            .iter()
            .position(|&index| index == time_index)
            .ok_or_else(|| {
                PropagationError::InvalidRequest(
                    "internal time-order mapping did not contain caller epoch".to_string(),
                )
            })?;
        states.push(sorted_output.states[sorted_position]);
        if let Some(values) = &mut covariance {
            values.push(
                sorted_output
                    .covariance
                    .as_ref()
                    .expect("covariance rows are present")[sorted_position],
            );
        }
        if let Some(values) = &mut covariance_validity {
            values.push(
                sorted_output
                    .covariance_validity
                    .as_ref()
                    .expect("covariance validity rows are present")[sorted_position],
            );
        }
        validity.push(sorted_output.validity[sorted_position]);
        messages.push(sorted_output.messages[sorted_position].clone());
        iterations.push(sorted_output.iterations[sorted_position]);
        failure_codes.push(sorted_output.failure_codes[sorted_position]);
    }

    Ok(AssistOrbitBlock {
        orbit_index,
        time_indices,
        states,
        covariance,
        covariance_validity,
        validity,
        messages,
        iterations,
        failure_codes,
    })
}

fn validate_row_output_lengths(expected: usize, output: &RowOutput) -> PropagationResultValue<()> {
    if output.states.len() != expected
        || output.validity.len() != expected
        || output.messages.len() != expected
        || output.iterations.len() != expected
        || output.failure_codes.len() != expected
    {
        return Err(PropagationError::InvalidRequest(
            "assist-rs shard returned inconsistent row lengths".to_string(),
        ));
    }
    if let Some(covariance) = &output.covariance {
        if covariance.len() != expected {
            return Err(PropagationError::InvalidRequest(
                "assist-rs shard returned inconsistent covariance length".to_string(),
            ));
        }
    }
    if let Some(covariance_validity) = &output.covariance_validity {
        if covariance_validity.len() != expected {
            return Err(PropagationError::InvalidRequest(
                "assist-rs shard returned inconsistent covariance validity length".to_string(),
            ));
        }
    }
    Ok(())
}

fn orbit_row<'a>(
    request: &PropagationRequest<'a>,
    states: &'a [[f64; 6]],
    orbit_times: &'a TimeArray,
    covariance: Option<&'a CovarianceBatch>,
    orbit_index: usize,
    include_covariance: bool,
) -> OrbitRow<'a> {
    let covariance_values = if include_covariance {
        covariance.map(|covariance| covariance.row_values(orbit_index))
    } else {
        None
    };
    let covariance_valid = covariance
        .as_ref()
        .is_none_or(|covariance| covariance.is_row_valid(orbit_index));
    OrbitRow {
        index: orbit_index,
        orbit_id: &request.input.orbit_id()[orbit_index],
        object_id: request.input.object_id()[orbit_index].as_ref(),
        variant_id: request
            .input
            .variant_id()
            .and_then(|variant_id| variant_id[orbit_index].as_ref()),
        weight: request
            .input
            .weights()
            .and_then(|weights| weights[orbit_index]),
        weight_cov: request
            .input
            .weights_cov()
            .and_then(|weights_cov| weights_cov[orbit_index]),
        non_gravitational_parameters: request
            .input
            .non_gravitational_parameters()
            .map(|parameters| parameters.row(orbit_index)),
        state: states[orbit_index],
        origin: &request.input.coordinates().origins.origins[orbit_index],
        mu: f64::NAN,
        time: orbit_times.epochs[orbit_index],
        covariance: covariance_values,
        covariance_valid,
    }
}

fn compare_public_output_source_indices(
    orbit_ids: &[OrbitId],
    variant_ids: Option<&[Option<VariantId>]>,
    left_index: usize,
    right_index: usize,
) -> Ordering {
    let left_orbit = orbit_ids[left_index].0.as_str();
    let right_orbit = orbit_ids[right_index].0.as_str();
    let left_variant = variant_ids
        .and_then(|values| values[left_index].as_ref())
        .map(|value| value.0.as_str());
    let right_variant = variant_ids
        .and_then(|values| values[right_index].as_ref())
        .map(|value| value.0.as_str());
    left_orbit
        .cmp(right_orbit)
        .then_with(|| left_variant.cmp(&right_variant))
        // Equal labels can be emitted in chunk/group order. Source index is
        // the deterministic final key shared with ephemeris photometry.
        .then_with(|| left_index.cmp(&right_index))
}

fn ephemeris_options_with_source_associated_photometry(
    orbits: &OrbitBatch,
    options: &EphemerisOptions,
) -> EphemerisOptions {
    let mut associated = options.clone();
    if options.propagation.epoch_policy != EpochPolicy::CrossProduct
        || !options.photometry.predict_magnitude_v
        || options.photometry.h_v.is_none()
        || options.photometry.g.is_none()
    {
        return associated;
    }

    let mut source_orbit_indices = (0..orbits.len()).collect::<Vec<_>>();
    source_orbit_indices.sort_by(|&left, &right| {
        compare_public_output_source_indices(&orbits.orbit_id, None, left, right)
    });
    associated.photometry.h_v = options.photometry.h_v.as_ref().map(|values| {
        if values.len() == orbits.len() {
            source_orbit_indices
                .iter()
                .map(|&index| values[index])
                .collect()
        } else {
            // Preserve Core's structured length validation instead of
            // indexing malformed input in this association adapter.
            values.clone()
        }
    });
    associated.photometry.g = options.photometry.g.as_ref().map(|values| {
        if values.len() == orbits.len() {
            source_orbit_indices
                .iter()
                .map(|&index| values[index])
                .collect()
        } else {
            values.clone()
        }
    });
    associated
}

fn compare_blocks_for_public_output(
    request: &PropagationRequest<'_>,
    left: &AssistOrbitBlock,
    right: &AssistOrbitBlock,
) -> Ordering {
    compare_public_output_source_indices(
        request.input.orbit_id(),
        request.input.variant_id(),
        left.orbit_index,
        right.orbit_index,
    )
}

fn assemble_result(
    request: &PropagationRequest<'_>,
    target_times: &TimeArray,
    blocks: Vec<AssistOrbitBlock>,
) -> PropagationResultValue<PropagationResult> {
    let mut blocks = blocks;
    blocks.sort_by(|left, right| compare_blocks_for_public_output(request, left, right));
    let output_rows = blocks.iter().map(|block| block.states.len()).sum::<usize>();
    let mut orbit_ids = Vec::with_capacity(output_rows);
    let mut object_ids = Vec::with_capacity(output_rows);
    let mut states = Vec::with_capacity(output_rows);
    let mut origins = Vec::with_capacity(output_rows);
    let mut epochs = Vec::with_capacity(output_rows);
    let mut validity = Vec::with_capacity(output_rows);
    let mut convergence = Vec::with_capacity(output_rows);
    let mut variant_ids = request
        .input
        .variant_id()
        .map(|_| Vec::with_capacity(output_rows));
    let mut weights = request
        .input
        .weights()
        .map(|_| Vec::with_capacity(output_rows));
    let mut weights_cov = request
        .input
        .weights_cov()
        .map(|_| Vec::with_capacity(output_rows));
    let output_has_covariance = request.options.covariance == CovariancePropagation::Linearized
        && request.input.coordinates().covariance.is_some();
    let mut covariance_values = output_has_covariance.then(|| Vec::with_capacity(output_rows * 36));
    let mut covariance_validity = output_has_covariance.then(|| Vec::with_capacity(output_rows));
    let input_physical_parameters = request.input.physical_parameters();
    let input_non_gravitational_parameters = request.input.non_gravitational_parameters();
    let mut source_orbit_indices = Vec::with_capacity(output_rows);

    for block in blocks {
        for row_offset in 0..block.states.len() {
            let output_row = states.len();
            let input_time_index = block.time_indices[row_offset];
            source_orbit_indices.push(block.orbit_index);
            orbit_ids.push(request.input.orbit_id()[block.orbit_index].clone());
            object_ids.push(request.input.object_id()[block.orbit_index].clone());
            if let Some(values) = &mut variant_ids {
                values.push(
                    request.input.variant_id().expect("variant ids are present")[block.orbit_index]
                        .clone(),
                );
            }
            if let Some(values) = &mut weights {
                values.push(
                    request
                        .input
                        .weights()
                        .expect("variant weights are present")[block.orbit_index],
                );
            }
            if let Some(values) = &mut weights_cov {
                values.push(
                    request
                        .input
                        .weights_cov()
                        .expect("variant covariance weights are present")[block.orbit_index],
                );
            }
            states.push(block.states[row_offset]);
            origins.push(request.input.coordinates().origins.origins[block.orbit_index].clone());
            epochs.push(target_times.epochs[input_time_index]);
            let row_valid = block.validity[row_offset];
            validity.push(row_valid);
            convergence.push(PropagationConvergence {
                output_row,
                input_orbit_index: block.orbit_index,
                input_time_index,
                status: if row_valid {
                    PropagationConvergenceStatus::Converged
                } else {
                    PropagationConvergenceStatus::Failed
                },
                backend: Some(BACKEND_NAME.to_string()),
                iterations: block.iterations[row_offset],
                failure_code: block.failure_codes[row_offset],
                message: block.messages[row_offset].clone(),
            });
            if let Some(values) = &mut covariance_values {
                let covariance_rows = block.covariance.as_ref().ok_or_else(|| {
                    PropagationError::InvalidRequest(
                        "missing covariance rows in assist-rs output".to_string(),
                    )
                })?;
                values.extend_from_slice(&covariance_rows[row_offset]);
            }
            if let Some(values) = &mut covariance_validity {
                let row_validity = block.covariance_validity.as_ref().ok_or_else(|| {
                    PropagationError::InvalidRequest(
                        "missing covariance validity in assist-rs output".to_string(),
                    )
                })?;
                values.push(row_validity[row_offset]);
            }
        }
    }

    let times = TimeArray::new(target_times.scale, epochs)?;
    let covariance = build_output_covariance(
        request.input.coordinates().covariance.as_ref(),
        covariance_values,
        covariance_validity,
        output_rows,
    )?;
    let coordinates = CoordinateBatch::cartesian(
        states,
        request.input.coordinates().frame,
        OriginArray::new(origins),
        Some(times.clone()),
        covariance,
    )?;
    let variants = match (variant_ids, weights, weights_cov) {
        (Some(variant_ids), Some(weights), Some(weights_cov)) => {
            let variants = OrbitVariantBatch::new(
                orbit_ids.clone(),
                object_ids.clone(),
                variant_ids,
                weights,
                weights_cov,
                coordinates.clone(),
            )?;
            let variants = match input_physical_parameters {
                Some(physical_parameters) => variants
                    .with_physical_parameters(physical_parameters.take(&source_orbit_indices))?,
                None => variants,
            };
            Some(match input_non_gravitational_parameters {
                Some(parameters) => variants
                    .with_non_gravitational_parameters(parameters.take(&source_orbit_indices))?,
                None => variants,
            })
        }
        (None, None, None) => None,
        _ => {
            return Err(PropagationError::InvalidRequest(
                "incomplete variant metadata in assist-rs propagation output".to_string(),
            ));
        }
    };
    let orbits = OrbitBatch::new(orbit_ids, object_ids, coordinates)?;
    let orbits = match input_physical_parameters {
        Some(parameters) => {
            orbits.with_physical_parameters(parameters.take(&source_orbit_indices))?
        }
        None => orbits,
    };
    let orbits = match input_non_gravitational_parameters {
        Some(parameters) => {
            orbits.with_non_gravitational_parameters(parameters.take(&source_orbit_indices))?
        }
        None => orbits,
    };
    Ok(PropagationResult {
        orbits,
        variants,
        times,
        validity: Validity::from_bools(&validity),
        diagnostics: PropagationDiagnostics {
            convergence,
            epoch_order: request.epoch_order.clone(),
        },
    })
}

fn build_output_covariance(
    input: Option<&CovarianceBatch>,
    values: Option<Vec<f64>>,
    row_validity: Option<Vec<bool>>,
    rows: usize,
) -> PropagationResultValue<Option<CovarianceBatch>> {
    let Some(input_covariance) = input else {
        return Ok(None);
    };
    let Some(values) = values else {
        return Ok(None);
    };
    let units = match &input_covariance.units {
        CovarianceUnits::Coordinate(representation) => CovarianceUnits::Coordinate(*representation),
        CovarianceUnits::ObservationAngular2D => CovarianceUnits::ObservationAngular2D,
        CovarianceUnits::Photometry1D => CovarianceUnits::Photometry1D,
        CovarianceUnits::Custom(units) => CovarianceUnits::Custom(units.clone()),
    };
    let covariance = CovarianceBatch::new(rows, 6, values, units)?;
    match row_validity {
        Some(validity) if validity.iter().any(|value| !*value) => Ok(Some(
            covariance.with_row_validity(Validity::from_bools(&validity))?,
        )),
        _ => Ok(Some(covariance)),
    }
}

enum AssistInputCovariance {
    State(Box<[[f64; 6]; 6]>),
    StateAndNongrav(Box<[[f64; 9]; 9]>),
}

impl AssistInputCovariance {
    fn propagate(&self, state: &assist_propagation::PropagatedState) -> Option<[[f64; 6]; 6]> {
        match self {
            Self::State(covariance) => state.propagate_covariance(covariance),
            Self::StateAndNongrav(covariance) => {
                state.propagate_covariance_with_nongrav(covariance)
            }
        }
    }
}

fn assist_input_covariance(values: &[f64]) -> PropagationResultValue<AssistInputCovariance> {
    match values.len() {
        36 => {
            let mut out = [[0.0; 6]; 6];
            for row in 0..6 {
                for col in 0..6 {
                    out[row][col] = values[row * 6 + col];
                }
            }
            Ok(AssistInputCovariance::State(Box::new(out)))
        }
        81 => {
            let mut out = [[0.0; 9]; 9];
            for row in 0..9 {
                for col in 0..9 {
                    out[row][col] = values[row * 9 + col];
                }
            }
            Ok(AssistInputCovariance::StateAndNongrav(Box::new(out)))
        }
        _ => Err(PropagationError::InvalidRequest(format!(
            "expected 36 or 81 covariance values for a Cartesian row, got {}",
            values.len()
        ))),
    }
}

fn flatten_covariance(values: [[f64; 6]; 6]) -> [f64; 36] {
    let mut out = [0.0; 36];
    for row in 0..6 {
        for col in 0..6 {
            out[row * 6 + col] = values[row][col];
        }
    }
    out
}

fn state_is_finite(state: &[f64; 6]) -> bool {
    state.iter().all(|value| value.is_finite())
}

fn classify_assist_error(
    err: AssistError,
) -> PropagationResultValue<(PropagationFailureCode, String)> {
    let message = format!("assist-rs propagation failed: {err}");
    match err {
        AssistError::NoParticles
        | AssistError::CloseEncounter
        | AssistError::Escape
        | AssistError::Collision
        | AssistError::IntegrationFailed(_) => {
            Ok((PropagationFailureCode::IntegratorFailure, message))
        }
        AssistError::EphemerisError(_) | AssistError::Other(_) => {
            Err(PropagationError::Backend(message))
        }
    }
}

fn row_failure_output(
    rows: usize,
    covariance_requested: bool,
    failure_code: Option<PropagationFailureCode>,
    message: String,
) -> RowOutput {
    RowOutput {
        states: vec![[f64::NAN; 6]; rows],
        covariance: covariance_requested.then(|| vec![[0.0; 36]; rows]),
        covariance_validity: covariance_requested.then(|| vec![false; rows]),
        validity: vec![false; rows],
        messages: vec![Some(message); rows],
        backend: Some(BACKEND_NAME.to_string()),
        iterations: vec![None; rows],
        failure_codes: vec![failure_code; rows],
    }
}

fn assist_failure_message(code: PropagationFailureCode) -> String {
    match code {
        PropagationFailureCode::NonFiniteInputState => {
            "assist-rs propagation input state was non-finite".to_string()
        }
        PropagationFailureCode::NonFiniteOutputState => {
            "assist-rs propagation produced a non-finite state".to_string()
        }
        PropagationFailureCode::NonFiniteCovariance => {
            "assist-rs covariance propagation produced a non-finite covariance".to_string()
        }
        PropagationFailureCode::SolverZeroDerivative => {
            "assist-rs propagation reported a zero derivative".to_string()
        }
        PropagationFailureCode::SolverMaxIterations => {
            "assist-rs propagation reached the maximum iteration count".to_string()
        }
        PropagationFailureCode::IntegratorFailure => {
            "assist-rs propagation reported an integration failure".to_string()
        }
    }
}

fn run_with_thread_limit<T, F>(thread_limit: Option<usize>, f: F) -> PropagationResultValue<T>
where
    T: Send,
    F: FnOnce() -> PropagationResultValue<T> + Send,
{
    match thread_limit {
        Some(threads) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|err| PropagationError::ThreadPool(err.to_string()))?;
            pool.install(f)
        }
        None => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_core_rs_coords::propagation::PropagationOptions;
    use adam_core_rs_coords::types::SchemaResult;
    use adam_core_rs_coords::{
        EphemerisOptions, EphemerisPhotometryOptions, ObjectId, ObservatoryCode, SchemaError,
    };
    use serde_json::{json, Value};

    // Local measured residuals against the frozen Python fixture on 2026-05-20:
    // max position 2.220446049250313e-16 AU (33 micrometers), max velocity
    // 1.0408340855860843e-17 AU/day (18 picometers/s). These assertions keep
    // comfortable cross-build headroom while staying far tighter than the prior
    // smoke envelope.
    const ASSIST_FIXTURE_POSITION_TOLERANCE_AU: f64 = 1.0e-14;
    const ASSIST_FIXTURE_VELOCITY_TOLERANCE_AU_PER_DAY: f64 = 1.0e-15;
    const AU_METERS: f64 = 149_597_870_700.0;
    const SECONDS_PER_DAY: f64 = 86_400.0;

    #[derive(Debug, Clone)]
    struct FixtureResidual {
        case_id: String,
        rows: usize,
        max_position_abs_au: f64,
        max_velocity_abs_au_per_day: f64,
        max_time_abs_ns: i64,
    }

    impl FixtureResidual {
        fn max_position_abs_m(&self) -> f64 {
            self.max_position_abs_au * AU_METERS
        }

        fn max_velocity_abs_m_per_s(&self) -> f64 {
            self.max_velocity_abs_au_per_day * AU_METERS / SECONDS_PER_DAY
        }
    }

    struct NoopProvider;

    impl TimeScaleProvider for NoopProvider {
        fn rescale(&self, _times: &TimeArray, _new_scale: TimeScale) -> SchemaResult<TimeArray> {
            Err(SchemaError::InvalidRecordBatch(
                "assist adapter tests should not rescale time".to_string(),
            ))
        }
    }

    fn sample_times(scale: TimeScale) -> TimeArray {
        TimeArray::from_parts(scale, vec![60_010, 60_000], vec![0, NANOS_PER_DAY / 2]).unwrap()
    }

    fn sample_orbits(frame: Frame, origin: OriginId, time_scale: TimeScale) -> OrbitBatch {
        let coordinates = CoordinateBatch::cartesian(
            vec![[1.0, 0.2, 0.1, 0.001, 0.015, 0.0005]],
            frame,
            OriginArray::repeat(origin, 1),
            Some(TimeArray::from_parts(time_scale, vec![60_000], vec![0]).unwrap()),
            None,
        )
        .unwrap();
        OrbitBatch::new(
            vec![OrbitId("orbit-a".to_string())],
            vec![Some(ObjectId("object-a".to_string()))],
            coordinates,
        )
        .unwrap()
    }

    fn sample_orbits_with_ids(ids: &[&str]) -> OrbitBatch {
        let rows = ids.len();
        let coordinates = CoordinateBatch::cartesian(
            (0..rows)
                .map(|row| [1.0 + row as f64, 0.2, 0.1, 0.001, 0.015, 0.0005])
                .collect(),
            Frame::Ecliptic,
            OriginArray::repeat(OriginId::Named("SUN".to_string()), rows),
            Some(TimeArray::from_parts(TimeScale::Tdb, vec![60_000; rows], vec![0; rows]).unwrap()),
            None,
        )
        .unwrap();
        OrbitBatch::new(
            ids.iter().map(|id| OrbitId((*id).to_string())).collect(),
            ids.iter()
                .map(|_| Some(ObjectId("shared-object".to_string())))
                .collect(),
            coordinates,
        )
        .unwrap()
    }

    fn photometry_options(
        policy: EpochPolicy,
        h_v: Vec<Option<f64>>,
        g: Vec<Option<f64>>,
    ) -> EphemerisOptions {
        EphemerisOptions {
            propagation: PropagationOptions {
                epoch_policy: policy,
                ..PropagationOptions::default()
            },
            photometry: EphemerisPhotometryOptions {
                predict_magnitude_v: true,
                predict_phase_angle: true,
                h_v: Some(h_v),
                g: Some(g),
            },
            ..EphemerisOptions::default()
        }
    }

    fn assert_state_close(actual: &[f64; 6], expected: &[f64; 6]) {
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(left.is_finite(), "actual state is non-finite: {actual:?}");
            assert!(
                right.is_finite(),
                "expected state is non-finite: {expected:?}"
            );
            assert!((left - right).abs() < 1.0e-14, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn ephemeris_photometry_tracks_unsorted_source_orbits_in_public_output_order() {
        let orbits = sample_orbits_with_ids(&["orbit-z", "orbit-a", "orbit-m"]);
        let options = photometry_options(
            EpochPolicy::CrossProduct,
            vec![Some(20.0), None, Some(18.0)],
            vec![Some(0.45), None, Some(0.05)],
        );

        let associated = ephemeris_options_with_source_associated_photometry(&orbits, &options);

        assert_eq!(
            associated.photometry.h_v,
            Some(vec![None, Some(18.0), Some(20.0)])
        );
        assert_eq!(
            associated.photometry.g,
            Some(vec![None, Some(0.05), Some(0.45)])
        );
        assert_eq!(
            options.photometry.h_v,
            Some(vec![Some(20.0), None, Some(18.0)]),
            "association must not mutate caller options"
        );
    }

    #[test]
    fn ephemeris_photometry_association_is_stable_for_sorted_and_duplicate_ids() {
        let sorted = sample_orbits_with_ids(&["orbit-a", "orbit-m", "orbit-z"]);
        let sorted_options = photometry_options(
            EpochPolicy::CrossProduct,
            vec![Some(17.0), Some(18.0), Some(19.0)],
            vec![Some(0.1), Some(0.2), Some(0.3)],
        );
        assert_eq!(
            ephemeris_options_with_source_associated_photometry(&sorted, &sorted_options),
            sorted_options
        );

        let duplicates = sample_orbits_with_ids(&["orbit-z", "orbit-a", "orbit-a"]);
        let duplicate_options = photometry_options(
            EpochPolicy::CrossProduct,
            vec![Some(19.0), Some(17.0), Some(18.0)],
            vec![Some(0.3), Some(0.1), Some(0.2)],
        );
        let associated =
            ephemeris_options_with_source_associated_photometry(&duplicates, &duplicate_options);
        assert_eq!(
            associated.photometry.h_v,
            Some(vec![Some(17.0), Some(18.0), Some(19.0)])
        );
        assert_eq!(
            associated.photometry.g,
            Some(vec![Some(0.1), Some(0.2), Some(0.3)])
        );
    }

    #[test]
    fn ephemeris_photometry_association_preserves_pairwise_and_invalid_inputs() {
        let orbits = sample_orbits_with_ids(&["orbit-z", "orbit-a"]);
        let pairwise = photometry_options(
            EpochPolicy::Pairwise,
            vec![Some(19.0), Some(17.0)],
            vec![Some(0.3), Some(0.1)],
        );
        assert_eq!(
            ephemeris_options_with_source_associated_photometry(&orbits, &pairwise),
            pairwise
        );

        let invalid = photometry_options(
            EpochPolicy::CrossProduct,
            vec![Some(19.0)],
            vec![Some(0.3), Some(0.1)],
        );
        let associated = ephemeris_options_with_source_associated_photometry(&orbits, &invalid);
        assert_eq!(associated.photometry.h_v, invalid.photometry.h_v);
        assert_eq!(associated.photometry.g, Some(vec![Some(0.1), Some(0.3)]));

        let mut no_magnitude = photometry_options(
            EpochPolicy::CrossProduct,
            vec![Some(19.0), Some(17.0)],
            vec![Some(0.3), Some(0.1)],
        );
        no_magnitude.photometry.predict_magnitude_v = false;
        assert_eq!(
            ephemeris_options_with_source_associated_photometry(&orbits, &no_magnitude),
            no_magnitude,
            "unused photometry columns must not trigger source-order remapping"
        );
    }

    #[test]
    fn public_output_order_preserves_variant_priority_then_source_index() {
        let orbit_ids = vec![
            OrbitId("duplicate".to_string()),
            OrbitId("duplicate".to_string()),
            OrbitId("duplicate".to_string()),
        ];
        let variant_ids = vec![
            Some(VariantId("v1".to_string())),
            Some(VariantId("v0".to_string())),
            Some(VariantId("v0".to_string())),
        ];
        let mut indices = vec![2, 0, 1];
        indices.sort_by(|&left, &right| {
            compare_public_output_source_indices(&orbit_ids, Some(&variant_ids), left, right)
        });
        assert_eq!(indices, vec![1, 2, 0]);
    }

    #[test]
    fn python_public_integrator_defaults_are_used() {
        let config = python_default_integrator();
        assert_eq!(config.initial_dt, Some(1.0e-6));
        assert_eq!(config.min_dt, Some(1.0e-9));
        assert_eq!(config.adaptive_mode, Some(Ias15AdaptiveMode::Global));
        assert_eq!(config.epsilon, Some(1.0e-6));
    }

    #[test]
    fn configuration_fingerprint_is_complete_and_bit_canonical() {
        let defaults = python_default_integrator();
        assert_eq!(
            integrator_configuration_fingerprint(defaults),
            "a41a7bec3265e1dded511415b0991eb838f207230b1fd0a50cfcc4ac743aa70f"
        );
        for changed in [
            IntegratorConfig {
                initial_dt: Some(2.0e-6),
                ..defaults
            },
            IntegratorConfig {
                min_dt: Some(2.0e-9),
                ..defaults
            },
            IntegratorConfig {
                adaptive_mode: Some(Ias15AdaptiveMode::Individual),
                ..defaults
            },
            IntegratorConfig {
                epsilon: Some(2.0e-6),
                ..defaults
            },
        ] {
            assert_ne!(
                integrator_configuration_fingerprint(defaults),
                integrator_configuration_fingerprint(changed)
            );
        }
    }

    #[test]
    #[ignore = "live public-API fingerprint test requires ASSIST kernel data"]
    fn public_configuration_fingerprint_changes_for_every_ias15_field() {
        let defaults = live_propagator_from_env();
        let default_integrator = defaults.integrator();
        let default_fingerprint = defaults.configuration_fingerprint();
        assert_eq!(
            default_fingerprint,
            "a41a7bec3265e1dded511415b0991eb838f207230b1fd0a50cfcc4ac743aa70f"
        );
        for changed in [
            IntegratorConfig {
                initial_dt: Some(2.0e-6),
                ..default_integrator
            },
            IntegratorConfig {
                min_dt: Some(2.0e-9),
                ..default_integrator
            },
            IntegratorConfig {
                adaptive_mode: Some(Ias15AdaptiveMode::Individual),
                ..default_integrator
            },
            IntegratorConfig {
                epsilon: Some(2.0e-6),
                ..default_integrator
            },
        ] {
            let changed = AssistPropagator::with_integrator(Arc::clone(defaults.data()), changed);
            assert_ne!(changed.configuration_fingerprint(), default_fingerprint);
        }
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "live retained-handle capsule contract requires ASSIST kernel data"]
    fn retained_capsule_keeps_identity_but_callbacks_and_new_capsules_reject_tamper() {
        let (planets_source, asteroids_source) = live_kernel_paths();
        let directory = std::env::temp_dir().join(format!(
            "adam-assist-retained-capsule-{}",
            std::process::id()
        ));
        if directory.exists() {
            std::fs::remove_dir_all(&directory).unwrap();
        }
        std::fs::create_dir_all(&directory).unwrap();
        let planets = directory.join("planets.bsp");
        let asteroids = directory.join("asteroids.bsp");
        std::fs::copy(&planets_source, &planets)
            .expect("failed to make a private planetary-kernel copy");
        std::fs::copy(&asteroids_source, &asteroids)
            .expect("failed to make a private small-body-kernel copy");

        let assist = AssistPropagator::from_paths(&planets, &asteroids).unwrap();
        let fingerprint = assist.data_fingerprint().unwrap().to_string();
        let retained = assist.external_propagator().unwrap();
        let retained_data_fingerprint = retained
            .external()
            .data_fingerprint()
            .expect("external provider data fingerprint")
            .to_string();
        let retained_configuration_fingerprint = retained
            .external()
            .configuration_fingerprint()
            .expect("external provider configuration fingerprint")
            .to_string();
        assert_eq!(retained_data_fingerprint, fingerprint);

        // Rename preserves the exact inode/bytes mapped by ASSIST; replacing
        // only the canonical path cannot mutate that loaded handle.
        let loaded_planets = directory.join("planets.loaded.bsp");
        std::fs::rename(&planets, &loaded_planets).unwrap();
        std::fs::write(&planets, b"tampered kernel path").unwrap();

        assert_eq!(
            retained.external().data_fingerprint(),
            Some(retained_data_fingerprint.as_str())
        );
        assert_eq!(
            retained.external().configuration_fingerprint(),
            Some(retained_configuration_fingerprint.as_str())
        );
        let new_adapter_error = match assist.external_propagator() {
            Ok(_) => panic!("tampered kernel path unexpectedly produced a new adapter"),
            Err(error) => error.to_string(),
        };
        assert!(
            new_adapter_error.contains("mapping identity changed")
                || new_adapter_error.contains("kernel bytes changed"),
            "{new_adapter_error}"
        );

        let orbits = sample_orbits(
            Frame::Ecliptic,
            OriginId::Named("SUN".to_string()),
            TimeScale::Tdb,
        );
        let targets = TimeArray::from_parts(TimeScale::Tdb, vec![60_010], vec![0]).unwrap();
        let request =
            PropagationRequest::new(&orbits, &targets, PropagationOptions::default()).unwrap();
        let callback_error = assist.propagate(&request, &NoopProvider).unwrap_err();
        assert!(
            matches!(callback_error, PropagationError::Backend(message) if message.contains("kernel provenance verification failed"))
        );

        std::fs::remove_file(&planets).unwrap();
        std::fs::rename(&loaded_planets, &planets).unwrap();
        assert_eq!(assist.data_fingerprint().unwrap(), fingerprint);
        assist.external_propagator().unwrap();

        drop(retained);
        drop(assist);
        std::fs::remove_file(planets).unwrap();
        std::fs::remove_file(asteroids).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn partial_marsden_constants_fill_asteroid_defaults_per_field() {
        let parameters = assist_non_gravitational_parameters(
            Some(NonGravitationalParametersRow {
                a1: Some(1.0e-9),
                a2: None,
                a3: None,
                aln: Some(0.25),
                nk: None,
                nm: None,
                nn: Some(4.0),
                r0: None,
            }),
            "partial",
        )
        .unwrap()
        .unwrap();

        assert_eq!(parameters.a1, 1.0e-9);
        assert_eq!(parameters.a2, 0.0);
        assert_eq!(parameters.a3, 0.0);
        assert_eq!(parameters.alpha, Some(0.25));
        assert_eq!(parameters.nk, Some(0.0));
        assert_eq!(parameters.nm, Some(2.0));
        assert_eq!(parameters.nn, Some(4.0));
        assert_eq!(parameters.r0, Some(1.0));
    }

    #[test]
    fn extended_linearized_covariance_routes_through_nongrav_partials() {
        let mut values = vec![0.0; 81];
        for index in 0..9 {
            values[index * 9 + index] = 1.0;
        }
        let covariance = assist_input_covariance(&values).unwrap();

        let mut stm = [[0.0; 6]; 6];
        for (index, row) in stm.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        let mut nongrav_partials = [[0.0; 3]; 6];
        for (index, row) in nongrav_partials.iter_mut().take(3).enumerate() {
            row[index] = 1.0;
        }
        let state = assist_propagation::PropagatedState {
            state: [0.0; 6],
            epoch: 0.0,
            stm: Some(stm),
            nongrav_partials: Some(nongrav_partials),
        };

        let propagated = covariance.propagate(&state).unwrap();
        for (index, row) in propagated.iter().enumerate() {
            assert_eq!(row[index], if index < 3 { 2.0 } else { 1.0 });
        }
    }

    #[test]
    fn public_origin_helpers_accept_sun_and_ssb_only() {
        assert!(is_sun_origin(&OriginId::Named("SUN".to_string())));
        assert!(is_sun_origin(&OriginId::Named("sun".to_string())));
        assert!(is_sun_origin(&OriginId::Naif(10)));
        assert!(!is_sun_origin(&OriginId::SolarSystemBarycenter));
        assert!(is_solar_system_barycenter_origin(
            &OriginId::SolarSystemBarycenter
        ));
        assert!(is_solar_system_barycenter_origin(&OriginId::Naif(0)));
        assert!(is_solar_system_barycenter_origin(&OriginId::Named(
            "SOLAR_SYSTEM_BARYCENTER".to_string()
        )));
        assert!(is_solar_system_barycenter_origin(&OriginId::Named(
            "ssb".to_string()
        )));
        assert!(!is_supported_public_origin(&OriginId::Named(
            "EARTH".to_string()
        )));
    }

    #[test]
    fn native_sun_ecliptic_normalization_is_identity() {
        let state = [1.0, 0.2, -0.1, 0.001, 0.015, -0.0005];
        let origin = OriginId::Named("SUN".to_string());
        let normalized =
            normalize_state_to_assist_frame(state, Frame::Ecliptic, &origin, [0.0; 6]).unwrap();
        let restored =
            restore_state_from_assist_frame(normalized, Frame::Ecliptic, &origin, [0.0; 6])
                .unwrap();
        assert_state_close(&normalized, &state);
        assert_state_close(&restored, &state);
    }

    #[test]
    fn ssb_equatorial_normalization_restores_public_state() {
        let helio_ecliptic = [1.0, 0.2, -0.1, 0.001, 0.015, -0.0005];
        let sun_bary_eq = [0.004, -0.002, 0.001, 0.00001, -0.00002, 0.00003];
        let origin = OriginId::SolarSystemBarycenter;
        let public_state = restore_state_from_assist_frame(
            helio_ecliptic,
            Frame::Equatorial,
            &origin,
            sun_bary_eq,
        )
        .unwrap();
        let normalized =
            normalize_state_to_assist_frame(public_state, Frame::Equatorial, &origin, sun_bary_eq)
                .unwrap();
        assert_state_close(&normalized, &helio_ecliptic);
    }

    #[test]
    fn rescale_for_assist_accepts_utc_without_provider() {
        let utc = TimeArray::from_parts(TimeScale::Utc, vec![60_000], vec![0]).unwrap();
        let tdb = rescale_for_assist(&utc, &NoopProvider, "target times").unwrap();
        assert_eq!(tdb.scale, TimeScale::Tdb);
        assert_eq!(tdb.len(), utc.len());
    }

    #[test]
    fn request_scope_accepts_public_time_origin_and_frame_semantics() {
        let orbits = sample_orbits(
            Frame::Equatorial,
            OriginId::SolarSystemBarycenter,
            TimeScale::Utc,
        );
        let targets = TimeArray::from_parts(TimeScale::Utc, vec![60_010], vec![0]).unwrap();
        let request = PropagationRequest::new(
            &orbits,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        validate_request_scope(&request, false).unwrap();
    }

    #[test]
    fn request_scope_rejects_unsupported_origins() {
        let orbits = sample_orbits(
            Frame::Ecliptic,
            OriginId::Named("EARTH".to_string()),
            TimeScale::Tdb,
        );
        let targets = TimeArray::from_parts(TimeScale::Tdb, vec![60_010], vec![0]).unwrap();
        let request = PropagationRequest::new(
            &orbits,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        let err = validate_request_scope(&request, false).unwrap_err();
        assert!(
            matches!(err, PropagationError::InvalidRequest(message) if message.contains("SUN and SOLAR_SYSTEM_BARYCENTER"))
        );
    }

    #[test]
    fn request_scope_rejects_unsupported_frames() {
        let orbits = sample_orbits(
            Frame::Itrf93,
            OriginId::Named("SUN".to_string()),
            TimeScale::Tdb,
        );
        let targets = TimeArray::from_parts(TimeScale::Tdb, vec![60_010], vec![0]).unwrap();
        let request = PropagationRequest::new(
            &orbits,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        let err = validate_request_scope(&request, false).unwrap_err();
        assert!(
            matches!(err, PropagationError::InvalidRequest(message) if message.contains("ecliptic or equatorial"))
        );
    }

    #[test]
    fn sorted_time_indices_order_by_mjd() {
        let times = sample_times(TimeScale::Tdb);
        let indices = vec![0, 1];
        let sorted = sorted_time_indices(&indices, &times);
        assert_eq!(sorted, vec![1, 0]);
    }

    #[test]
    fn restored_assist_output_times_match_python_jd_roundtrip() {
        let utc = TimeArray::from_parts(TimeScale::Utc, vec![60_001, 60_002], vec![0, 0]).unwrap();
        let tdb = rescale_for_assist(&utc, &NoopProvider, "target times").unwrap();
        let restored =
            restore_from_assist_scale(&tdb, TimeScale::Utc, &NoopProvider, "target times").unwrap();
        assert_eq!(
            restored.epochs,
            vec![Epoch::new(60_001, 17_512), Epoch::new(60_002, 380)]
        );
    }

    #[test]
    fn assemble_result_tie_breaks_duplicate_orbit_ids_by_source_index() {
        let orbits = sample_orbits_with_ids(&["duplicate", "duplicate", "other"]);
        let targets = TimeArray::from_parts(TimeScale::Tdb, vec![60_001], vec![0]).unwrap();
        let request = PropagationRequest::new(
            &orbits,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        let block = |orbit_index: usize| AssistOrbitBlock {
            orbit_index,
            time_indices: vec![0],
            states: vec![[orbit_index as f64 + 10.0, 0.0, 0.0, 0.0, 0.01, 0.0]],
            covariance: None,
            covariance_validity: None,
            validity: vec![true],
            messages: vec![None],
            iterations: vec![None],
            failure_codes: vec![None],
        };

        // Model same-epoch grouping emission where the later duplicate block
        // arrives before the earlier duplicate source row.
        let result =
            assemble_result(&request, &targets, vec![block(2), block(1), block(0)]).unwrap();

        assert_eq!(
            result
                .orbits
                .coordinates
                .values
                .cartesian()
                .unwrap()
                .iter()
                .map(|state| state[0])
                .collect::<Vec<_>>(),
            vec![10.0, 11.0, 12.0]
        );
        assert_eq!(
            result
                .diagnostics
                .convergence
                .iter()
                .map(|row| row.input_orbit_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn assemble_result_sorts_public_output_by_orbit_variant_and_time() {
        let coordinates = CoordinateBatch::cartesian(
            vec![
                [1.0, 0.0, 0.0, 0.0, 0.01, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.02, 0.0],
            ],
            Frame::Ecliptic,
            OriginArray::repeat(OriginId::Named("SUN".to_string()), 2),
            Some(TimeArray::from_parts(TimeScale::Tdb, vec![60_000, 60_000], vec![0, 0]).unwrap()),
            None,
        )
        .unwrap();
        let variants = OrbitVariantBatch::new(
            vec![
                OrbitId("orbit-b".to_string()),
                OrbitId("orbit-a".to_string()),
            ],
            vec![None, None],
            vec![
                Some(VariantId("v1".to_string())),
                Some(VariantId("v0".to_string())),
            ],
            vec![Some(1.0), Some(2.0)],
            vec![Some(1.0), Some(2.0)],
            coordinates,
        )
        .unwrap();
        let targets =
            TimeArray::from_parts(TimeScale::Tdb, vec![60_002, 60_001], vec![0, 0]).unwrap();
        let request = PropagationRequest::new_variants(
            &variants,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        let block_b = AssistOrbitBlock {
            orbit_index: 0,
            time_indices: vec![1, 0],
            states: vec![
                [2.1, 0.0, 0.0, 0.0, 0.02, 0.0],
                [2.2, 0.0, 0.0, 0.0, 0.02, 0.0],
            ],
            covariance: None,
            covariance_validity: None,
            validity: vec![true, true],
            messages: vec![None, None],
            iterations: vec![None, None],
            failure_codes: vec![None, None],
        };
        let block_a = AssistOrbitBlock {
            orbit_index: 1,
            time_indices: vec![1, 0],
            states: vec![
                [1.1, 0.0, 0.0, 0.0, 0.01, 0.0],
                [1.2, 0.0, 0.0, 0.0, 0.01, 0.0],
            ],
            covariance: None,
            covariance_validity: None,
            validity: vec![true, true],
            messages: vec![None, None],
            iterations: vec![None, None],
            failure_codes: vec![None, None],
        };
        let result = assemble_result(&request, &targets, vec![block_b, block_a]).unwrap();
        let out = result.variants.unwrap();
        assert_eq!(
            out.orbit_id
                .iter()
                .map(|value| value.0.as_str())
                .collect::<Vec<_>>(),
            vec!["orbit-a", "orbit-a", "orbit-b", "orbit-b"]
        );
        assert_eq!(
            out.variant_id
                .iter()
                .map(|value| value.as_ref().map(|id| id.0.as_str()))
                .collect::<Vec<_>>(),
            vec![Some("v0"), Some("v0"), Some("v1"), Some("v1")]
        );
        assert_eq!(
            out.coordinates
                .times
                .as_ref()
                .unwrap()
                .epochs
                .iter()
                .map(|epoch| epoch.days)
                .collect::<Vec<_>>(),
            vec![60_001, 60_002, 60_001, 60_002]
        );
    }

    #[test]
    fn assemble_result_preserves_variant_metadata() {
        let coordinates = CoordinateBatch::cartesian(
            vec![[1.0, 0.0, 0.0, 0.0, 0.01, 0.0]],
            Frame::Ecliptic,
            OriginArray::repeat(OriginId::Named("SUN".to_string()), 1),
            Some(TimeArray::from_parts(TimeScale::Tdb, vec![60_000], vec![0]).unwrap()),
            None,
        )
        .unwrap();
        let variants = OrbitVariantBatch::new(
            vec![OrbitId("orbit-a".to_string())],
            vec![None],
            vec![Some(VariantId("v0".to_string()))],
            vec![Some(1.0)],
            vec![Some(1.0)],
            coordinates,
        )
        .unwrap();
        let targets = TimeArray::from_parts(TimeScale::Tdb, vec![60_010], vec![0]).unwrap();
        let request = PropagationRequest::new_variants(
            &variants,
            &targets,
            PropagationOptions {
                covariance: CovariancePropagation::None,
                ..PropagationOptions::default()
            },
        )
        .unwrap();
        let block = AssistOrbitBlock {
            orbit_index: 0,
            time_indices: vec![0],
            states: vec![[1.1, 0.0, 0.0, 0.0, 0.01, 0.0]],
            covariance: None,
            covariance_validity: None,
            validity: vec![true],
            messages: vec![None],
            iterations: vec![None],
            failure_codes: vec![None],
        };
        let result = assemble_result(&request, &targets, vec![block]).unwrap();
        let out = result.variants.unwrap();
        assert_eq!(out.variant_id[0].as_ref().unwrap().0, "v0");
        assert_eq!(out.weights[0], Some(1.0));
        assert!(result.validity.is_valid(0));
    }

    #[test]
    fn default_chunk_size_uses_rows_per_rayon_thread() {
        let rows: usize = 25;
        let expected = rows.div_ceil(rayon::current_num_threads().max(1));
        assert_eq!(normalized_chunk_size(None, rows), expected.max(1));
        assert_eq!(normalized_chunk_size(Some(0), rows), 1);
        assert_eq!(normalized_chunk_size(Some(100), rows), rows);
    }

    #[test]
    fn per_orbit_epoch_policy_fails_loudly() {
        let err = time_indices_for_policy(
            &EpochPolicy::PerOrbit {
                indices: vec![0].into_boxed_slice(),
            },
            0,
            1,
        )
        .unwrap_err();
        assert!(
            matches!(err, PropagationError::InvalidRequest(message) if message.contains("PerOrbit"))
        );
    }

    #[test]
    fn assist_setup_errors_fail_loudly() {
        let err =
            classify_assist_error(AssistError::Other("missing kernels".to_string())).unwrap_err();
        assert!(
            matches!(err, PropagationError::Backend(message) if message.contains("missing kernels"))
        );
    }

    #[test]
    fn assist_integration_errors_are_row_failures() {
        let (code, message) = classify_assist_error(AssistError::Collision).unwrap();
        assert_eq!(code, PropagationFailureCode::IntegratorFailure);
        assert!(message.contains("collision"));
    }

    fn fixture() -> Value {
        serde_json::from_str(include_str!(
            "../testdata/assist_public_semantics_fixture_2026-05-20.json"
        ))
        .expect("fixture JSON must parse")
    }

    /// Kernel paths for live tests. The historical env vars remain explicit
    /// overrides; otherwise the published adam-core kernel-data resolver finds
    /// the files (installed-Python probe, cache, or checksummed PyPI fetch).
    fn live_kernel_paths() -> (String, String) {
        let resolver = adam_core_rs_kernel_data::Resolver::from_env();
        let resolve = |var: &str, id: &str| {
            std::env::var(var).unwrap_or_else(|_| {
                resolver
                    .resolve(id)
                    .unwrap_or_else(|error| {
                        panic!("failed to resolve {id} kernel ({error}); set {var} to override")
                    })
                    .display()
                    .to_string()
            })
        };
        (
            resolve("ADAM_CORE_RS_ASSIST_PLANETS_PATH", "de440"),
            resolve("ADAM_CORE_RS_ASSIST_ASTEROIDS_PATH", "sb441_n16"),
        )
    }

    fn live_propagator_from_env() -> AssistPropagator {
        let (planets, asteroids) = live_kernel_paths();
        AssistPropagator::from_paths(planets, asteroids)
            .expect("failed to load ASSIST ephemeris kernels")
    }

    fn json_array<'a>(value: &'a Value, field: &str) -> &'a Vec<Value> {
        value
            .get(field)
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("fixture field {field} must be an array"))
    }

    fn json_string_array(value: &Value, field: &str) -> Vec<String> {
        json_array(value, field)
            .iter()
            .map(|item| {
                item.as_str()
                    .expect("fixture value must be a string")
                    .to_string()
            })
            .collect()
    }

    fn json_optional_string_array(value: &Value, field: &str) -> Vec<Option<String>> {
        json_array(value, field)
            .iter()
            .map(|item| item.as_str().map(str::to_string))
            .collect()
    }

    fn json_optional_f64_array(value: &Value, field: &str) -> Vec<Option<f64>> {
        json_array(value, field).iter().map(Value::as_f64).collect()
    }

    fn json_time_array(value: &Value) -> TimeArray {
        let scale = TimeScale::parse(
            value
                .get("scale")
                .and_then(Value::as_str)
                .expect("fixture time must have scale"),
        )
        .unwrap();
        let days = json_array(value, "days")
            .iter()
            .map(|item| item.as_i64().expect("fixture day must be i64"))
            .collect::<Vec<_>>();
        let nanos = json_array(value, "nanos")
            .iter()
            .map(|item| item.as_i64().expect("fixture nanos must be i64"))
            .collect::<Vec<_>>();
        TimeArray::from_parts(scale, days, nanos).unwrap()
    }

    fn json_states(value: &Value) -> Vec<[f64; 6]> {
        json_array(value, "values")
            .iter()
            .map(|row| {
                let row = row.as_array().expect("state row must be an array");
                assert_eq!(row.len(), 6);
                [
                    row[0].as_f64().unwrap(),
                    row[1].as_f64().unwrap(),
                    row[2].as_f64().unwrap(),
                    row[3].as_f64().unwrap(),
                    row[4].as_f64().unwrap(),
                    row[5].as_f64().unwrap(),
                ]
            })
            .collect()
    }

    fn finite_spherical_residual(
        actual_states: &[[f64; 6]],
        expected_states: &[[f64; 6]],
        case_id: &str,
    ) -> (f64, [f64; 6]) {
        assert_eq!(actual_states.len(), expected_states.len(), "{case_id} rows");
        let mut max_abs = 0.0_f64;
        let mut per_axis = [0.0_f64; 6];
        for (actual, expected) in actual_states.iter().zip(expected_states.iter()) {
            assert!(
                actual.iter().all(|value| value.is_finite()),
                "{case_id} actual spherical state is non-finite: {actual:?}"
            );
            assert!(
                expected.iter().all(|value| value.is_finite()),
                "{case_id} expected spherical state is non-finite: {expected:?}"
            );
            for axis in 0..6 {
                let diff = (actual[axis] - expected[axis]).abs();
                assert!(
                    diff.is_finite(),
                    "{case_id} spherical residual axis {axis} is non-finite"
                );
                per_axis[axis] = per_axis[axis].max(diff);
                max_abs = max_abs.max(diff);
            }
        }
        (max_abs, per_axis)
    }

    #[test]
    #[should_panic(expected = "actual spherical state is non-finite")]
    fn all_nan_ephemeris_output_cannot_pass_residual_gate() {
        finite_spherical_residual(&[[f64::NAN; 6]], &[[0.0; 6]], "all-nan-control");
    }

    fn json_cartesian_coordinates(value: &Value) -> CoordinateBatch {
        let frame = Frame::parse(
            value
                .get("frame")
                .and_then(Value::as_str)
                .expect("coordinates must have frame"),
        )
        .unwrap();
        let origins = OriginArray::new(
            json_string_array(value, "origin_codes")
                .into_iter()
                .map(OriginId::from_code)
                .collect(),
        );
        CoordinateBatch::cartesian(
            json_states(value),
            frame,
            origins,
            Some(json_time_array(
                value.get("time").expect("coordinates must have time"),
            )),
            None,
        )
        .unwrap()
    }

    fn json_orbits(value: &Value) -> OrbitBatch {
        OrbitBatch::new(
            json_string_array(value, "orbit_id")
                .into_iter()
                .map(OrbitId)
                .collect(),
            json_optional_string_array(value, "object_id")
                .into_iter()
                .map(|item| item.map(ObjectId))
                .collect(),
            json_cartesian_coordinates(value.get("coordinates").unwrap()),
        )
        .unwrap()
    }

    fn json_variants(value: &Value) -> OrbitVariantBatch {
        OrbitVariantBatch::new(
            json_string_array(value, "orbit_id")
                .into_iter()
                .map(OrbitId)
                .collect(),
            json_optional_string_array(value, "object_id")
                .into_iter()
                .map(|item| item.map(ObjectId))
                .collect(),
            json_optional_string_array(value, "variant_id")
                .into_iter()
                .map(|item| item.map(VariantId))
                .collect(),
            json_optional_f64_array(value, "weights"),
            json_optional_f64_array(value, "weights_cov"),
            json_cartesian_coordinates(value.get("coordinates").unwrap()),
        )
        .unwrap()
    }

    fn assert_string_column(actual: &[String], expected: &[String], label: &str) {
        assert_eq!(actual, expected, "{label}");
    }

    fn assert_object_ids(actual: &[Option<ObjectId>], expected: &[Option<String>]) {
        let actual = actual
            .iter()
            .map(|item| item.as_ref().map(|value| value.0.clone()))
            .collect::<Vec<_>>();
        assert_eq!(&actual, expected);
    }

    fn assert_variant_ids(actual: &[Option<VariantId>], expected: &[Option<String>]) {
        let actual = actual
            .iter()
            .map(|item| item.as_ref().map(|value| value.0.clone()))
            .collect::<Vec<_>>();
        assert_eq!(&actual, expected);
    }

    fn assert_coordinates_match_fixture(
        actual: &CoordinateBatch,
        expected: &Value,
        case_id: &str,
    ) -> FixtureResidual {
        let expected_coordinates = json_cartesian_coordinates(expected);
        assert_eq!(actual.frame, expected_coordinates.frame, "{case_id} frame");
        assert_eq!(
            actual
                .origins
                .origins
                .iter()
                .map(OriginId::code)
                .collect::<Vec<_>>(),
            expected_coordinates
                .origins
                .origins
                .iter()
                .map(OriginId::code)
                .collect::<Vec<_>>(),
            "{case_id} origins",
        );
        let actual_times = actual
            .times
            .as_ref()
            .expect("actual output must have times");
        let expected_times = expected_coordinates
            .times
            .as_ref()
            .expect("expected output must have times");
        assert_eq!(actual_times, expected_times, "{case_id} times");
        let actual_states = actual.values.cartesian().expect("actual must be Cartesian");
        let expected_states = expected_coordinates
            .values
            .cartesian()
            .expect("expected must be Cartesian");
        assert_eq!(actual_states.len(), expected_states.len(), "{case_id} rows");
        let mut max_position_abs: f64 = 0.0;
        let mut max_velocity_abs: f64 = 0.0;
        for (actual, expected) in actual_states.iter().zip(expected_states.iter()) {
            assert!(
                actual.iter().all(|value| value.is_finite()),
                "{case_id} actual state is non-finite: {actual:?}"
            );
            assert!(
                expected.iter().all(|value| value.is_finite()),
                "{case_id} expected state is non-finite: {expected:?}"
            );
            for axis in 0..3 {
                max_position_abs = max_position_abs.max((actual[axis] - expected[axis]).abs());
            }
            for axis in 3..6 {
                max_velocity_abs = max_velocity_abs.max((actual[axis] - expected[axis]).abs());
            }
        }
        FixtureResidual {
            case_id: case_id.to_string(),
            rows: actual_states.len(),
            max_position_abs_au: max_position_abs,
            max_velocity_abs_au_per_day: max_velocity_abs,
            max_time_abs_ns: max_time_abs_ns(actual_times, expected_times),
        }
    }

    fn max_time_abs_ns(actual: &TimeArray, expected: &TimeArray) -> i64 {
        assert_eq!(actual.scale, expected.scale);
        actual
            .epochs
            .iter()
            .zip(expected.epochs.iter())
            .map(|(actual, expected)| {
                ((actual.days - expected.days) as i128 * NANOS_PER_DAY as i128
                    + (actual.nanos - expected.nanos) as i128)
                    .abs()
            })
            .max()
            .unwrap_or(0)
            .try_into()
            .expect("fixture time residual must fit i64 nanoseconds")
    }

    fn assert_residuals_within_acceptance(residuals: &[FixtureResidual]) {
        assert!(
            residuals.iter().all(|residual| {
                residual.max_position_abs_au.is_finite()
                    && residual.max_velocity_abs_au_per_day.is_finite()
            }),
            "fixture residuals must all be finite: {residuals:?}"
        );
        let max_position_abs = residuals
            .iter()
            .map(|residual| residual.max_position_abs_au)
            .fold(0.0_f64, f64::max);
        let max_velocity_abs = residuals
            .iter()
            .map(|residual| residual.max_velocity_abs_au_per_day)
            .fold(0.0_f64, f64::max);
        assert!(
            max_position_abs <= ASSIST_FIXTURE_POSITION_TOLERANCE_AU,
            "position max abs {max_position_abs:e} AU exceeds measured public-semantics fixture tolerance {ASSIST_FIXTURE_POSITION_TOLERANCE_AU:e} AU"
        );
        assert!(
            max_velocity_abs <= ASSIST_FIXTURE_VELOCITY_TOLERANCE_AU_PER_DAY,
            "velocity max abs {max_velocity_abs:e} AU/day exceeds measured public-semantics fixture tolerance {ASSIST_FIXTURE_VELOCITY_TOLERANCE_AU_PER_DAY:e} AU/day"
        );
    }

    fn write_residual_artifact(fixture: &Value, residuals: &[FixtureResidual]) {
        assert!(
            residuals.iter().all(|residual| {
                residual.max_position_abs_au.is_finite()
                    && residual.max_velocity_abs_au_per_day.is_finite()
            }),
            "refusing to write non-finite fixture residuals: {residuals:?}"
        );
        let Ok(path) = std::env::var("ADAM_CORE_RS_ASSIST_RESIDUALS_PATH") else {
            return;
        };
        let path = std::path::Path::new(&path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("failed to create residual artifact directory");
        }
        let max_position_abs_au = residuals
            .iter()
            .map(|residual| residual.max_position_abs_au)
            .fold(0.0_f64, f64::max);
        let max_velocity_abs_au_per_day = residuals
            .iter()
            .map(|residual| residual.max_velocity_abs_au_per_day)
            .fold(0.0_f64, f64::max);
        let max_time_abs_ns = residuals
            .iter()
            .map(|residual| residual.max_time_abs_ns)
            .max()
            .unwrap_or(0);
        let cases = residuals
            .iter()
            .map(|residual| {
                json!({
                    "case_id": residual.case_id.as_str(),
                    "rows": residual.rows,
                    "max_position_abs_au": residual.max_position_abs_au,
                    "max_position_abs_m": residual.max_position_abs_m(),
                    "max_velocity_abs_au_per_day": residual.max_velocity_abs_au_per_day,
                    "max_velocity_abs_m_per_s": residual.max_velocity_abs_m_per_s(),
                    "max_time_abs_ns": residual.max_time_abs_ns,
                })
            })
            .collect::<Vec<_>>();
        let artifact = json!({
            "artifact_schema_version": 1,
            "fixture_id": fixture.get("fixture_id").cloned().unwrap_or(Value::Null),
            "acceptance_target": fixture.get("acceptance_target").cloned().unwrap_or(Value::Null),
            "source_fixture_schema_version": fixture.get("fixture_schema_version").cloned().unwrap_or(Value::Null),
            "packages": fixture.get("packages").cloned().unwrap_or(Value::Null),
            "kernels": fixture.get("kernels").cloned().unwrap_or(Value::Null),
            "thresholds": {
                "position_abs_au": ASSIST_FIXTURE_POSITION_TOLERANCE_AU,
                "position_abs_m": ASSIST_FIXTURE_POSITION_TOLERANCE_AU * AU_METERS,
                "velocity_abs_au_per_day": ASSIST_FIXTURE_VELOCITY_TOLERANCE_AU_PER_DAY,
                "velocity_abs_m_per_s": ASSIST_FIXTURE_VELOCITY_TOLERANCE_AU_PER_DAY * AU_METERS / SECONDS_PER_DAY,
            },
            "global_max": {
                "position_abs_au": max_position_abs_au,
                "position_abs_m": max_position_abs_au * AU_METERS,
                "velocity_abs_au_per_day": max_velocity_abs_au_per_day,
                "velocity_abs_m_per_s": max_velocity_abs_au_per_day * AU_METERS / SECONDS_PER_DAY,
                "time_abs_ns": max_time_abs_ns,
            },
            "cases": cases,
        });
        std::fs::write(
            path,
            format!(
                "{}\n",
                serde_json::to_string_pretty(&artifact).expect("residual artifact must serialize")
            ),
        )
        .expect("failed to write residual artifact");
        println!(
            "wrote ASSIST residual artifact {}; max position {max_position_abs_au:e} AU ({:.6e} m), max velocity {max_velocity_abs_au_per_day:e} AU/day ({:.6e} m/s), max time {max_time_abs_ns} ns",
            path.display(),
            max_position_abs_au * AU_METERS,
            max_velocity_abs_au_per_day * AU_METERS / SECONDS_PER_DAY,
        );
    }

    fn assert_orbits_match_fixture(
        actual: &OrbitBatch,
        expected: &Value,
        case_id: &str,
    ) -> FixtureResidual {
        let actual_orbit_ids = actual
            .orbit_id
            .iter()
            .map(|item| item.0.clone())
            .collect::<Vec<_>>();
        assert_string_column(
            &actual_orbit_ids,
            &json_string_array(expected, "orbit_id"),
            "orbit_id",
        );
        assert_object_ids(
            &actual.object_id,
            &json_optional_string_array(expected, "object_id"),
        );
        assert_coordinates_match_fixture(
            &actual.coordinates,
            expected.get("coordinates").unwrap(),
            case_id,
        )
    }

    fn assert_variants_match_fixture(
        actual: &OrbitVariantBatch,
        expected: &Value,
        case_id: &str,
    ) -> FixtureResidual {
        let actual_orbit_ids = actual
            .orbit_id
            .iter()
            .map(|item| item.0.clone())
            .collect::<Vec<_>>();
        assert_string_column(
            &actual_orbit_ids,
            &json_string_array(expected, "orbit_id"),
            "orbit_id",
        );
        assert_object_ids(
            &actual.object_id,
            &json_optional_string_array(expected, "object_id"),
        );
        assert_variant_ids(
            &actual.variant_id,
            &json_optional_string_array(expected, "variant_id"),
        );
        assert_eq!(actual.weights, json_optional_f64_array(expected, "weights"));
        assert_eq!(
            actual.weights_cov,
            json_optional_f64_array(expected, "weights_cov")
        );
        assert_coordinates_match_fixture(
            &actual.coordinates,
            expected.get("coordinates").unwrap(),
            case_id,
        )
    }

    #[test]
    #[ignore = "requires ASSIST kernel env vars and compares against the frozen Python public-semantics fixture"]
    fn live_assist_matches_public_semantics_fixture_propagation_cases() {
        let propagator = live_propagator_from_env();
        let fixture = fixture();
        let cases = fixture
            .get("propagation_cases")
            .and_then(Value::as_array)
            .expect("fixture must contain propagation cases");
        let mut residuals = Vec::with_capacity(cases.len());
        for case in cases {
            let case_id = case
                .get("case_id")
                .and_then(Value::as_str)
                .expect("case must have id");
            let input = case.get("input_orbits").unwrap();
            // The public adam_core `Propagator.propagate_orbits` sorts target
            // times ascending before dispatching to the backend
            // (propagator.py: `times = times.sort_by(["days", "nanos"])`) and
            // returns an (orbit_id, time)-sorted result. This backend method is
            // the equivalent of `_propagate_orbits` and preserves caller order,
            // so replicate the wrapper's sort here to compare against the
            // public-semantics fixture, whose cases deliberately pass unsorted
            // target epochs.
            let targets = json_time_array(case.get("target_times").unwrap());
            let mut sorted_epochs = targets.epochs.clone();
            sorted_epochs.sort_by_key(|epoch| (epoch.days, epoch.nanos));
            let targets = TimeArray::new(targets.scale, sorted_epochs).unwrap();
            let options = PropagationOptions {
                covariance: CovariancePropagation::None,
                thread_limit: Some(1),
                chunk_size: Some(1),
                ..PropagationOptions::default()
            };
            match input
                .get("table_type")
                .and_then(Value::as_str)
                .expect("input must have table_type")
            {
                "Orbits" => {
                    let orbits = json_orbits(input);
                    let request = PropagationRequest::new(&orbits, &targets, options).unwrap();
                    let result = propagator.propagate(&request, &NoopProvider).unwrap();
                    residuals.push(assert_orbits_match_fixture(
                        &result.orbits,
                        case.get("output_orbits").unwrap(),
                        case_id,
                    ));
                }
                "VariantOrbits" => {
                    let variants = json_variants(input);
                    let request =
                        PropagationRequest::new_variants(&variants, &targets, options).unwrap();
                    let result = propagator.propagate(&request, &NoopProvider).unwrap();
                    let actual = result
                        .variants
                        .as_ref()
                        .expect("variant propagation should return variant batch");
                    residuals.push(assert_variants_match_fixture(
                        actual,
                        case.get("output_orbits").unwrap(),
                        case_id,
                    ));
                }
                other => panic!("unexpected fixture table_type {other}"),
            }
        }
        write_residual_artifact(&fixture, &residuals);
        assert_residuals_within_acceptance(&residuals);
    }

    #[test]
    #[ignore = "requires ASSIST kernel env vars and compares ephemeris against the frozen Python public-semantics fixture"]
    fn live_assist_matches_public_semantics_fixture_ephemeris_case() {
        use adam_core_rs_coords::{generate_ephemeris_barycentric, EphemerisPhotometryOptions};

        let propagator = live_propagator_from_env();
        let (planets, _) = live_kernel_paths();
        let mut spice = adam_core_rs_spice::AdamCoreSpiceBackend::new();
        spice
            .furnsh(std::path::Path::new(&planets))
            .expect("furnsh planets kernel");
        let fixture = fixture();
        let cases = fixture
            .get("ephemeris_cases")
            .and_then(Value::as_array)
            .expect("fixture must contain ephemeris cases");
        for case in cases {
            let case_id = case
                .get("case_id")
                .and_then(Value::as_str)
                .expect("case must have id");
            let orbits = json_orbits(case.get("input_orbits").unwrap());

            // Build observers and sort by epoch to match Python EphemerisMixin
            // output ordering (sorted observer epochs/codes).
            let observers_value = case.get("observers").unwrap();
            let codes = json_string_array(observers_value, "code");
            let observer_coordinates_value = observers_value.get("coordinates").unwrap();
            let observer_times = json_time_array(observer_coordinates_value.get("time").unwrap());
            let observer_states = json_states(observer_coordinates_value);
            let observer_origins = json_string_array(observer_coordinates_value, "origin_codes");
            let observer_frame = Frame::parse(
                observer_coordinates_value
                    .get("frame")
                    .and_then(Value::as_str)
                    .unwrap(),
            )
            .unwrap();
            let mut order: Vec<usize> = (0..codes.len()).collect();
            order.sort_by(|&a, &b| {
                (
                    observer_times.epochs[a].days,
                    observer_times.epochs[a].nanos,
                )
                    .cmp(&(
                        observer_times.epochs[b].days,
                        observer_times.epochs[b].nanos,
                    ))
            });
            let sorted_codes = order
                .iter()
                .map(|&i| ObservatoryCode(codes[i].clone()))
                .collect::<Vec<_>>();
            let sorted_states = order
                .iter()
                .map(|&i| observer_states[i])
                .collect::<Vec<_>>();
            let sorted_origins = OriginArray::new(
                order
                    .iter()
                    .map(|&i| OriginId::from_code(observer_origins[i].clone()))
                    .collect(),
            );
            let sorted_epochs = order
                .iter()
                .map(|&i| observer_times.epochs[i])
                .collect::<Vec<_>>();
            let observers = ObserverBatch::new(
                sorted_codes,
                CoordinateBatch::cartesian(
                    sorted_states,
                    observer_frame,
                    sorted_origins,
                    Some(TimeArray::new(observer_times.scale, sorted_epochs).unwrap()),
                    None,
                )
                .unwrap(),
            )
            .unwrap();

            // Python default ephemeris uses light-time only (no stellar aberration),
            // UTC output, observer-code origins, optional phase angle without H/G.
            let options = EphemerisOptions {
                output_time_scale: TimeScale::Utc,
                stellar_aberration: false,
                photometry: EphemerisPhotometryOptions {
                    predict_magnitude_v: false,
                    predict_phase_angle: true,
                    h_v: None,
                    g: None,
                },
                ..EphemerisOptions::default()
            };

            let result = generate_ephemeris_barycentric(
                &propagator,
                &orbits,
                &observers,
                &options,
                &NoopProvider,
                &spice,
            )
            .unwrap();

            let expected = case
                .get("output_ephemeris")
                .unwrap()
                .get("coordinates")
                .unwrap();
            let expected_states = json_states(expected);
            let expected_origins = json_string_array(expected, "origin_codes");
            let expected_times = json_time_array(expected.get("time").unwrap());

            let coordinates = &result.ephemeris.coordinates;
            let actual_states = coordinates.values.spherical().expect("spherical output");
            assert_eq!(actual_states.len(), expected_states.len(), "{case_id} rows");
            let actual_origins = coordinates
                .origins
                .origins
                .iter()
                .map(OriginId::code)
                .collect::<Vec<_>>();
            assert_eq!(actual_origins, expected_origins, "{case_id} origins");
            assert_eq!(
                coordinates.times.as_ref().unwrap(),
                &expected_times,
                "{case_id} times"
            );
            let (max_abs, per_axis) =
                finite_spherical_residual(actual_states, &expected_states, case_id);
            println!(
                "{case_id}: ephemeris max abs spherical residual = {max_abs:e}; per-axis [rho,lon,lat,vrho,vlon,vlat] = {per_axis:?}"
            );
            // The package-level Rust path agrees tightly in range/angles
            // (<=1.4e-10) and has a stable 2.35e-8 floor in spherical velocity
            // components relative to the pinned legacy Python composition.
            assert!(
                max_abs < 3.0e-8,
                "{case_id} ephemeris spherical residual {max_abs:e} exceeds parity tolerance"
            );
        }
    }
}
