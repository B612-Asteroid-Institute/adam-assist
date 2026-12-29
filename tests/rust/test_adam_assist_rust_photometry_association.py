from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
import quivr as qv
from adam_core.coordinates.cartesian import CartesianCoordinates
from adam_core.coordinates.covariances import CoordinateCovariances
from adam_core.coordinates.origin import Origin
from adam_core.observers.observers import Observers
from adam_core.orbits.orbits import Orbits, PhysicalParameters
from adam_core.time import Timestamp

from adam_assist import ASSISTPropagator

ORBIT_IDS = ["orbit-z", "orbit-a", "orbit-m"]
OBJECT_IDS = ["shared-object", "shared-object", "shared-object"]
H_V = [19.7, 16.4, 18.1]
G = [0.55, 0.05, 0.32]


def _orbits(
    *,
    h_v: list[float | None] = H_V,
    g: list[float | None] = G,
    covariance: bool = False,
) -> Orbits:
    coordinate_kwargs = {
        "x": [1.05, 1.35, 1.18],
        "y": [0.02, -0.08, 0.11],
        "z": [0.01, 0.03, -0.02],
        "vx": [-0.0005, 0.001, -0.0008],
        "vy": [0.0165, 0.014, 0.0152],
        "vz": [0.0002, -0.0001, 0.0003],
        "time": Timestamp.from_mjd([60000.2, 60000.0, 60000.1], scale="tdb"),
        "origin": Origin.from_kwargs(code=["SUN", "SUN", "SUN"]),
        "frame": "ecliptic",
    }
    if covariance:
        sigmas = np.tile(
            np.array([1.0e-8, 1.0e-8, 1.0e-8, 1.0e-10, 1.0e-10, 1.0e-10]),
            (len(ORBIT_IDS), 1),
        )
        coordinate_kwargs["covariance"] = CoordinateCovariances.from_sigmas(sigmas)
    coordinates = CartesianCoordinates.from_kwargs(**coordinate_kwargs)
    return Orbits.from_kwargs(
        orbit_id=ORBIT_IDS,
        object_id=OBJECT_IDS,
        coordinates=coordinates,
        physical_parameters=PhysicalParameters.from_kwargs(H_v=h_v, G=g),
    )


def _duplicate_orbits() -> Orbits:
    states = np.array(
        [
            [1.31, 0.12, 0.03, -0.0010, 0.0151, 0.0004],
            [1.02, -0.09, -0.02, 0.0007, 0.0170, -0.0002],
            [1.55, 0.31, 0.08, -0.0021, 0.0129, 0.0006],
            [1.22, -0.18, 0.04, 0.0013, 0.0144, -0.0003],
        ],
        dtype=np.float64,
    )
    coordinates = CartesianCoordinates.from_kwargs(
        x=states[:, 0],
        y=states[:, 1],
        z=states[:, 2],
        vx=states[:, 3],
        vy=states[:, 4],
        vz=states[:, 5],
        # Rows 0/2 and 1/3 share epochs. Their non-monotonic first-seen group
        # order used to move source row 2 ahead of source row 1 in one chunk.
        time=Timestamp.from_mjd([60000.4, 59999.7, 60000.4, 59999.7], scale="tdb"),
        origin=Origin.from_kwargs(code=["SUN"] * 4),
        frame="ecliptic",
    )
    return Orbits.from_kwargs(
        orbit_id=["x-solo", "duplicate", "duplicate", "a-solo"],
        object_id=["shared-object"] * 4,
        coordinates=coordinates,
        physical_parameters=PhysicalParameters.from_kwargs(
            H_v=[14.2, 21.7, 17.9, 19.3],
            G=[0.05, 0.48, 0.15, 0.31],
        ),
    )


def _observers() -> Observers:
    # Deliberately retain non-monotonic epochs and more than one observer code.
    times = Timestamp.from_mjd([60001.0, 60000.5], scale="utc")
    return qv.concatenate(
        [Observers.from_code("X05", times), Observers.from_code("500", times)]
    )


def _values(ephemeris, name: str) -> np.ndarray:
    return ephemeris.column(name).to_numpy(zero_copy_only=False)


def _generate(
    propagator: ASSISTPropagator,
    orbits: Orbits,
    observers: Observers,
    **kwargs,
):
    return propagator.generate_ephemeris(
        orbits,
        observers,
        predict_magnitudes=True,
        predict_phase_angle=True,
        max_processes=kwargs.pop("max_processes", 1),
        chunk_size=kwargs.pop("chunk_size", 2),
        **kwargs,
    )


@pytest.fixture(scope="module")
def propagator() -> ASSISTPropagator:
    return ASSISTPropagator()


def test_unsorted_h_g_matches_independent_per_source_controls(
    propagator: ASSISTPropagator,
) -> None:
    """All 12 rows retain their source H/G after ASSIST's native ID ordering."""
    orbits = _orbits()
    observers = _observers()
    combined = _generate(propagator, orbits, observers)

    source_by_id = {orbit_id: row for row, orbit_id in enumerate(ORBIT_IDS)}
    expected_ids = sorted(ORBIT_IDS)
    observer_rows = len(observers)
    assert combined.orbit_id.to_pylist() == [
        orbit_id for orbit_id in expected_ids for _ in range(observer_rows)
    ]
    # Repeated object labels must not be used as an association key.
    assert combined.object_id.to_pylist() == ["shared-object"] * len(combined)

    for block, orbit_id in enumerate(expected_ids):
        source_row = source_by_id[orbit_id]
        single = _generate(
            propagator,
            orbits.take(pa.array([source_row], type=pa.int64())),
            observers,
            chunk_size=1,
        )
        rows = slice(block * observer_rows, (block + 1) * observer_rows)
        np.testing.assert_allclose(
            combined.coordinates.values[rows],
            single.coordinates.values,
            rtol=0,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            _values(combined, "predicted_magnitude_v")[rows],
            _values(single, "predicted_magnitude_v"),
            rtol=0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            _values(combined, "alpha")[rows],
            _values(single, "alpha"),
            rtol=0,
            atol=1.0e-12,
        )


def test_association_preserves_order_batching_nulls_and_sorted_control(
    propagator: ASSISTPropagator,
) -> None:
    observers = _observers()
    unsorted = _orbits()
    baseline = _generate(propagator, unsorted, observers)

    source_order = np.argsort(np.asarray(ORBIT_IDS), kind="stable")
    sorted_input = unsorted.take(pa.array(source_order, type=pa.int64()))
    sorted_control = _generate(propagator, sorted_input, observers, chunk_size=3)
    chunked = _generate(
        propagator,
        unsorted,
        observers,
        chunk_size=1,
        max_processes=2,
    )

    expected_days = observers.coordinates.time.days.to_pylist()
    expected_nanos = observers.coordinates.time.nanos.to_pylist()
    expected_codes = observers.code.to_pylist()
    for orbit_id in sorted(ORBIT_IDS):
        mask = [value == orbit_id for value in baseline.orbit_id.to_pylist()]
        assert (
            baseline.coordinates.time.days.filter(pa.array(mask)).to_pylist()
            == expected_days
        )
        assert (
            baseline.coordinates.time.nanos.filter(pa.array(mask)).to_pylist()
            == expected_nanos
        )
        assert (
            baseline.coordinates.origin.code.filter(pa.array(mask)).to_pylist()
            == expected_codes
        )

    for candidate in [sorted_control, chunked]:
        assert candidate.orbit_id.to_pylist() == baseline.orbit_id.to_pylist()
        np.testing.assert_allclose(
            candidate.coordinates.values,
            baseline.coordinates.values,
            rtol=0,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            _values(candidate, "predicted_magnitude_v"),
            _values(baseline, "predicted_magnitude_v"),
            rtol=0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            _values(candidate, "alpha"),
            _values(baseline, "alpha"),
            rtol=0,
            atol=1.0e-12,
        )

    nullable = _generate(
        propagator,
        _orbits(h_v=[H_V[0], None, H_V[2]], g=[G[0], G[1], None]),
        observers,
    )
    magnitudes = _values(nullable, "predicted_magnitude_v").reshape(3, len(observers))
    # Public output is orbit-a, orbit-m, orbit-z. Missing either H or G remains
    # undefined only for that source; the fully finite sibling stays finite.
    assert np.isnan(magnitudes[0]).all()
    assert np.isnan(magnitudes[1]).all()
    assert np.isfinite(magnitudes[2]).all()
    np.testing.assert_allclose(
        magnitudes[2],
        _values(baseline, "predicted_magnitude_v").reshape(3, len(observers))[2],
        rtol=0,
        atol=1.0e-12,
    )
    assert np.isfinite(_values(nullable, "alpha")).all()


def test_duplicate_orbit_ids_follow_source_order_across_native_chunking(
    propagator: ASSISTPropagator,
) -> None:
    orbits = _duplicate_orbits()
    observers = _observers()
    observer_rows = len(observers)
    orbit_ids = orbits.orbit_id.to_pylist()
    expected_source_order = sorted(
        range(len(orbits)), key=lambda source: (orbit_ids[source], source)
    )
    controls = [
        _generate(
            propagator,
            orbits.take(pa.array([source], type=pa.int64())),
            observers,
            chunk_size=1,
            max_processes=1,
        )
        for source in range(len(orbits))
    ]

    reference_values = None
    for chunk_size, threads in [
        (1, 1),
        (2, 1),
        (100, 1),
        (None, 1),
        (1, 2),
        (2, 2),
        (100, 2),
        (None, 2),
    ]:
        actual = _generate(
            propagator,
            orbits,
            observers,
            chunk_size=chunk_size,
            max_processes=threads,
        )
        assert actual.orbit_id.to_pylist() == [
            orbit_ids[source]
            for source in expected_source_order
            for _ in range(observer_rows)
        ]

        actual_source_order = []
        for output_block in range(len(orbits)):
            rows = slice(
                output_block * observer_rows, (output_block + 1) * observer_rows
            )
            block_values = actual.coordinates.values[rows]
            geometry_deviations = [
                np.max(np.abs(block_values - control.coordinates.values))
                for control in controls
            ]
            source = int(np.argmin(geometry_deviations))
            assert geometry_deviations[source] <= 1.0e-14
            actual_source_order.append(source)
            control = controls[source]
            np.testing.assert_allclose(
                _values(actual, "predicted_magnitude_v")[rows],
                _values(control, "predicted_magnitude_v"),
                rtol=0,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                _values(actual, "alpha")[rows],
                _values(control, "alpha"),
                rtol=0,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                _values(actual, "light_time")[rows],
                _values(control, "light_time"),
                rtol=0,
                atol=1.0e-14,
            )

        assert actual_source_order == expected_source_order
        if reference_values is None:
            reference_values = actual.coordinates.values.copy()
        else:
            np.testing.assert_allclose(
                actual.coordinates.values,
                reference_values,
                rtol=0,
                atol=1.0e-14,
            )


def test_h_and_g_controls_and_covariance_do_not_cross_sources(
    propagator: ASSISTPropagator,
) -> None:
    observers = _observers()
    baseline = _generate(propagator, _orbits(), observers)
    baseline_magnitude = _values(baseline, "predicted_magnitude_v").reshape(
        3, len(observers)
    )

    h_changed = H_V.copy()
    h_changed[0] += 2.0  # orbit-z is the last public output block.
    h_control = _generate(propagator, _orbits(h_v=h_changed), observers)
    h_magnitude = _values(h_control, "predicted_magnitude_v").reshape(3, len(observers))
    np.testing.assert_allclose(
        h_magnitude[:2], baseline_magnitude[:2], rtol=0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        h_magnitude[2] - baseline_magnitude[2], 2.0, rtol=0, atol=1.0e-12
    )

    g_changed = G.copy()
    g_changed[2] = 0.85  # orbit-m is the middle public output block.
    g_control = _generate(propagator, _orbits(g=g_changed), observers)
    g_magnitude = _values(g_control, "predicted_magnitude_v").reshape(3, len(observers))
    np.testing.assert_allclose(
        g_magnitude[[0, 2]], baseline_magnitude[[0, 2]], rtol=0, atol=1.0e-12
    )
    assert not np.allclose(g_magnitude[1], baseline_magnitude[1], rtol=0, atol=1.0e-12)

    covariance = _generate(
        propagator,
        _orbits(covariance=True),
        observers,
        covariance=True,
        covariance_method="sigma-point",
        seed=7341,
    )
    assert not covariance.coordinates.covariance.is_all_nan()
    np.testing.assert_allclose(
        covariance.coordinates.values, baseline.coordinates.values, rtol=0, atol=1.0e-14
    )
    np.testing.assert_allclose(
        _values(covariance, "predicted_magnitude_v"),
        _values(baseline, "predicted_magnitude_v"),
        rtol=0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        _values(covariance, "alpha"),
        _values(baseline, "alpha"),
        rtol=0,
        atol=1.0e-12,
    )

    # H/G changes must not perturb geometry, phase angle, or light time.
    for candidate in [h_control, g_control]:
        np.testing.assert_allclose(
            candidate.coordinates.values,
            baseline.coordinates.values,
            rtol=0,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            _values(candidate, "alpha"),
            _values(baseline, "alpha"),
            rtol=0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            _values(candidate, "light_time"),
            _values(baseline, "light_time"),
            rtol=0,
            atol=1.0e-14,
        )
