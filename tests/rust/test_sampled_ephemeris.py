"""Covariance uses each solution's samples, weights and force law, not ID positions."""

import numpy as np
import pyarrow as pa
import pytest
import quivr as qv
from adam_core.coordinates import CartesianCoordinates
from adam_core.coordinates.covariances import CoordinateCovariances
from adam_core.coordinates.origin import Origin
from adam_core.observers import Observers
from adam_core.orbits import Orbits
from adam_core.orbits.non_gravitational_parameters import NonGravitationalParameters
from adam_core.orbits.variants import VariantOrbits
from adam_core.time import Timestamp

from adam_assist import ASSISTPropagator


def _observers():
    # Caller order is neither time order nor a unique time key.
    return qv.concatenate(
        [
            Observers.from_code(
                "X05", Timestamp.from_mjd([60003.5, 60000.5], scale="utc")
            ),
            Observers.from_code("500", Timestamp.from_mjd([60000.5], scale="utc")),
        ]
    )


def _orbits(ids, covariances, ng):
    n = len(ids)
    return Orbits.from_kwargs(
        orbit_id=list(ids),
        object_id=["same"] * n,
        coordinates=CartesianCoordinates.from_kwargs(
            x=[1.2, 1.8, 1.4][:n],
            y=[0.1] * n,
            z=[0.05] * n,
            vx=[0.0] * n,
            vy=[0.014] * n,
            vz=[0.0] * n,
            time=Timestamp.from_mjd([59900.0, 59925.0, 59900.0][:n], scale="tdb"),
            origin=Origin.from_kwargs(code=["SUN"] * n),
            frame="ecliptic",
            covariance=CoordinateCovariances.from_kwargs(
                values=[c.ravel().tolist() for c in covariances]
            ),
        ),
        non_gravitational_parameters=ng,
    )


def _predict(p, rows, observers, **kwargs):
    return p.generate_ephemeris(rows, observers, predict_magnitudes=False, **kwargs)


@pytest.mark.parametrize("method", ["sigma-point", "monte-carlo"])
@pytest.mark.parametrize("ids", ["abc", "cab", "aaa"])
def test_mixed_width_collapse_by_source_index(method, ids):
    p = ASSISTPropagator()
    obs = _observers()
    base = np.diag([1e-10] * 3 + [1e-14] * 3)
    extended = np.pad(2 * base, ((0, 3), (0, 3)))
    extended[7, 7] = 1e-18
    extended[0, 7] = extended[7, 0] = 5e-15
    rows = _orbits(
        ids,
        [base, extended, 3 * base],
        NonGravitationalParameters.from_kwargs(
            A2=[None, 1e-9, None],
            ALN=[None, 0.1112620426, None],
            NK=[None, 4.6142, None],
            NM=[None, 2.15, None],
            NN=[None, 5.093, None],
            R0=[None, 2.808, None],
        ),
    )
    sample = {"num_samples": 32, "seed": 37}
    got = _predict(p, rows, obs, covariance=True, covariance_method=method, **sample)
    nominal = _predict(p, rows, obs)
    assert got.orbit_id.equals(nominal.orbit_id)
    assert got.object_id.equals(nominal.object_id)
    assert got.coordinates.time.table.equals(nominal.coordinates.time.table)
    assert got.coordinates.origin.code.to_pylist() == obs.code.to_pylist() * len(rows)
    np.testing.assert_array_equal(got.coordinates.values, nominal.coordinates.values)

    # Isolate each input row. Give its explicit variants distinct keys and
    # reconstruct both matrices independently of native covariance collapse.
    unmatched = set(range(len(rows)))
    for i in range(len(rows)):
        single = rows.take(pa.array([i]))
        center = _predict(p, single, obs)
        block = next(
            j
            for j in unmatched
            if np.allclose(
                got.coordinates.values.reshape(len(rows), len(obs), 6)[j],
                center.coordinates.values,
                rtol=0,
                atol=1e-10,
            )
        )
        unmatched.remove(block)
        variants = VariantOrbits.create(single, method=method, **sample)
        cloud = _predict(
            p,
            Orbits.from_kwargs(
                orbit_id=[f"{j:04d}" for j in range(len(variants))],
                object_id=variants.object_id,
                coordinates=variants.coordinates,
                non_gravitational_parameters=variants.non_gravitational_parameters,
            ),
            obs,
        )
        for name in ["coordinates", "aberrated_coordinates"]:
            expected_samples = getattr(cloud, name).values.reshape(-1, len(obs), 6)
            delta = expected_samples - getattr(center, name).values
            expected = np.einsum(
                "v,vti,vtj->tij", variants.weights_cov.to_numpy(), delta, delta
            )
            actual = (
                getattr(got, name)
                .covariance.to_matrix()
                .reshape(len(rows), len(obs), 6, 6)[block]
            )
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-19)


def test_failed_variant_masks_only_its_solution_and_observer():
    p = ASSISTPropagator()
    obs = Observers.from_code(
        "X05", Timestamp.from_mjd([59910.5, 59900.5], scale="utc")
    )
    wide = np.zeros((9, 9))
    wide[3, 3] = 0.004**2
    narrow = np.diag([1e-10] * 3 + [1e-14] * 3)
    rows = _orbits("ba", [wide, narrow], NonGravitationalParameters.nulls(2))
    # A deliberately small light-time budget fails only for an off-centre
    # sample of b at the first epoch. Neither nominal orbit fails.
    options = {"lt_tol": 6e-7, "max_lt_iter": 3}
    variants = VariantOrbits.create(rows, method="sigma-point")
    cloud = _predict(
        p,
        Orbits.from_kwargs(
            orbit_id=variants.orbit_id,
            object_id=variants.object_id,
            coordinates=variants.coordinates,
        ),
        obs,
        **options,
    )
    failed = ~np.isfinite(cloud.light_time.to_numpy())
    assert failed.any()
    assert set(np.asarray(cloud.orbit_id.to_pylist())[failed]) == {"b"}
    assert not failed[1::2].any()
    got = _predict(
        p, rows, obs, covariance=True, covariance_method="sigma-point", **options
    )
    assert got.orbit_id.to_pylist() == ["a", "a", "b", "b"]
    assert np.isfinite(got.light_time.to_numpy()).all()
    for name in ["coordinates", "aberrated_coordinates"]:
        matrix = getattr(got, name).covariance.to_matrix()
        assert np.isnan(matrix[2]).all()
        assert np.isfinite(matrix[[0, 1, 3]]).all()


@pytest.mark.parametrize("method", ["sigma-point", "monte-carlo"])
def test_non_grav_covariance_and_fixed_forces(method):
    p = ASSISTPropagator()
    obs = _observers()
    options = {
        "covariance": True,
        "covariance_method": method,
        "num_samples": 32,
        "seed": 91,
    }
    variance = np.zeros((9, 9))
    variance[6, 6] = 1e-18
    sampled = _orbits("a", [variance], NonGravitationalParameters.from_kwargs(A1=[0.0]))
    result = _predict(p, sampled, obs, **options)
    assert np.all(result.coordinates.covariance.to_matrix()[:, 0, 0] > 1e-12)
    stripped = _predict(p, sampled, obs, include_nongrav=False, **options)
    np.testing.assert_allclose(
        stripped.coordinates.covariance.to_matrix(), 0, atol=1e-22
    )
    for width in (6, 9):
        fixed = _orbits(
            "a",
            [np.zeros((width, width))],
            NonGravitationalParameters.from_kwargs(A1=[1e-9]),
        )
        result = _predict(p, fixed, obs, **options)
        for name in ["coordinates", "aberrated_coordinates"]:
            np.testing.assert_allclose(
                getattr(result, name).covariance.to_matrix(), 0, atol=1e-22
            )
