"""Load shared pRT CIA inputs and supply them through PICASO's CIA hook.

The two frozen October 2026 H2-H2 and H2-He pRT CIA HDF5 files declare
``alpha`` in cm^-1 at unit amagat-pair density. ROBERT's ``CiaTable`` stores
that coefficient as cm^-1 amagat^-2, which is also the coefficient unit used
by PICASO's native continuum optical-depth accumulation.

This adapter replaces only ``opacity.get_continuum``. PICASO still builds the
atmosphere, multiplies the CIA coefficients by the true pair mixing ratios,
and accumulates layer optical depth in ``compute_opacity``. The hook clamps
temperature lookup to the table endpoints and returns zero outside the CIA
wavenumber support. It does not modify atmosphere arrays.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import MethodType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from robert_exoplanets.rt import CiaTable


CIA_SOURCE_FILES = {
    "H2-H2": {
        "relative_path": Path(
            "opacities/continuum/collision_induced_absorptions/H2--H2/"
            "H2--H2-NatAbund/"
            "H2--H2-NatAbund__BoRi.R831_0.6-250mu.ciatable.petitRADTRANS.h5"
        ),
        "sha256": "3aeda771b86c1950dd3326c10f3cf35a38f29e231bfbab706cc3815a780b856b",
    },
    "H2-He": {
        "relative_path": Path(
            "opacities/continuum/collision_induced_absorptions/H2--He/"
            "H2--He-NatAbund/"
            "H2--He-NatAbund__BoRi.DeltaWavenumber2_0.5-500mu."
            "ciatable.petitRADTRANS.h5"
        ),
        "sha256": "221ca62f9008db97f4bb693d03407e5c9da234a848615b640807a073bdefa89d",
    },
}
PICASO_CONTINUUM_NAMES = {"H2-H2": "H2H2", "H2-He": "H2He"}
PICASO_NORMAL_PAIR_INDEX = {"H2-H2": 2, "H2-He": 3}
CIA_UNIT = "cm^-1 amagat^-2"


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_path(root: str | Path, relative: Path) -> Path:
    base = Path(root).expanduser().resolve()
    if base.name == "collision_induced_absorptions":
        suffix = Path(*relative.parts[3:])
        candidate = base / suffix
    elif (base / "opacities/continuum/collision_induced_absorptions").is_dir():
        candidate = base / relative
    else:
        raise FileNotFoundError(
            "CIA root must be the pRT input_data directory or its "
            "collision_induced_absorptions directory"
        )
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate.resolve()


def load_common_cia(root: str | Path) -> dict[str, Any]:
    """Load and checksum the two frozen October pRT CIA source files.

    ``root`` is the pRT ``input_data`` directory or its
    ``collision_induced_absorptions`` subdirectory.
    """

    tables: dict[str, CiaTable] = {}
    identifiers: dict[str, dict[str, Any]] = {}
    for pair, specification in CIA_SOURCE_FILES.items():
        path = _source_path(root, specification["relative_path"])
        actual_hash = _sha256(path)
        expected_hash = str(specification["sha256"])
        if actual_hash != expected_hash:
            raise ValueError(
                f"{pair} CIA source checksum mismatch: {actual_hash} != {expected_hash}"
            )
        table = CiaTable.from_petitradtrans_hdf(path, collision_pair=pair)
        if table.unit != CIA_UNIT:
            raise ValueError(f"{pair} CIA unit mismatch: {table.unit!r}")
        metadata_pair = str(table.metadata.get("collision_pair", ""))
        if metadata_pair != pair:
            raise ValueError(f"{pair} CIA loader reported pair {metadata_pair!r}")
        expected_pair_slot = "H2-H2_normal" if pair == "H2-H2" else "H2-He_normal"
        if table.pair_order[PICASO_NORMAL_PAIR_INDEX[pair]] != expected_pair_slot:
            raise ValueError(f"{pair} CIA normal-hydrogen slot changed")
        tables[pair] = table
        identifiers[pair] = {
            "path": str(path),
            "sha256": actual_hash,
            "source_format": "petitRADTRANS CIA HDF5",
            "source_alpha_unit": str(table.metadata["source_alpha_unit"]),
            "coefficient_unit": table.unit,
            "doi": str(table.metadata.get("doi", "")),
            "molecules": str(table.metadata.get("molecules", "")),
            "hydrogen_spin_state": "source does not split; value is duplicated in both ROBERT spin slots",
            "temperature_range_K": [
                float(table.temperature_K[0]),
                float(table.temperature_K[-1]),
            ],
            "wavenumber_range_cm_inverse": [
                float(table.wavenumber_cm_inverse[0]),
                float(table.wavenumber_cm_inverse[-1]),
            ],
            "exact_zero_count": int(
                np.count_nonzero(table.k_cia[PICASO_NORMAL_PAIR_INDEX[pair]] == 0.0)
            ),
            "coefficient_count": int(table.k_cia[PICASO_NORMAL_PAIR_INDEX[pair]].size),
        }
    return {
        "tables": tables,
        "identifiers": identifiers,
        "coefficient_unit": CIA_UNIT,
        "source_collection": "frozen October 2026 pRT CIA inputs",
    }


def _log_interpolate_with_exact_zeros(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    fraction: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    left = np.asarray(lower, dtype=float)
    right = np.asarray(upper, dtype=float)
    weight = np.asarray(fraction, dtype=float)
    if left.shape != right.shape or np.any(left < 0.0) or np.any(right < 0.0):
        raise ValueError("CIA interpolation endpoints must match and be non-negative")
    if np.any(~np.isfinite(left)) or np.any(~np.isfinite(right)):
        raise ValueError("CIA interpolation endpoints must be finite")
    if np.any(~np.isfinite(weight)) or np.any((weight < 0.0) | (weight > 1.0)):
        raise ValueError("CIA interpolation fractions must be within [0, 1]")
    if np.all(weight == 0.0):
        return left.copy()
    if np.all(weight == 1.0):
        return right.copy()

    zero_endpoint = ((left == 0.0) & (1.0 - weight > 0.0)) | (
        (right == 0.0) & (weight > 0.0)
    )
    left_log = np.zeros_like(left)
    right_log = np.zeros_like(right)
    np.log(left, out=left_log, where=left > 0.0)
    np.log(right, out=right_log, where=right > 0.0)
    result = np.exp((1.0 - weight) * left_log + weight * right_log)
    result[zero_endpoint] = 0.0
    if not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("zero-aware CIA interpolation produced invalid values")
    return result


def _spectral_resample_zero_log(
    source_wavenumber: NDArray[np.float64],
    source_alpha: NDArray[np.float64],
    target_wavenumber: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Match PICASO's log-alpha interpolation; use zero outside support."""

    source = np.asarray(source_wavenumber, dtype=float)
    alpha = np.asarray(source_alpha, dtype=float)
    target = np.asarray(target_wavenumber, dtype=float)
    if (
        source.ndim != 1
        or alpha.shape != source.shape
        or target.ndim != 1
        or np.any(~np.isfinite(source))
        or np.any(~np.isfinite(alpha))
        or np.any(~np.isfinite(target))
        or np.any(np.diff(source) <= 0.0)
        or np.any(alpha < 0.0)
    ):
        raise ValueError("CIA spectral resampling axes or coefficients are invalid")
    result = np.zeros(target.shape, dtype=float)
    inside = (target >= source[0]) & (target <= source[-1])
    if not np.any(inside):
        return result
    query = target[inside]
    upper = np.searchsorted(source, query, side="left")
    upper = np.clip(upper, 0, source.size - 1)
    exact = source[upper] == query
    sampled = np.zeros(query.shape, dtype=float)
    sampled[exact] = alpha[upper[exact]]
    between = ~exact
    if np.any(between):
        upper_between = upper[between]
        lower_between = upper_between - 1
        fraction = (query[between] - source[lower_between]) / (
            source[upper_between] - source[lower_between]
        )
        sampled[between] = _log_interpolate_with_exact_zeros(
            alpha[lower_between],
            alpha[upper_between],
            fraction,
        )
    result[inside] = sampled
    return result


def _temperature_resample_zero_log(
    temperature_grid: NDArray[np.float64],
    alpha_by_temperature: NDArray[np.float64],
    requested_temperature: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Clamp only temperature lookup and use PICASO inverse-T log interpolation."""

    grid = np.asarray(temperature_grid, dtype=float)
    alpha = np.asarray(alpha_by_temperature, dtype=float)
    requested = np.asarray(requested_temperature, dtype=float)
    if (
        grid.ndim != 1
        or grid.size < 2
        or alpha.ndim != 2
        or alpha.shape[0] != grid.size
        or requested.ndim != 1
        or np.any(~np.isfinite(grid))
        or np.any(~np.isfinite(requested))
        or np.any(grid <= 0.0)
        or np.any(requested <= 0.0)
        or np.any(np.diff(grid) <= 0.0)
        or np.any(~np.isfinite(alpha))
        or np.any(alpha < 0.0)
    ):
        raise ValueError("CIA temperature lookup inputs are invalid")

    clipped = np.clip(requested, grid[0], grid[-1])
    output = np.empty((requested.size, alpha.shape[1]), dtype=float)
    for layer, temperature in enumerate(clipped):
        if temperature <= grid[0]:
            lower, upper, fraction = 0, 1, 0.0
        elif temperature >= grid[-1]:
            lower, upper, fraction = grid.size - 2, grid.size - 1, 1.0
        else:
            upper = int(np.searchsorted(grid, temperature, side="right"))
            lower = upper - 1
            inverse = 1.0 / temperature
            inverse_lower = 1.0 / grid[lower]
            inverse_upper = 1.0 / grid[upper]
            fraction = (inverse - inverse_lower) / (inverse_upper - inverse_lower)
        output[layer] = _log_interpolate_with_exact_zeros(
            alpha[lower], alpha[upper], fraction
        )
    return output


def _normalize_tables(
    tables: Mapping[str, Any],
) -> tuple[dict[str, CiaTable], dict[str, Any]]:
    if "tables" in tables:
        payload = tables
        table_map = payload["tables"]
        identifiers = dict(payload.get("identifiers", {}))
    else:
        table_map = tables
        identifiers = {}
    expected = set(CIA_SOURCE_FILES)
    if set(table_map) != expected:
        raise ValueError(f"CIA tables must be exactly {sorted(expected)}")
    validated: dict[str, CiaTable] = {}
    for pair, table in table_map.items():
        if not isinstance(table, CiaTable):
            raise TypeError(f"{pair} must be a ROBERT CiaTable")
        if table.unit != CIA_UNIT:
            raise ValueError(f"{pair} CIA unit must be {CIA_UNIT!r}")
        required_slot = "H2-H2_normal" if pair == "H2-H2" else "H2-He_normal"
        if table.pair_order[PICASO_NORMAL_PAIR_INDEX[pair]] != required_slot:
            raise ValueError(f"{pair} normal-hydrogen slot is missing")
        validated[pair] = table
    return validated, identifiers


def install_picaso_cia(forward: Any, tables: Mapping[str, Any]) -> dict[str, Any]:
    """Install only shared H2-H2/H2-He coefficients in PICASO's native CIA hook.

    This leaves PICASO's atmosphere and native ``compute_opacity`` path intact.
    The custom hook fills ``opacity.continuum_opa`` with coefficients in
    PICASO's native cm^-1 amagat^-2 units. PICASO then applies the actual
    atmosphere pair abundances and layer optical-depth factor.
    """

    table_map, identifiers = _normalize_tables(tables)
    opacity = getattr(forward, "opacity", None)
    if opacity is None:
        raise TypeError("forward must expose a PICASO opacity object")
    if not hasattr(opacity, "wno") or not hasattr(opacity, "get_opacities"):
        raise TypeError("forward opacity is not a PICASO resort-rebin object")
    target_wavenumber = np.asarray(opacity.wno, dtype=float)
    if (
        target_wavenumber.ndim != 1
        or target_wavenumber.size < 1
        or np.any(~np.isfinite(target_wavenumber))
        or np.any(target_wavenumber < 0.0)
    ):
        raise ValueError("PICASO native wavenumber grid is invalid")

    prior_installation = getattr(forward, "_shared_cia_installation", None)
    identity = {key: value.get("sha256", "") for key, value in identifiers.items()}
    if prior_installation is not None:
        if prior_installation["identifiers"] == identity:
            return prior_installation
        raise RuntimeError("a different shared CIA bundle is already installed")

    spectral_tables: dict[str, NDArray[np.float64]] = {}
    for pair, table in table_map.items():
        source_index = PICASO_NORMAL_PAIR_INDEX[pair]
        source_values = np.asarray(table.k_cia[source_index], dtype=float)
        spectral_tables[pair] = np.vstack(
            [
                _spectral_resample_zero_log(
                    np.asarray(table.wavenumber_cm_inverse, dtype=float),
                    source_values[temp_index],
                    target_wavenumber,
                )
                for temp_index in range(table.temperature_K.size)
            ]
        )

    continuum_names = [PICASO_CONTINUUM_NAMES[pair] for pair in CIA_SOURCE_FILES]

    def get_shared_cia(self: Any, atmosphere: Any) -> None:
        layer_temperature = np.asarray(atmosphere.layer["temperature"], dtype=float)
        n_layer = int(atmosphere.c.nlayer)
        if (
            layer_temperature.shape != (n_layer,)
            or np.any(~np.isfinite(layer_temperature))
            or np.any(layer_temperature <= 0.0)
        ):
            raise ValueError("PICASO layer temperatures are invalid for CIA")

        requested_pairs = [
            tuple(str(part) for part in pair) for pair in atmosphere.continuum_molecules
        ]
        key_to_pair = {
            "H2H2": "H2-H2",
            "H2He": "H2-He",
        }
        requested_keys = {"".join(pair) for pair in requested_pairs}
        if requested_keys != set(key_to_pair):
            raise ValueError(
                "PICASO atmosphere must request exactly H2-H2 and H2-He CIA"
            )
        coefficients: dict[str, NDArray[np.float64]] = {}
        for pair in requested_pairs:
            key = "".join(pair)
            if key not in key_to_pair:
                raise ValueError(
                    f"unexpected PICASO continuum pair {pair!r}; shared hook permits H2-H2 and H2-He only"
                )
            source_pair = key_to_pair[key]
            table = table_map[source_pair]
            coefficient = _temperature_resample_zero_log(
                np.asarray(table.temperature_K, dtype=float),
                spectral_tables[source_pair],
                layer_temperature,
            )
            if coefficient.shape != (n_layer, target_wavenumber.size):
                raise ValueError(f"{source_pair} CIA output shape is inconsistent")
            coefficients[key] = coefficient
        self.continuum_opa = coefficients

    opacity.avail_continuum = continuum_names
    opacity.get_continuum = MethodType(get_shared_cia, opacity)
    install_payload = {
        "identifiers": identity,
        "pairs": list(CIA_SOURCE_FILES),
        "continuum_names": continuum_names,
        "unit": CIA_UNIT,
        "spectral_interpolation": "log coefficient linear in wavenumber; zero outside source support",
        "temperature_interpolation": "log coefficient linear in inverse temperature; endpoint lookup clamped",
        "optical_depth_path": "PICASO native compute_opacity with true atmosphere pair VMRs",
        "source_identifiers": identifiers,
    }
    setattr(forward, "_shared_cia_installation", install_payload)
    return install_payload


def run_synthetic_self_test() -> None:
    """Check zero-safe spectral support and clamped inverse-T interpolation."""

    from types import SimpleNamespace

    from robert_exoplanets.rt.extinction import DEFAULT_CIA_PAIR_ORDER

    wavenumber = np.array([100.0, 200.0, 300.0])
    temperature = np.array([100.0, 200.0, 400.0])
    coefficients = np.ones((len(DEFAULT_CIA_PAIR_ORDER), 3, 3), dtype=float)
    coefficients[2] = np.array([[1.0, 4.0, 0.0], [4.0, 16.0, 0.0], [16.0, 64.0, 0.0]])
    coefficients[3] = np.array([[2.0, 8.0, 0.0], [8.0, 32.0, 0.0], [32.0, 128.0, 0.0]])
    h2h2 = CiaTable(
        wavenumber_cm_inverse=wavenumber,
        temperature_K=temperature,
        k_cia=coefficients,
    )
    h2he_coefficients = coefficients.copy()
    h2he_coefficients[2] = 0.0
    h2he_coefficients[3] = coefficients[3]
    h2he = CiaTable(
        wavenumber_cm_inverse=wavenumber,
        temperature_K=temperature,
        k_cia=h2he_coefficients,
    )
    forward = SimpleNamespace(
        opacity=SimpleNamespace(
            wno=np.array([50.0, 100.0, 150.0, 200.0, 300.0, 350.0]),
            get_opacities=object(),
            avail_continuum=[],
            continuum_opa={},
        )
    )
    tables = {"tables": {"H2-H2": h2h2, "H2-He": h2he}, "identifiers": {}}
    install_payload = install_picaso_cia(forward, tables)
    atmosphere = SimpleNamespace(
        layer={"temperature": np.array([50.0, 200.0, 800.0])},
        c=SimpleNamespace(nlayer=3),
        continuum_molecules=[["H2", "H2"], ["H2", "He"]],
    )
    atmosphere_before = atmosphere.layer["temperature"].copy()
    forward.opacity.get_continuum(atmosphere)
    if not np.array_equal(atmosphere.layer["temperature"], atmosphere_before):
        raise AssertionError("CIA hook modified the atmosphere temperature profile")
    if set(forward.opacity.continuum_opa) != {"H2H2", "H2He"}:
        raise AssertionError(
            "CIA hook did not restrict output to the two requested pairs"
        )
    if set(forward.opacity.avail_continuum) != {"H2H2", "H2He"}:
        raise AssertionError("CIA hook did not restrict PICASO's available pairs")
    h2h2_output = forward.opacity.continuum_opa["H2H2"]
    h2he_output = forward.opacity.continuum_opa["H2He"]
    if h2h2_output.shape != (3, 6) or h2he_output.shape != (3, 6):
        raise AssertionError("CIA hook returned an invalid layer/spectral shape")
    if np.any(h2h2_output[:, 0] != 0.0) or np.any(h2h2_output[:, -1] != 0.0):
        raise AssertionError("CIA hook must return zero outside spectral support")
    if np.any(h2h2_output[:, 4] != 0.0) or np.any(h2he_output[:, 4] != 0.0):
        raise AssertionError("exact zero CIA coefficients were not preserved")
    if not np.allclose(h2h2_output[0, 1:4], [1.0, 2.0, 4.0]):
        raise AssertionError("low-temperature CIA lookup was not clamped")
    if not np.allclose(h2h2_output[1, 1:4], [4.0, 8.0, 16.0]):
        raise AssertionError("PICASO-style inverse-temperature interpolation failed")
    if not np.allclose(h2h2_output[2, 1:4], [16.0, 32.0, 64.0]):
        raise AssertionError("high-temperature CIA lookup was not clamped")
    if (
        install_payload["optical_depth_path"]
        != "PICASO native compute_opacity with true atmosphere pair VMRs"
    ):
        raise AssertionError(
            "CIA hook no longer uses PICASO native optical-depth accumulation"
        )
    missing_pair_atmosphere = SimpleNamespace(
        layer={"temperature": np.array([200.0])},
        c=SimpleNamespace(nlayer=1),
        continuum_molecules=[["H2", "H2"]],
    )
    try:
        forward.opacity.get_continuum(missing_pair_atmosphere)
    except ValueError as exc:
        if "exactly H2-H2 and H2-He" not in str(exc):
            raise
    else:
        raise AssertionError("CIA hook accepted an atmosphere missing a shared pair")


if __name__ == "__main__":
    run_synthetic_self_test()
    print("synthetic shared PICASO CIA checks passed")
