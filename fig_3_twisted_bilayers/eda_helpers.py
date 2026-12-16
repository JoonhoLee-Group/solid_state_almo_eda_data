from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.constants import physical_constants

    hartree_to_eV = physical_constants["Hartree energy in eV"][0]
    bohr_in_ang = physical_constants["Bohr radius"][0] * 1e10
except ImportError:
    hartree_to_eV = 27.211386245988
    bohr_in_ang = 0.529177210903

PERIODIC_IMAGE_OFFSETS = np.array(
    np.meshgrid(
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        indexing="ij",
    )
).reshape(3, -1).T


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def load_one_json(data_dir: Path, name_or_stem_or_substring: str) -> dict[str, Any] | None:
    """
    Loads exactly one JSON.

    Priority:
      1) exact path if it exists
      2) exact with '.json' appended if needed
      3) directory scan: first file whose name contains the substring

    Returns: {"name": filename, "data": parsed_json} or None.
    """
    candidate = data_dir / name_or_stem_or_substring
    if candidate.is_file():
        return {"name": candidate.name, "data": _read_json(candidate)}

    if not name_or_stem_or_substring.lower().endswith(".json"):
        candidate2 = data_dir / f"{name_or_stem_or_substring}.json"
        if candidate2.is_file():
            return {"name": candidate2.name, "data": _read_json(candidate2)}

    matches = sorted(
        p for p in data_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".json"
        and name_or_stem_or_substring.lower() in p.name.lower()
    )
    if not matches:
        _warn(f"No JSON found matching '{name_or_stem_or_substring}' in {data_dir}/")
        return None
    if len(matches) > 1:
        _warn(f"Multiple JSONs match '{name_or_stem_or_substring}'; using '{matches[0].name}'")
    return {"name": matches[0].name, "data": _read_json(matches[0])}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        _warn(f"Invalid JSON in '{path.name}': {e}")
        return {}
    except OSError as e:
        _warn(f"Cannot open '{path.name}': {e}")
        return {}


def pad_staggered(seqs: Any, pad_value=np.nan, dtype=float) -> np.ndarray:
    """
    Turns a list of 1D sequences of different lengths into a 2D padded array.
    If `seqs` is a single 1D list, it is treated as one row.
    """
    if seqs is None:
        return np.empty((0, 0), dtype=dtype)

    # Treat a single 1D list as one "row"
    if isinstance(seqs, (list, tuple)) and seqs and isinstance(seqs[0], (int, float)):
        seqs = [seqs]

    seqs = [np.asarray(s, dtype=dtype) for s in (seqs or [])]
    if not seqs:
        return np.empty((0, 0), dtype=dtype)

    max_len = max(len(s) for s in seqs)
    out = np.full((len(seqs), max_len), pad_value, dtype=dtype)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out


# A phase is kept only if its EDA energy key is present.
PHASE_REQUIRES = {
    "ct_orbs": "charge_transfer",
    "pol_orbs": "polarization",
    "frz_orbs": "frozen",
}


def get_eda_from_json(qcpbc_data: dict[str, Any]) -> dict[str, Any]:
    """
    Extracts the orbital energies + k-point structure from one QCPBC JSON,
    converting energies to eV.

    Output keys (typical):
      - "kpts" (list-of-blocks)
      - "ct_orbs"
      - "pol_orbs_0", "pol_orbs_1"
      - "frz_orbs_0", "frz_orbs_1"
      - "frgm_orbs_0", "frgm_orbs_1"
    """
    raw = qcpbc_data.get("data", {}) or {}
    if not raw:
        return {}

    lattice_vecs = np.asarray(raw.get("lattice_vectors", []), dtype=float)
    if lattice_vecs.shape != (3, 3):
        _warn(f"{qcpbc_data.get('name','<json>')}: missing/invalid lattice_vectors")
        return {}

    def to_rel_kpt(kvec: Any) -> np.ndarray:
        kvec = np.asarray(kvec, dtype=float)
        return lattice_vecs @ kvec / (bohr_in_ang * 2.0 * np.pi)

    out: dict[str, Any] = {}

    # --- final_calc (CT) ---
    final_calc = raw.get("final_calc", {}) or {}
    if "orbital_energies" in final_calc:
        out["ct_orbs"] = pad_staggered(final_calc["orbital_energies"])
    if "kpts" in final_calc:
        kpts_blocks = final_calc["kpts"] or []
        rel_blocks: list[list[np.ndarray]] = []
        for block in kpts_blocks:
            rel_blocks.append([to_rel_kpt(kvec) for kvec in (block or [])])
        out["kpts"] = rel_blocks

    # --- scfmi polarization ---
    scfmi = raw.get("scfmi", {}) or {}
    nfrgm = 0
    for key, frag in scfmi.items():
        if not key.startswith("frgmt_"):
            continue
        if isinstance(frag, dict) and "orbital_energies" in frag:
            out[f"pol_orbs_{nfrgm:d}"] = pad_staggered(frag["orbital_energies"])
        nfrgm += 1

    # --- scfmi frozen ---
    frz = (scfmi.get("frz", {}) or {}) if isinstance(scfmi, dict) else {}
    nfrgm = 0
    for key, frag in frz.items():
        if not key.startswith("frgmt_"):
            continue
        if isinstance(frag, dict) and "orbital_energies" in frag:
            out[f"frz_orbs_{nfrgm:d}"] = pad_staggered(frag["orbital_energies"])
        nfrgm += 1

    # --- fragmo fragments ---
    fragmo = raw.get("fragmo", {}) or {}
    nfrgm = 0
    for key, frag in fragmo.items():
        if not key.startswith("frgmt_"):
            continue
        if isinstance(frag, dict) and "orbital_energies" in frag:
            out[f"frgm_orbs_{nfrgm:d}"] = pad_staggered(frag["orbital_energies"])
        nfrgm += 1

    # Guard against incomplete runs: keep a phase only if its EDA energy is present
    # (sp monolayers have no "eda" block and are left alone).
    eda = raw.get("eda", {}) or {}
    if eda:
        dropped = []
        # final_calc may be a fragment SCF in an incomplete run; keep CT only if its
        # energy matches the EDA charge-transfer energy.
        ct_energy = (raw.get("final_calc", {}) or {}).get("energy")
        if ("charge_transfer" in eda and ct_energy is not None
                and abs(ct_energy - eda["charge_transfer"]) > 1e-6):
            _warn(f"{qcpbc_data.get('name', '<json>')}: final_calc is not the "
                  "charge-transfer calculation; dropping its bands")
            eda = {k: v for k, v in eda.items() if k != "charge_transfer"}
        for prefix, energy_key in PHASE_REQUIRES.items():
            if energy_key in eda:
                continue
            dropped += [k for k in list(out) if k.startswith(prefix)]
            for k in [k for k in list(out) if k.startswith(prefix)]:
                out.pop(k)
        if dropped:
            _warn(f"{qcpbc_data.get('name', '<json>')}: still running; dropped "
                  + ", ".join(sorted(dropped)))

    # If ct_orbs has no more bands than a fragment, final_calc was a fragment SCF; drop
    # it. Fragments are counted from the raw file.
    ct = out.get("ct_orbs")
    n_frag = sum(1 for key in (raw.get("fragmo", {}) or {}) if key.startswith("frgmt_"))
    frag_bands = [a.shape[1] for k, a in out.items()
                  if k != "ct_orbs" and "orbs" in k
                  and isinstance(a, np.ndarray) and a.ndim == 2]
    if (isinstance(ct, np.ndarray) and ct.ndim == 2 and n_frag > 1 and frag_bands
            and ct.shape[1] <= max(frag_bands)):
        _warn(f"{qcpbc_data.get('name', '<json>')}: final_calc has {ct.shape[1]} bands, "
              f"no more than one fragment's {max(frag_bands)}, so it is not the "
              "supersystem; dropping its bands")
        out.pop("ct_orbs")

    # convert energy arrays to eV
    for k, v in list(out.items()):
        if isinstance(v, np.ndarray) and v.ndim == 2 and ("orbs" in k.lower()):
            out[k] = v * hartree_to_eV

    return out


_BAND_GAP_EDA_ROW = re.compile(
    r"^\s*(PBC|Frz|Pol)\s+Frgm\s+(\d+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*$"
)


def read_band_gap_eda(path: Path) -> dict[tuple[str, int], tuple[float, float, float]]:
    """Read the 'Band Gap EDA (eV)' table printed at the end of a QCPBC EDA output.

    Returns {(stage, fragment): (gap, vbm, cbm)} for stages "PBC" (the isolated
    fragments), "Frz" and "Pol". Used as a fallback when the JSON lacks fragmo energies.
    """
    table: dict[tuple[str, int], tuple[float, float, float]] = {}
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            inside = False
            for line in fh:
                if "Band Gap EDA" in line:
                    inside = True
                    continue
                if not inside:
                    continue
                match = _BAND_GAP_EDA_ROW.match(line)
                if match:
                    table[(match.group(1), int(match.group(2)))] = (
                        float(match.group(3)), float(match.group(4)), float(match.group(5))
                    )
                elif line.startswith(" Charge Transfer"):
                    break
    except OSError as e:
        _warn(f"Cannot read band-gap EDA table from '{path.name}': {e}")
        return {}
    return table


def frgm_gap_from_out(out_dir: Path, pattern: str) -> float:
    """Isolated-fragment band gap (eV) from the 'PBC Frgm' rows of the EDA output.

    Matches how plot_data_panel forms a gap from two fragments: the gap runs from the
    higher of the two fragment VBMs to the lower of the two CBMs.
    """
    matches = sorted(out_dir.glob(pattern))
    if not matches:
        _warn(f"No EDA output matching '{pattern}' in {out_dir}/")
        return float("nan")
    if len(matches) > 1:
        _warn(f"Multiple outputs match '{pattern}'; using '{matches[-1].name}'")

    table = read_band_gap_eda(matches[-1])
    rows = [table.get(("PBC", i)) for i in (0, 1)]
    if any(r is None for r in rows):
        _warn(f"No 'PBC Frgm' rows in '{matches[-1].name}'")
        return float("nan")

    vbm_max = max(r[1] for r in rows)
    cbm_min = min(r[2] for r in rows)
    return float(cbm_min - vbm_max)


_kidx_re = re.compile(r"_(\d+)\.json$", re.IGNORECASE)


def load_kpoint_series(
    data_dir: Path,
    base_name: str,
    stacking: str,
    *,
    k_indices: list[int] | None,
    filename_template: str,
) -> list[dict[str, Any]]:
    """
    Loads per-kpoint JSONs for one stacking.

    If k_indices is None:
      auto-scan files matching '{stacking}_{base_name}_*.json' and sort by numeric suffix.

    Returns list of {"name": filename, "data": json}.
    """
    results: list[dict[str, Any]] = []

    if k_indices is None:
        # e.g. "AA_MoS2WSe2_" for files like "AA_MoS2WSe2_0.json"
        prefix = f"{stacking}_{base_name}_"
        candidates = []
        for p in data_dir.iterdir():
            if not (p.is_file() and p.suffix.lower() == ".json"):
                continue
            if not p.name.startswith(prefix):
                continue
            m = _kidx_re.search(p.name)
            if not m:
                continue
            candidates.append((int(m.group(1)), p))

        for _, p in sorted(candidates, key=lambda t: t[0]):
            results.append({"name": p.name, "data": _read_json(p)})

        if not results:
            _warn(f"No per-kpoint JSONs found for stacking '{stacking}' (prefix '{prefix}').")
        return results

    # explicit indices
    for kidx in k_indices:
        fname = filename_template.format(base_name=base_name, stacking=stacking, kidx=kidx)
        path = data_dir / fname
        if not path.is_file():
            _warn(f"Missing k-point JSON for stacking '{stacking}': {fname}")
            continue
        results.append({"name": fname, "data": _read_json(path)})

    if not results:
        _warn(f"No usable k-point JSONs loaded for stacking '{stacking}'.")
    return results


def load_series(data_dir: Path, prefix: str) -> list[dict[str, Any]]:
    """Load every '<prefix><n>.json' in data_dir, ordered by the numeric suffix.

    Used for datasets split one file per k-point, such as the k-path scan's
    <stacking>_data/ folders.
    """
    if not data_dir.is_dir():
        _warn(f"No such directory: {data_dir}")
        return []

    found: list[tuple[int, Path]] = []
    for path in data_dir.iterdir():
        if not (path.is_file() and path.suffix.lower() == ".json"):
            continue
        if not path.name.startswith(prefix):
            continue
        m = _kidx_re.search(path.name)
        if m:
            found.append((int(m.group(1)), path))

    if not found:
        _warn(f"No files matching '{prefix}*.json' in {data_dir}/")
        return []

    return [{"name": p.name, "data": _read_json(p)} for _, p in sorted(found)]


def _irred_kpts_from_blocks(kpts_blocks: Any) -> np.ndarray:
    """
    kpts_blocks is list-of-blocks; irreducible point is block[0].
    Returns array shape (n_irred, 3).
    """
    if not kpts_blocks:
        return np.empty((0, 3), dtype=float)

    irred = []
    for block in kpts_blocks:
        if not block:
            continue
        irred.append(np.asarray(block[0], dtype=float))
    return np.asarray(irred, dtype=float) if irred else np.empty((0, 3), dtype=float)


def collect_irreducible_kpoints(eda_dicts: list[dict[str, Any]]) -> np.ndarray:
    """Collect the irreducible k-points from a list of extracted EDA dicts."""

    arrays = [_irred_kpts_from_blocks(d.get("kpts", None)) for d in eda_dicts]
    arrays = [a for a in arrays if a.size]
    if not arrays:
        return np.empty((0, 3), dtype=float)
    return np.vstack(arrays)


def periodic_distances(points: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Minimum distance from each point to target over nearby reciprocal images."""

    points = np.asarray(points, dtype=float)
    target = np.asarray(target, dtype=float)
    if points.size == 0:
        return np.asarray([], dtype=float)

    distances = [
        np.linalg.norm(points + offset - target, axis=1)
        for offset in PERIODIC_IMAGE_OFFSETS
    ]
    return np.min(np.vstack(distances), axis=0)


def merge_eda_dicts_along_kpath(
    eda_dicts: list[dict[str, Any]],
    k_path: np.ndarray,
    *,
    kpts_key: str = "kpts",
    atol: float = 1e-4,
) -> dict[str, Any]:
    """
    Merges multiple flat EDA dicts onto a common k_path.

    For each key containing "orbs", we build an array of shape (len(k_path), n_bands)
    and fill rows by matching k_path points to each dict's irreducible k-points.

    Robustness: if some kpoint-file is missing certain keys, we still fill from other
    dicts if possible.
    """
    k_path = np.asarray(k_path, dtype=float)
    n_k = len(k_path)

    orb_keys = sorted({
        k for d in eda_dicts for k, v in d.items()
        if ("orbs" in k.lower()) and isinstance(v, np.ndarray) and v.ndim == 2
    })

    def infer_nbands(key: str) -> int:
        for d in eda_dicts:
            a = d.get(key, None)
            if isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[1] > 0:
                return int(a.shape[1])
        return 0

    out: dict[str, Any] = {kpts_key: k_path.copy()}
    for key in orb_keys:
        nb = infer_nbands(key)
        out[key] = np.full((n_k, nb), np.nan, dtype=float)

    irred_list = []
    for d in eda_dicts:
        irred_list.append(_irred_kpts_from_blocks(d.get(kpts_key, None)))

    # Fill: for each k-path point and each key, take first dict that matches and has that key
    for i, kp in enumerate(k_path):
        for key in orb_keys:
            arr_out = out[key]
            if arr_out.shape[1] == 0:
                continue
            if not np.isnan(arr_out[i, 0]):
                continue  # already filled

            nb = arr_out.shape[1]
            for d, irred in zip(eda_dicts, irred_list):
                a = d.get(key, None)
                if not (isinstance(a, np.ndarray) and a.ndim == 2):
                    continue
                if a.shape[1] != nb:
                    _warn(
                        f"Inconsistent band count for '{key}': expected {nb}, "
                        f"got {a.shape[1]}; skipping one file."
                    )
                    continue
                if irred.size == 0:
                    continue

                diffs = periodic_distances(irred, kp)
                j = int(np.argmin(diffs))
                if diffs[j] <= atol and j < a.shape[0]:
                    arr_out[i, :] = a[j, :]
                    break

    return out


def get_vbm_cbm_from_merged(
    eda_merged: dict[str, Any],
    *,
    key: str,
    homo_idx: int,
) -> tuple[float, float]:
    """
    Returns (VBM, CBM) in eV using absolute energies (no shifting).
    """
    a = eda_merged.get(key, None)
    if not (isinstance(a, np.ndarray) and a.ndim == 2 and a.size):
        _warn(f"Missing or invalid '{key}' in merged EDA dict.")
        return (np.nan, np.nan)
    if a.shape[1] <= homo_idx + 1:
        _warn(f"Not enough bands in '{key}': need >= {homo_idx+2}, got {a.shape[1]}.")
        return (np.nan, np.nan)

    vb = a[:, homo_idx]
    cb = a[:, homo_idx + 1]
    return (float(np.nanmax(vb)), float(np.nanmin(cb)))
