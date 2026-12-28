#!/usr/bin/env python3
"""Verify the authentic public Core registry locks used by this Assist source."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

CORE_RUST_PACKAGES = {
    "adam_core",
    "adam_core_rs_autodiff",
    "adam_core_rs_coords",
    "adam_core_rs_kernel_data",
    "adam_core_rs_orbit_determination",
    "adam_core_rs_spice",
}
CORE_090_RUST_CHECKSUMS = {
    "adam_core": "e700af6b9077851f8417e4d0e16f305a7be9e6a64da4a319fe984a0146d22f38",
    "adam_core_rs_autodiff": "a7ee83114633615909fa63a0dd2664b4d3458d07b233ebe569b0f73cc80a12cd",
    "adam_core_rs_coords": "727670d8bbcacd8814d3148ac9718fe07b3c186a84f4bf66a81833e033e59974",
    "adam_core_rs_kernel_data": "5a64260f9eda65b2fce7ce46eb6e49c00d5e0dc5e130e9967ca5ff8f56871e81",
    "adam_core_rs_orbit_determination": "f6a8e9bd3f3dd84cc05b56884cf21468057bfb73eeaaf5e356af96fa93dfbd3a",
    "adam_core_rs_spice": "2045749d6e1a599be586c8e2b01cfda846be0b15b45179a3a6f48af3b4bf5329",
}
CORE_090_WHEEL_HASHES = {
    "adam_core-0.9.0-cp311-cp311-macosx_10_12_x86_64.whl": "sha256:6442edd17b5ab7878e0d1d8c803d47ea826feef0115e9ff34cd9e3570157042b",
    "adam_core-0.9.0-cp311-cp311-macosx_11_0_arm64.whl": "sha256:852d09f00cb63dad9f9c3d0823654e073113b7a450874529feaddc326c20e1b3",
    "adam_core-0.9.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:add5b1bee032af6aaacd8254c3f99e53b1009028540b2be65673c5c5d0f0a561",
    "adam_core-0.9.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:a45ca21ebf7df388d73504be549762bc7ccb2df9298aca6772471662f5f73315",
    "adam_core-0.9.0-cp312-cp312-macosx_10_12_x86_64.whl": "sha256:2f4192246a1e807d01444928a309e7c71eb847ec3aa48ea1c846ac9a2309c610",
    "adam_core-0.9.0-cp312-cp312-macosx_11_0_arm64.whl": "sha256:873fec3c9f9f9496b7a774615f25029ddee5fdc0cf8fcae7a9830b0ae181b3c5",
    "adam_core-0.9.0-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:c5f06fdc3d6700c4509d72487f5142d9c6a3f0321c8ecc3e53199afe18c95eae",
    "adam_core-0.9.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:31022f5a1d1f4e041b730bc176475516a2e5e3523ca80cefdc273eec70c720a9",
    "adam_core-0.9.0-cp313-cp313-macosx_10_12_x86_64.whl": "sha256:b3c2cb252be6117f9cea9c70208c685be650a2ca07d1f451430286557fae50bd",
    "adam_core-0.9.0-cp313-cp313-macosx_11_0_arm64.whl": "sha256:3a3999e89e7079ff1f67e10d2a6a38ca1c32cab1badd2108f6bcc6776ca6cac4",
    "adam_core-0.9.0-cp313-cp313-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:3f8a5e8da57866e86e4010fc62e8c9cc5ca0dddb2c0a5a0742ae8f29ab278ef8",
    "adam_core-0.9.0-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:ef04fe936591a7783caa3edbc272def0b7dff7606e9dc1472713b8205f40b051",
    "adam_core-0.9.0-cp314-cp314-macosx_10_12_x86_64.whl": "sha256:b89aebb367a0dd85767a833c3dd8d97154b911fb9beaadccd0afd5cf1d7e0ce6",
    "adam_core-0.9.0-cp314-cp314-macosx_11_0_arm64.whl": "sha256:e2b320958f5312b53eabd2099f3b160eb50c0b769072b42f75b284c909a55167",
    "adam_core-0.9.0-cp314-cp314-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:5692c1d1f9b9abd2a1453c136a9d518beab7b5ee16d33988d939da15b34970c4",
    "adam_core-0.9.0-cp314-cp314-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:079e6af2395c2c8baa2a2a58b16586dd24ced0c612fd2ea436af4b7bab4ccd02",
}
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
PDM_NON_REGISTRY_SOURCE_KEYS = frozenset(
    {
        "git",
        "hg",
        "svn",
        "bzr",
        "vcs",
        "ref",
        "revision",
        "subdirectory",
        "path",
        "file",
        "editable",
        "url",
    }
)
RUST_ROOT_PACKAGE = "adam_assist"


def verify_python_lock(repo: Path, core_version: str) -> None:
    lock_path = repo / "pdm.lock"
    with lock_path.open("rb") as stream:
        lock = tomllib.load(stream)
    lock_packages = lock.get("package")
    if not isinstance(lock_packages, list):
        raise ValueError("pdm.lock package inventory is missing")  # noqa: TRY004
    non_registry_sources = sorted(
        (
            str(package.get("name", "<unnamed>")),
            sorted(PDM_NON_REGISTRY_SOURCE_KEYS.intersection(package)),
        )
        for package in lock_packages
        if PDM_NON_REGISTRY_SOURCE_KEYS.intersection(package)
    )
    if non_registry_sources:
        raise ValueError(
            "pdm.lock must be registry-only; non-registry sources: "
            f"{non_registry_sources}"
        )
    core_matches = [
        package for package in lock_packages if package.get("name") == "adam-core"
    ]
    if len(core_matches) != 1:
        raise ValueError(
            f"pdm.lock must contain one adam-core, found {len(core_matches)}"
        )
    core = core_matches[0]
    if core.get("version") != core_version:
        raise ValueError(f"pdm.lock adam-core {core.get('version')} != {core_version}")
    files = core.get("files")
    if not isinstance(files, list) or len(files) != 16:
        raise ValueError("pdm.lock adam-core must contain the 16 release wheel hashes")
    prefix = f"adam_core-{core_version}-"
    file_names = [str(item.get("file", "")) for item in files]
    if len(set(file_names)) != 16 or any(
        not file_name.startswith(prefix) for file_name in file_names
    ):
        raise ValueError("pdm.lock adam-core files do not match the release version")
    locked_files = {
        str(item.get("file", "")): str(item.get("hash", "")) for item in files
    }
    if core_version == "0.9.0" and locked_files != CORE_090_WHEEL_HASHES:
        raise ValueError("pdm.lock adam-core wheel hashes do not match public 0.9.0")
    if any(not value.startswith("sha256:") for value in locked_files.values()):
        raise ValueError("pdm.lock adam-core registry hashes are missing")


def verify_rust_lock(repo: Path, core_version: str) -> None:
    lock_path = repo / "rust" / "adam_assist_rs" / "Cargo.lock"
    with lock_path.open("rb") as stream:
        lock = tomllib.load(stream)
    lock_packages = lock.get("package")
    if not isinstance(lock_packages, list):
        raise ValueError("Cargo.lock package inventory is missing")  # noqa: TRY004
    root_packages = [
        package for package in lock_packages if package.get("name") == RUST_ROOT_PACKAGE
    ]
    if len(root_packages) != 1 or "source" in root_packages[0]:
        raise ValueError(
            f"Cargo.lock must contain exactly one source-less {RUST_ROOT_PACKAGE} root"
        )
    root_package = root_packages[0]
    non_registry_packages = sorted(
        str(package.get("name", "<unnamed>"))
        for package in lock_packages
        if package is not root_package
        and (package.get("source") != CRATES_IO_SOURCE or not package.get("checksum"))
    )
    if non_registry_packages:
        raise ValueError(
            "Cargo.lock must be registry-only with checksums for every non-root "
            f"package; invalid packages: {non_registry_packages}"
        )
    packages: dict[str, list[dict[str, object]]] = {}
    for package in lock_packages:
        packages.setdefault(str(package["name"]), []).append(package)
    for name in sorted(CORE_RUST_PACKAGES):
        matches = packages.get(name, [])
        if len(matches) != 1:
            raise ValueError(
                f"Cargo.lock must contain one {name}, found {len(matches)}"
            )
        package = matches[0]
        if package.get("version") != core_version:
            raise ValueError(
                f"Cargo.lock {name} {package.get('version')} != {core_version}"
            )
        if package.get("source") != CRATES_IO_SOURCE or not package.get("checksum"):
            raise ValueError(f"Cargo.lock {name} must be registry-only")
        if (
            core_version == "0.9.0"
            and package.get("checksum") != CORE_090_RUST_CHECKSUMS[name]
        ):
            raise ValueError(
                f"Cargo.lock {name} checksum does not match public Core 0.9.0"
            )
    unused = lock.get("patch", {}).get("unused", [])
    non_registry_core_patches = sorted(
        package.get("name", "")
        for package in unused
        if str(package.get("name", "")).startswith("adam_core")
    )
    if non_registry_core_patches:
        raise ValueError(
            "Cargo.lock contains non-registry Core patches: "
            f"{non_registry_core_patches}"
        )
    for forbidden in ("zip", "zopfli"):
        if packages.get(forbidden):
            raise ValueError(f"Cargo.lock contains forbidden dependency {forbidden}")
    rawzip = packages.get("rawzip", [])
    if len(rawzip) != 1:
        raise ValueError(f"Cargo.lock must contain one rawzip, found {len(rawzip)}")
    rawzip_package = rawzip[0]
    if (
        rawzip_package.get("version") != "0.5.2"
        or rawzip_package.get("source") != CRATES_IO_SOURCE
        or not rawzip_package.get("checksum")
    ):
        raise ValueError("Cargo.lock rawzip must be registry-only version 0.5.2")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--core-version", required=True)
    parser.add_argument("--python-lock", action="store_true")
    parser.add_argument("--rust-lock", action="store_true")
    args = parser.parse_args()
    if not args.python_lock and not args.rust_lock:
        parser.error("select --python-lock and/or --rust-lock")
    if args.python_lock:
        verify_python_lock(args.repo, args.core_version)
    if args.rust_lock:
        verify_rust_lock(args.repo, args.core_version)
    print(f"verified registry-only Core {args.core_version} locks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
