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
CORE_091_RUST_CHECKSUMS = {
    "adam_core": "acb55f5db0f20ddf3059c576653c30f3921dfe3cef62e49d51c61b1d9c3b79ac",
    "adam_core_rs_autodiff": "aa8827ad14f01d2a51b88714e5d127bbe3309bdd2a8480808dc4854c331c96bf",
    "adam_core_rs_coords": "3d763f7417acc998c0a7b6b1f1637e3b6ce908d1a1e9911b4b0703d644e0396f",
    "adam_core_rs_kernel_data": "b1eae09cd3f63ce236b90a387fdb731dc4e3d21ac3fc736631ea7979e056e9a5",
    "adam_core_rs_orbit_determination": "12596aa9c994a6e44e5cc5249f40744b67e77f6ba93c7ecc3c312f594d040996",
    "adam_core_rs_spice": "fa37e3c40b35f39b9f1cde39d27b85c2628acabbceb0038c9c6ef5857f9a1ff8",
}
CORE_091_WHEEL_HASHES = {
    "adam_core-0.9.1-cp311-cp311-macosx_10_12_x86_64.whl": "sha256:bf6f2f47e4c20f0fc97dabdd7ec6b17df7c2b6d06d239e76fd42cdc4d4db435c",
    "adam_core-0.9.1-cp311-cp311-macosx_11_0_arm64.whl": "sha256:92912b5e39ac51c14d7e9be802ae67db62036b8e91413b5865902d6ad36eb361",
    "adam_core-0.9.1-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:c25edafee30b2c02837d9242bc71c41257ce3fb5c00e47cf2f3bd3a5bf0ee8d7",
    "adam_core-0.9.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:0093c5f10d958a5fb86a4750be4ece9dba7a2b444f375dac86917fe834cc84e0",
    "adam_core-0.9.1-cp312-cp312-macosx_10_12_x86_64.whl": "sha256:7b911120f150bc96103bcd7e19c105e236ebcf587f07fc5c3209f38e7c3d21bf",
    "adam_core-0.9.1-cp312-cp312-macosx_11_0_arm64.whl": "sha256:6275953c1112adea679801cd3db5a38668c960dfaae6ffabf8c4f9be16d671d2",
    "adam_core-0.9.1-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:cd41f9085e23d00e29343ceb8c553909be40597cd13cdd8977804bc7d2c91dd5",
    "adam_core-0.9.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:887b38fed1e4e063044cada98676d76f5178d50a39195c3cab258925764dc76f",
    "adam_core-0.9.1-cp313-cp313-macosx_10_12_x86_64.whl": "sha256:ce0624927a2888d85401070560881d22dc6e736b62f16d78d5b356ebd822c643",
    "adam_core-0.9.1-cp313-cp313-macosx_11_0_arm64.whl": "sha256:407a5a1961ed0012de3f6d1bc0e5933a06112418170fbc4d310ec8be1690c486",
    "adam_core-0.9.1-cp313-cp313-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:524e85ab9cc66dcf81c8bfa9ae346be67365da7b5398a6c47d5d948d3c5fecea",
    "adam_core-0.9.1-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:5aabd8b53f9b24ebcc15c457374ed7a275aff119bdf4ee303eb39b72868035f1",
    "adam_core-0.9.1-cp314-cp314-macosx_10_12_x86_64.whl": "sha256:03f00e82756552d503327c1a8a192250560c80e40f23cd108d2add5fbed63a2a",
    "adam_core-0.9.1-cp314-cp314-macosx_11_0_arm64.whl": "sha256:88f61ef7f76911a4747479959bfb78f888a350a1258b3ee3b665e7020aa641b8",
    "adam_core-0.9.1-cp314-cp314-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "sha256:0a2854a7278667a27e17b60f2124317daded16baa9feec8b3213d1ba6850bdb1",
    "adam_core-0.9.1-cp314-cp314-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "sha256:46442c82e5c6d7854de460218170db56017e9ad859ca5101ff63a8d7e7217300",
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
    if core_version == "0.9.1" and locked_files != CORE_091_WHEEL_HASHES:
        raise ValueError("pdm.lock adam-core wheel hashes do not match public 0.9.1")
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
            core_version == "0.9.1"
            and package.get("checksum") != CORE_091_RUST_CHECKSUMS[name]
        ):
            raise ValueError(
                f"Cargo.lock {name} checksum does not match public Core 0.9.1"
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
