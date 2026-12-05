#!/usr/bin/env python3
"""Build and archive a native PyInstaller desktop package."""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.app_update import build_layers  # noqa: E402
from src.core.totalseg_integration import SPINE_TASK_IDS  # noqa: E402

SPEC = ROOT / "packaging" / "PedicleScrewSimulator.spec"
INSTALLER_SCRIPT = ROOT / "packaging" / "PedicleScrewSimulator.iss"
WEB_INSTALLER_SCRIPT = ROOT / "packaging" / "RadWrightScrewWebSetup.iss"
WINDOWS_VERSION_TEMPLATE = ROOT / "packaging" / "windows_version_info.template.txt"
BUILD_DIR = ROOT / "build"
DIST = ROOT / "dist"
RELEASE = ROOT / "release"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
PRODUCT = "PedicleScrewSimulator"
#: Name of the files people download; the app folder and exe keep PRODUCT so
#: installed copies update in place.
PACKAGE = "RadWright-Screw"


def _numeric_version_component(part: str) -> str:
    """Return the leading run of digits in ``part``, or "0" if there is none.

    A pre-release VERSION like "0.2.0rc1" or "0.2.0-beta" splits into parts
    where the patch component ("0rc1"/"0-beta") is not a bare integer, but
    the Windows version-resource tuple requires literal integers. Only the
    numeric tuple is affected: the full pre-release string is still used
    verbatim in the template's display fields (FileVersion/ProductVersion).
    """
    match = re.match(r"\d+", part)
    return match.group(0) if match else "0"


def _render_windows_version_file() -> Path:
    """Render the Windows version-resource template for the current VERSION.

    PyInstaller's ``version=`` argument needs a file with literal integer
    version components, so the template's ``{major}``/``{minor}``/``{patch}``
    placeholders are filled in from VERSION and the result is written under
    ``build/`` (not tracked in git). Each component is reduced to its
    leading digits so a pre-release VERSION (e.g. "0.2.0rc1") still produces
    a valid integer tuple instead of a syntax error in the generated file.
    """
    version_parts = VERSION.split(".")
    major = _numeric_version_component(version_parts[0]) if len(version_parts) > 0 else "0"
    minor = _numeric_version_component(version_parts[1]) if len(version_parts) > 1 else "0"
    patch = _numeric_version_component(version_parts[2]) if len(version_parts) > 2 else "0"

    rendered = WINDOWS_VERSION_TEMPLATE.read_text(encoding="utf-8").format(
        major=major, minor=minor, patch=patch, version=VERSION
    )
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    output = BUILD_DIR / "windows_version_info.txt"
    output.write_text(rendered, encoding="utf-8")
    return output


def _copy_metadata(destination: Path) -> None:
    for relative_path in (
        "LICENSE",
        "AUTHORS.md",
        "CITATION.cff",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "README.ko.md",
        "docs/USER_GUIDE.md",
        "docs/USER_GUIDE.ko.md",
        "docs/BUILDING_DESKTOP.md",
        "docs/BUILDING_DESKTOP.ko.md",
    ):
        source = ROOT / relative_path
        if not source.exists():
            continue
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _build() -> None:
    env = os.environ.copy()
    if sys.platform.startswith("win"):
        env["PSS_VERSION_FILE"] = str(_render_windows_version_file())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            str(SPEC),
        ],
        cwd=ROOT,
        check=True,
        env=env,
    )


def _archive_macos() -> Path:
    architecture = platform.machine().lower() or "unknown"
    label = "arm64" if architecture in {"arm64", "aarch64"} else "x64"
    app_source = DIST / f"{PRODUCT}.app"
    if not app_source.exists():
        raise FileNotFoundError(f"macOS app bundle not found: {app_source}")

    package_name = f"{PACKAGE}-{VERSION}-macOS-{label}"
    staging = RELEASE / package_name
    subprocess.run(
        ["ditto", str(app_source), str(staging / "RadWright Screw.app")],
        check=True,
    )
    _copy_metadata(staging)
    archive = RELEASE / f"{package_name}.zip"
    subprocess.run(
        [
            "ditto",
            "-c",
            "-k",
            "--sequesterRsrc",
            "--keepParent",
            str(staging),
            str(archive),
        ],
        check=True,
    )
    shutil.rmtree(staging)
    return archive


def _bundle_spine_weights(app_dir: Path) -> None:
    """Ship the Spine Only models so the first segmentation downloads nothing.

    They land under ``_internal`` and so in the runtime update layer, which
    only changes with the dependencies.
    """
    target = app_dir / "_internal" / "totalseg_weights"
    env = dict(os.environ, TOTALSEG_WEIGHTS_PATH=str(target))
    code = (
        "import sys\n"
        "from totalsegmentator.libs import download_pretrained_weights\n"
        "for task_id in sys.argv[1:]:\n"
        "    download_pretrained_weights(int(task_id))\n"
    )
    subprocess.run([sys.executable, "-c", code, *map(str, SPINE_TASK_IDS)], check=True, env=env)
    # The weight archives carry a macOS resource-fork folder nobody reads.
    shutil.rmtree(target / "__MACOSX", ignore_errors=True)


def _archive_windows() -> Path:
    source = DIST / PRODUCT
    if not source.exists():
        raise FileNotFoundError(f"Windows application folder not found: {source}")

    package_name = f"{PACKAGE}-{VERSION}-Windows-x64"
    _copy_metadata(source)
    _bundle_spine_weights(source)
    # Before zipping: this also drops components.json into the app folder,
    # which the installed copy compares against the server to update itself.
    build_layers(source, VERSION, RELEASE / "update")
    archive_base = RELEASE / package_name
    archive = Path(
        shutil.make_archive(str(archive_base), "zip", DIST, PRODUCT)
    )
    return archive


def _find_iscc() -> Path | None:
    candidates = [shutil.which("iscc"), shutil.which("ISCC")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if base:
            candidates.append(os.path.join(base, "Inno Setup 6", "ISCC.exe"))
    return next((Path(c) for c in candidates if c and Path(c).is_file()), None)


def _build_windows_installers() -> list[Path]:
    """Build the full installer and the standalone web bootstrapper."""
    iscc = _find_iscc()
    if iscc is None:
        raise FileNotFoundError("Inno Setup 6 (ISCC.exe) not found; install it or pass --no-installer.")
    command = [str(iscc), f"/DAppVersion={VERSION}", f"/DOutputDir={RELEASE}"]
    subprocess.run([*command, f"/DSourceDir={DIST / PRODUCT}", str(INSTALLER_SCRIPT)], check=True)
    subprocess.run([*command, str(WEB_INSTALLER_SCRIPT)], check=True)
    return [RELEASE / f"{PACKAGE}-{VERSION}-Windows-x64-{label}.exe"
            for label in ("Setup", "WebSetup")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Archive an existing dist output without rerunning PyInstaller.",
    )
    parser.add_argument(
        "--no-installer",
        action="store_true",
        help="On Windows, skip the full and web Inno Setup installers.",
    )
    args = parser.parse_args()

    if RELEASE.exists():
        shutil.rmtree(RELEASE)
    RELEASE.mkdir(parents=True)

    if not args.skip_build:
        _build()
    if sys.platform == "darwin":
        archive = _archive_macos()
    elif sys.platform.startswith("win"):
        archive = _archive_windows()
        if not args.no_installer:
            for installer in _build_windows_installers():
                print(f"Windows installer created: {installer}")
    else:
        raise RuntimeError("Desktop packaging currently supports macOS and Windows.")

    print(f"Desktop package created: {archive}")


if __name__ == "__main__":
    main()
