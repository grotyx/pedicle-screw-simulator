"""Standalone packaging and runtime-path tests."""

from pathlib import Path

import main


def test_source_build_logs_inside_project():
    assert main.resolve_log_dir(
        frozen=False,
        platform="darwin",
        environ={},
        home=Path("/Users/tester"),
    ) == Path(main.script_dir) / "logs"


def test_macos_bundle_logs_in_user_library():
    assert main.resolve_log_dir(
        frozen=True,
        platform="darwin",
        environ={},
        home=Path("/Users/tester"),
    ) == Path("/Users/tester/Library/Logs/PedicleScrewSimulator")


def test_windows_bundle_logs_in_local_app_data():
    assert main.resolve_log_dir(
        frozen=True,
        platform="win32",
        environ={"LOCALAPPDATA": r"C:\Users\tester\AppData\Local"},
        home=Path(r"C:\Users\tester"),
    ) == Path(
        r"C:\Users\tester\AppData\Local/PedicleScrewSimulator/logs"
    )


def test_pyinstaller_spec_contains_platform_metadata():
    spec = (Path(__file__).resolve().parents[1] / "packaging" / "PedicleScrewSimulator.spec").read_text(
        encoding="utf-8"
    )
    assert 'name="PedicleScrewSimulator"' in spec
    assert 'bundle_identifier="me.sangmin.pedicle-screw-simulator"' in spec
    assert '"VERSION"' in spec
    assert "PSS_VERSION_FILE" in spec
    # Whatever the version is *now*, not the one this test was written against:
    # a guard against hard-coding that stops guarding after the first bump is
    # no guard at all.
    assert (
        (Path(__file__).resolve().parents[1] / "VERSION")
        .read_text(encoding="utf-8")
        .strip()
    ) not in spec


def test_pyinstaller_spec_bundles_totalsegmentator_runtime():
    spec = (
        Path(__file__).resolve().parents[1]
        / "packaging"
        / "PedicleScrewSimulator.spec"
    ).read_text(encoding="utf-8")
    for package_name in (
        "totalsegmentator",
        "torch",
        "nnunetv2",
        "dynamic_network_architectures",
    ):
        assert package_name in spec
    assert 'excludes=["totalsegmentator", "torch"]' not in spec


def test_desktop_requirements_pin_totalsegmentator():
    requirements = (
        Path(__file__).resolve().parents[1] / "requirements-desktop.txt"
    ).read_text(encoding="utf-8")
    assert "-r requirements-dev.txt" in requirements
    for dependency in (
        "TotalSegmentator==2.12.0",
        "torch==2.10.0",
        "nnunetv2==2.6.4",
        "dynamic-network-architectures==0.4.3",
    ):
        assert dependency in requirements


def test_desktop_build_workflow_covers_apple_silicon_and_windows():
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "build-desktop.yml"
    ).read_text(encoding="utf-8")
    for expected in (
        "windows-2025",
        "macos-15",
        "requirements-desktop.txt",
        "--self-check",
        "actions/upload-artifact",
    ):
        assert expected in workflow
    assert "macos-15-intel" not in workflow

    build_script = (
        Path(__file__).resolve().parents[1] / "scripts" / "build_desktop.py"
    ).read_text(encoding="utf-8")
    assert "README.ko.md" in build_script
    assert "docs/USER_GUIDE.ko.md" in build_script


def test_dependency_self_check_imports_ai_runtime(monkeypatch):
    imported = []
    setup_calls = []

    def fake_import_module(module_name):
        imported.append(module_name)
        if module_name == "totalsegmentator.config":
            return type(
                "FakeConfig",
                (),
                {"setup_nnunet": lambda self: setup_calls.append(True)},
            )()
        return object()

    monkeypatch.setattr(main.importlib, "import_module", fake_import_module)

    main.run_dependency_self_check()

    assert imported == [
        "totalsegmentator.config",
        "torch",
        "nnunetv2",
        "totalsegmentator.python_api",
        "totalsegmentator.nnunet",
    ]
    assert setup_calls == [True]


def test_self_check_cli_failure_writes_traceback_log_and_stderr(monkeypatch, tmp_path, capsys):
    def boom():
        raise RuntimeError("nnunetv2 missing")

    monkeypatch.setattr(main, "run_dependency_self_check", boom)
    monkeypatch.setattr(main, "resolve_log_dir", lambda: tmp_path)

    exit_code = main.run_self_check_cli()

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "RuntimeError: nnunetv2 missing" in captured.err

    log_file = tmp_path / "self_check_error.log"
    assert log_file.exists()
    assert "RuntimeError: nnunetv2 missing" in log_file.read_text(encoding="utf-8")


def test_self_check_cli_success_returns_zero_and_writes_no_log(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "run_dependency_self_check", lambda: None)
    monkeypatch.setattr(main, "resolve_log_dir", lambda: tmp_path)

    assert main.run_self_check_cli() == 0
    assert not (tmp_path / "self_check_error.log").exists()


def test_self_check_cli_tolerates_unwritable_log_dir(monkeypatch, capsys):
    def boom():
        raise RuntimeError("nnunetv2 missing")

    def unwritable_log_dir():
        raise OSError("cannot resolve log dir")

    monkeypatch.setattr(main, "run_dependency_self_check", boom)
    monkeypatch.setattr(main, "resolve_log_dir", unwritable_log_dir)

    exit_code = main.run_self_check_cli()

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "RuntimeError: nnunetv2 missing" in captured.err


def test_windows_launcher_supports_same_flags_as_bash():
    from pathlib import Path

    text = Path("scripts/run_app.ps1").read_text(encoding="utf-8")
    for flag in ("--check", "--test", "--with-totalseg"):
        assert flag in text
    assert "python -m venv" in text or "py -3.12 -m venv" in text


def test_windows_launcher_is_cwd_independent_and_checks_pip_exit_codes():
    from pathlib import Path

    text = Path("scripts/run_app.ps1").read_text(encoding="utf-8")
    assert "Set-Location $root" in text
    assert text.count("$LASTEXITCODE -ne 0") >= 3


# --- Task 6: packaging hardening --------------------------------------------


def test_pyinstaller_spec_disables_upx():
    spec = (
        Path(__file__).resolve().parents[1]
        / "packaging"
        / "PedicleScrewSimulator.spec"
    ).read_text(encoding="utf-8")
    assert "upx=False" in spec
    assert "upx=True" not in spec


def test_build_workflow_has_job_and_self_check_timeouts():
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "build-desktop.yml"
    ).read_text(encoding="utf-8")
    # Job-level timeout guards against an unhandled self-check exception
    # hanging a windowed exe's modal dialog to the 6h default limit.
    assert "timeout-minutes: 90" in workflow
    # Both platform self-check steps get their own short timeout.
    assert workflow.count("timeout-minutes: 5") == 2


def test_build_workflow_prints_self_check_log_on_failure():
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "build-desktop.yml"
    ).read_text(encoding="utf-8")
    assert "self_check_error.log" in workflow
    assert "steps.self_check_macos.outcome == 'failure'" in workflow
    assert "steps.self_check_windows.outcome == 'failure'" in workflow


def test_build_workflow_keeps_pip_cache_and_uses_start_process_self_check():
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "build-desktop.yml"
    ).read_text(encoding="utf-8")
    assert "pip cache purge" not in workflow
    assert "Start-Process" in workflow


def test_install_totalsegmentator_script_pins_version():
    install_script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "install_totalsegmentator.sh"
    ).read_text(encoding="utf-8")
    assert "TotalSegmentator==2.12.0" in install_script


def test_pyinstaller_spec_leaves_out_triton():
    # Triton only serves torch.compile; nnU-Net inference runs without it,
    # and Linux torch wheels would otherwise pull ~0.9 GB into the bundle.
    spec = (
        Path(__file__).resolve().parents[1]
        / "packaging"
        / "PedicleScrewSimulator.spec"
    ).read_text(encoding="utf-8")
    assert 'excludes=["triton"]' in spec


def test_windows_installer_installs_per_user_and_takes_its_version_from_the_build():
    root = Path(__file__).resolve().parents[1]
    script = (root / "packaging" / "PedicleScrewSimulator.iss").read_text(encoding="utf-8")
    # Per-user install under %LOCALAPPDATA%\Programs: no UAC prompt.
    assert "PrivilegesRequired=lowest" in script
    assert "DefaultDirName={autopf}" in script
    # VERSION stays the single source of truth; build_desktop.py passes it in.
    assert "AppVersion={#AppVersion}" in script
    assert "Source: \"{#SourceDir}\\*\"" in script
    build_script = (root / "scripts" / "build_desktop.py").read_text(encoding="utf-8")
    assert "PedicleScrewSimulator.iss" in build_script
    assert "/DAppVersion=" in build_script
    workflow = (root / ".github" / "workflows" / "build-desktop.yml").read_text(encoding="utf-8")
    assert "innosetup" in workflow
    assert "release/*-Setup.exe" in workflow


def test_builds_carry_the_radwright_screw_icon():
    root = Path(__file__).resolve().parents[1]
    spec = (root / "packaging" / "PedicleScrewSimulator.spec").read_text(encoding="utf-8")
    assert "radwright-screw.ico" in spec and "radwright-screw.icns" in spec
    assert 'project_root / "packaging" / "icons" / "png"' in spec
    installer = (root / "packaging" / "PedicleScrewSimulator.iss").read_text(encoding="utf-8")
    assert "SetupIconFile=icons\\radwright-screw.ico" in installer


def test_windows_build_bundles_only_the_spine_models(tmp_path, monkeypatch):
    import scripts.build_desktop as build_desktop
    from src.core.totalseg_integration import SPINE_TASK_IDS

    runs = []
    monkeypatch.setattr(build_desktop.subprocess, "run", lambda args, **kw: runs.append((args, kw)))
    build_desktop._bundle_spine_weights(tmp_path / "app")
    (args, kwargs), = runs
    assert args[-len(SPINE_TASK_IDS):] == [str(task_id) for task_id in SPINE_TASK_IDS]
    assert kwargs["env"]["TOTALSEG_WEIGHTS_PATH"] == str(tmp_path / "app" / "_internal" / "totalseg_weights")
    assert kwargs["check"] is True


def test_downloads_and_app_metadata_carry_the_radwright_screw_name():
    # The exe, settings and log folders keep the old name so installed copies
    # update in place; what users download and see is RadWright Screw.
    import scripts.build_desktop as build_desktop

    root = Path(__file__).resolve().parents[1]
    assert build_desktop.PACKAGE == "RadWright-Screw"
    installer = (root / "packaging" / "PedicleScrewSimulator.iss").read_text(encoding="utf-8")
    assert "OutputBaseFilename=RadWright-Screw-{#AppVersion}-Windows-x64-Setup" in installer
    spec = (root / "packaging" / "PedicleScrewSimulator.spec").read_text(encoding="utf-8")
    assert '"CFBundleDisplayName": "RadWright Screw"' in spec
    version_info = (root / "packaging" / "windows_version_info.template.txt").read_text(encoding="utf-8")
    assert "StringStruct('ProductName', 'RadWright Screw')" in version_info
    assert "StringStruct('FileDescription', 'RadWright Screw')" in version_info


def test_web_setup_matches_full_installer_identity_and_update_server():
    from src.core.app_update import DEFAULT_UPDATE_URL

    packaging = Path(__file__).resolve().parents[1] / "packaging"
    full = (packaging / "PedicleScrewSimulator.iss").read_text(encoding="utf-8")
    web = (packaging / "RadWrightScrewWebSetup.iss").read_text(encoding="utf-8")
    for key in ("AppId", "AppName", "DefaultDirName", "PrivilegesRequired", "SetupIconFile"):
        assert next(line for line in full.splitlines() if line.startswith(f"{key}=")) in web.splitlines()
    assert f"UpdateURL = '{DEFAULT_UPDATE_URL}';" in web
    assert "OutputBaseFilename=RadWright-Screw-{#AppVersion}-Windows-x64-WebSetup" in web
    workflow = (packaging.parent / ".github" / "workflows" / "build-desktop.yml").read_text(encoding="utf-8")
    assert "release/*-WebSetup.exe" in workflow
