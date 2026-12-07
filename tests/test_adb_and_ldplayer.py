"""Tests for dynamic ADB discovery and LDPlayer configuration inspection."""
from __future__ import annotations

import json
from pathlib import Path

from abid_kyc_studio.diagnostics.adb_manager import AdbManager, discover_adb
from abid_kyc_studio.diagnostics.ldplayer import detect_ldplayer


def test_adb_discovery_and_endpoint_validation(tmp_path: Path, monkeypatch) -> None:
    fake_adb = tmp_path / "adb.exe"
    fake_adb.write_bytes(b"stub")

    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.adb_manager.get_adb_version",
        lambda p: "Android Debug Bridge version 1.0.41" if p == fake_adb else None,
    )
    res = discover_adb(custom_path=fake_adb)
    assert res.found
    assert res.adb_path == fake_adb
    assert "1.0.41" in res.version

    mgr = AdbManager(fake_adb)
    ok, msg = mgr.connect_endpoint("not-an-endpoint")
    assert not ok
    assert "Invalid endpoint" in msg

    ok_port, _ = mgr.connect_endpoint("127.0.0.1:99999")
    assert not ok_port


def test_ldplayer_dynamic_discovery_without_fixed_port(tmp_path: Path) -> None:
    ld_dir = tmp_path / "LDPlayer9"
    cfg_dir = ld_dir / "vms" / "config"
    vm_dir = ld_dir / "vms" / "leidian0"
    cfg_dir.mkdir(parents=True)
    vm_dir.mkdir(parents=True)

    (ld_dir / "dnplayer.exe").write_bytes(b"stub")
    (ld_dir / "adb.exe").write_bytes(b"stub")
    (cfg_dir / "leidian0.config").write_text(
        json.dumps({"basicSettings.adbDebug": 1}),
        encoding="utf-8",
    )
    (vm_dir / "leidian0.vbox").write_text(
        '<VirtualBox><NAT><Forwarding name="adb" proto="1" hostip="127.0.0.1" hostport="5567" guestport="5555"/></NAT></VirtualBox>',
        encoding="utf-8",
    )

    result = detect_ldplayer(custom_dir=ld_dir)
    assert result.installed
    assert result.install_dir == ld_dir
    assert result.bundled_adb == ld_dir / "adb.exe"
    assert len(result.instances) == 1
    inst = result.instances[0]
    assert inst.adb_debug_mode == "Local connection enabled"
    assert inst.discovered_endpoint == "127.0.0.1:5567"
