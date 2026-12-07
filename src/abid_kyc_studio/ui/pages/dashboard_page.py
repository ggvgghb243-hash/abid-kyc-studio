"""Dashboard overview page with Offline/Online indicator, RAM tier, and local AI status."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION, is_frozen
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.core.network import ConnectivityStatus, check_connectivity
from abid_kyc_studio.core.system_info import inspect_system
from abid_kyc_studio.diagnostics.adb_manager import AdbManager, discover_adb
from abid_kyc_studio.diagnostics.camera import run_camera_diagnostics
from abid_kyc_studio.diagnostics.ldplayer import detect_ldplayer
from abid_kyc_studio.imaging.model_manager import LocalModelManager
from abid_kyc_studio.imaging.quality_ai import get_ai_engine_status, get_loaded_model_count
from abid_kyc_studio.installer_mgr.manager import inspect_all_components


@dataclass
class DashboardSnapshot:
    connectivity: ConnectivityStatus
    version_text: str
    install_status: str
    dependency_summary: str
    storage_text: str
    ram_text: str
    models_text: str
    ldplayer_text: str
    adb_text: str
    ai_text: str
    camera_text: str
    recent_logs: str


class _DashboardProbeWorker(QThread):
    loaded = Signal(object)

    def __init__(self, config_mgr: ConfigManager) -> None:
        super().__init__()
        self.config_mgr = config_mgr

    def run(self) -> None:
        conn = check_connectivity(force_offline=self.config_mgr.config.force_offline_mode)
        sys_info = inspect_system()
        comps = inspect_all_components(
            self.config_mgr.config.custom_adb_path,
            self.config_mgr.config.custom_ldplayer_path,
        )
        req_total = sum(1 for c in comps if c.spec.required)
        req_ok = sum(1 for c in comps if c.spec.required and c.installed)
        opt_total = sum(1 for c in comps if not c.spec.required)
        opt_ok = sum(1 for c in comps if not c.spec.required and c.installed)

        model_mgr = LocalModelManager()
        models = model_mgr.list_models()
        inst_models = sum(1 for m in models if m.installed)
        cached_mb = model_mgr.get_total_cached_size_mb()

        ld = detect_ldplayer(self.config_mgr.config.custom_ldplayer_path or None)
        adb_res = discover_adb(
            self.config_mgr.config.custom_adb_path or None,
            [ld.install_dir] if ld.install_dir else None,
        )
        online_devices = 0
        if adb_res.found and adb_res.adb_path:
            try:
                online_devices = sum(
                    1 for d in AdbManager(adb_res.adb_path).list_devices() if d.state == "device"
                )
            except Exception:
                online_devices = 0

        ai_flags = get_ai_engine_status()
        active_ai = [name for name, ok in ai_flags.items() if ok]
        cam = run_camera_diagnostics(probe_hardware=False)

        install_mode = "Installed / Bundled" if is_frozen() else "Source Runtime"
        if self.config_mgr.config.bootstrap_completed:
            install_mode += " (Verified)"

        recent = get_log_manager().read_log("application", max_lines=25) or "No recent activity logged yet."
        snap = DashboardSnapshot(
            connectivity=conn,
            version_text=f"v{APP_VERSION} ({sys_info.architecture})",
            install_status=install_mode,
            dependency_summary=f"Required: {req_ok}/{req_total}  |  Optional: {opt_ok}/{opt_total}",
            storage_text=f"{sys_info.free_disk_mb / 1024:.1f} GB free / {sys_info.total_disk_mb / 1024:.1f} GB",
            ram_text=f"{sys_info.memory.total_ram_mb / 1024:.1f} GB ({sys_info.memory.tier_label})",
            models_text=f"{inst_models}/{len(models)} Ready ({cached_mb:.2f} MB) | In RAM: {get_loaded_model_count()}",
            ldplayer_text=(
                f"Detected ({len(ld.instances)} instances)" if ld.installed else "Not Detected"
            ),
            adb_text=(
                f"Ready ({online_devices} online)" if adb_res.found else "Not Configured"
            ),
            ai_text=(", ".join(active_ai).upper() + " (CPU)") if active_ai else "NumPy CPU Core",
            camera_text=cam.banner_message,
            recent_logs=recent,
        )
        self.loaded.emit(snap)


class DashboardPage(QWidget):
    """System status cards, Offline Mode indicator, and recent activity overview."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self._worker: _DashboardProbeWorker | None = None
        self._cards: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel(f"{APP_NAME} Dashboard")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Offline-first local image studio, CPU-only AI diagnostics, and emulator health")
        subtitle.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)

        self.lbl_offline_badge = QLabel("Checking connectivity...")
        self.lbl_offline_badge.setStyleSheet(
            "background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; "
            "border-radius: 14px; padding: 6px 14px; font-weight: 600;"
        )

        self.btn_refresh = QPushButton("Refresh Overview")
        self.btn_refresh.setObjectName("PrimaryButton")
        self.btn_refresh.clicked.connect(self.refresh_status)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.lbl_offline_badge)
        top.addWidget(self.btn_refresh)
        root.addLayout(top)

        grid = QGridLayout()
        grid.setSpacing(12)
        card_defs = [
            ("version", "Application Version"),
            ("install", "Installation Status"),
            ("deps", "Dependency Status"),
            ("storage", "Available Storage"),
            ("ram", "System RAM & Tier"),
            ("models", "Local AI Models"),
            ("ldplayer", "LDPlayer Detection"),
            ("adb", "ADB Status"),
            ("ai", "AI Engine (CPU-Only)"),
            ("camera", "Camera Availability"),
        ]
        for idx, (key, heading) in enumerate(card_defs):
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 12, 14, 12)
            lbl_h = QLabel(heading)
            lbl_h.setObjectName("MutedLabel")
            lbl_v = QLabel("Checking...")
            lbl_v.setStyleSheet("font-size: 11pt; font-weight: 600; color: #f8fafc;")
            lbl_v.setWordWrap(True)
            cl.addWidget(lbl_h)
            cl.addWidget(lbl_v)
            self._cards[key] = lbl_v
            grid.addWidget(card, idx // 4, idx % 4)
        root.addLayout(grid)

        act_label = QLabel("Recent Activity")
        act_label.setObjectName("SectionTitle")
        root.addWidget(act_label)

        self.activity_log = QPlainTextEdit()
        self.activity_log.setReadOnly(True)
        root.addWidget(self.activity_log, 1)

    def refresh_status(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.btn_refresh.setEnabled(False)
        self._worker = _DashboardProbeWorker(self.config_mgr)
        self._worker.loaded.connect(self._apply_snapshot)
        self._worker.start()

    def _apply_snapshot(self, snap: DashboardSnapshot) -> None:
        c = snap.connectivity
        if c.online:
            self.lbl_offline_badge.setText(f"● {c.status_label}")
            self.lbl_offline_badge.setToolTip(c.detail)
            self.lbl_offline_badge.setStyleSheet(
                "background-color: #0b2920; color: #34d399; border: 1px solid #10b981; "
                "border-radius: 14px; padding: 6px 14px; font-weight: 600;"
            )
        else:
            self.lbl_offline_badge.setText(f"● {c.status_label}")
            self.lbl_offline_badge.setToolTip(c.detail)
            self.lbl_offline_badge.setStyleSheet(
                "background-color: #2c1b12; color: #fbbf24; border: 1px solid #f59e0b; "
                "border-radius: 14px; padding: 6px 14px; font-weight: 600;"
            )

        self._cards["version"].setText(snap.version_text)
        self._cards["install"].setText(snap.install_status)
        self._cards["deps"].setText(snap.dependency_summary)
        self._cards["storage"].setText(snap.storage_text)
        self._cards["ram"].setText(snap.ram_text)
        self._cards["models"].setText(snap.models_text)
        self._cards["ldplayer"].setText(snap.ldplayer_text)
        self._cards["adb"].setText(snap.adb_text)
        self._cards["ai"].setText(snap.ai_text)
        self._cards["camera"].setText(snap.camera_text)
        self.activity_log.setPlainText(snap.recent_logs)
        self.btn_refresh.setEnabled(True)

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.wait(5000)
