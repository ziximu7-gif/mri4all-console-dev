from datetime import datetime, timedelta
import json
import time
import tempfile

from PyQt5 import uic
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *  # type: ignore
import qtawesome as qta

from services.ui.shimbox import ShimBox
import sip  # type: ignore

import common.runtime as rt
import common.logger as logger
import common.task as task
from common.constants import *
from common.types import ScanQueueEntry, ScanTask
from common.ipc import Communicator
import common.ipc as ipc
import common.helper as helper

from common.types import ScanQueueEntry, ScanTask, ResultItem
from common.localizer_reference import is_imported_localizer
import services.ui.ui_runtime as ui_runtime
import services.ui.about as about
import services.ui.logviewer as logviewer
import services.ui.configuration as configuration
import services.ui.systemstatus as systemstatus
import services.ui.taskviewer as taskviewer
import services.ui.studyviewer as studyviewer
import services.ui.protocolbrowser as protocolbrowser
import services.ui.flexviewer as flexviewer
from sequences import SequenceBase
from services.ui.viewerwidget import MplCanvas, ViewerWidget
from services.ui.planning3dwidget import Planning3DWidget
from services.ui.spatialbox import PlanningState
from services.ui.custommessagebox import CustomMessageBox  # type: ignore
import services.ui.control as control

from services.ui.errors import SequenceUIFailed, UIException
from common.geometry import (cm_to_mm,cm_to_m,)
import external.seq.adjustments_acq.config as cfg
import copy
from pathlib import Path

from services.ui.spatialbox import Box3D
from sequences.common.planning import (
    make_next_localizer_scene,
    localizer_plan_matches_legacy_acquisition,
)

log = logger.get_logger()

scanParameters_stylesheet = """
    QTabBar {
        font-size: 16px;
        font-weight: bold;
    }
    QTabBar::tab {
        margin-left:0px;
        margin-right:16px;
        border-bottom: 3px solid transparent;
    }
    QTabBar::tab:selected {
        border-bottom: 3px solid #E0A526;
    }
    QTabBar::tab:selected:disabled {
        border-bottom: 3px solid transparent;
    }
    QTabBar::tab:disabled {
        color: #515669;
        border-bottom: 3px solid transparent;
    }
    """

scanParameters_stylesheet_error = (
    scanParameters_stylesheet
    + """ QTabBar::tab:last { color: #E5554F; } QTabBar::tab:selected:last { color: #E5554F; border-bottom: 3px solid #E5554F; } """
)


class ExaminationWindow(QMainWindow):
    viewer1 = None
    viewer2 = None
    viewer3 = None
    # Fourth slot is NOT a ViewerWidget: it is the scanner-space
    # 3D planning view and therefore has its own widget type.
    planning3d = None
    flexViewer = None

    scanner_status_message = ""
    updating_queue_widget = False

    shimSignal = pyqtSignal(object)

    def __init__(self):
        """
        Loads the user interface, applies styling, and configures the event handling.
        """
        super(ExaminationWindow, self).__init__()
        uic.loadUi(f"{rt.get_console_path()}/services/ui/forms/examination.ui", self)
        # Shared 3D planning geometry for the current exam.
        self.planning_state = PlanningState()
        # Scan folder of the localizer currently used for planning.
        self.planning_scan_path = None
        self._gre_planning_state = None
        self._active_gre_task = None
        self._next_localizer_scene = None
        self.actionClose_Examination.triggered.connect(self.close_examination_clicked)
        self.actionShutdown.triggered.connect(self.shutdown_clicked)
        self.actionAbout.triggered.connect(about.show_about)
        self.actionLog_Viewer.triggered.connect(logviewer.show_logviewer)
        self.actionConfiguration.triggered.connect(configuration.show_configuration)
        self.actionSystem_Status.triggered.connect(systemstatus.show_systemstatus)
        self.actionProtocol_Browser.triggered.connect(self.open_protocol_browser)
        self.actionStudy_Viewer.triggered.connect(studyviewer.show_viewer)
        self.action_set3Viewers.triggered.connect(self.set3Viewers)
        self.action_set2Viewers.triggered.connect(self.set2Viewers)
        self.action_set1Viewer.triggered.connect(self.set1Viewer)

        self.menuDebug.menuAction().setVisible(rt.is_debugging_enabled())
        self.actionDebug_update_scan_list.triggered.connect(self.debug_update_scan_list)

        self.protocolBrowserButton.setText("")
        self.protocolBrowserButton.setToolTip("Open protocol browser")
        self.protocolBrowserButton.setIcon(qta.icon("fa5s.list"))
        self.protocolBrowserButton.setIconSize(QSize(32, 32))
        self.protocolBrowserButton.clicked.connect(self.open_protocol_browser)

        self.resultsViewerButton.setText("")
        self.resultsViewerButton.setToolTip("Open study viewer")
        self.resultsViewerButton.setIcon(qta.icon("fa5s.x-ray"))
        self.resultsViewerButton.setIconSize(QSize(32, 32))
        self.resultsViewerButton.clicked.connect(studyviewer.show_viewer)

        self.flexViewerButton.setText("")
        self.flexViewerButton.setToolTip("Open flex viewer")
        self.flexViewerButton.setIcon(qta.icon("fa5.window-maximize"))
        self.flexViewerButton.setIconSize(QSize(32, 32))
        self.flexViewerButton.clicked.connect(self.toggle_flexviewer)
        self.flexViewerButton.setProperty("type", "dimmedcheck")

        self.closePatientButton.setText("")
        self.closePatientButton.setToolTip("End the exam")
        self.closePatientButton.setIcon(qta.icon("fa5s.sign-out-alt"))
        self.closePatientButton.setIconSize(QSize(32, 32))
        self.closePatientButton.clicked.connect(self.close_examination_clicked)

        self.copyFovButton.setText("")
        self.copyFovButton.setToolTip(
            "Copy FOV from localizer planning"
        )
        self.copyFovButton.setIcon(
            qta.icon("fa5s.copy")
        )
        self.copyFovButton.setIconSize(
            QSize(24, 24)
        )
        self.copyFovButton.setProperty(
            "type",
            "toolbar",
        )
        self.copyFovButton.clicked.connect(
            self.copy_fov_clicked
        )
        # Retired: GRE FOV is initialized when the GRE
        # sequence is created, so the legacy copy action must
        # not be able to overwrite an edited GRE FOV.
        self.copyFovButton.setVisible(False)
        self.copyFovButton.setEnabled(False)

        self.acceptScanEditButton.setText("")
        self.acceptScanEditButton.setToolTip("Accept changes")
        self.acceptScanEditButton.setIcon(qta.icon("fa5s.check"))
        self.acceptScanEditButton.setIconSize(QSize(24, 24))
        self.acceptScanEditButton.setProperty("type", "toolbar")
        self.acceptScanEditButton.clicked.connect(self.accept_scan_edit_clicked)

        self.discardScanEditButton.setText("")
        self.discardScanEditButton.setToolTip("Discard changes")
        self.discardScanEditButton.setIcon(qta.icon("fa5s.times"))
        self.discardScanEditButton.setIconSize(QSize(24, 24))
        self.discardScanEditButton.setProperty("type", "toolbar")
        self.discardScanEditButton.clicked.connect(self.discard_scan_edit_clicked)

        self.stopScanButton.setText("")
        self.stopScanButton.setToolTip("Halt selected sequence")
        self.stopScanButton.setIcon(qta.icon("fa5s.stop", color_disabled="#515669"))
        self.stopScanButton.setIconSize(QSize(24, 24))
        self.stopScanButton.setProperty("type", "toolbar")
        self.stopScanButton.clicked.connect(self.stop_scan_clicked)

        self.editScanButton.setText("")
        self.editScanButton.setToolTip("Edit selected sequence")
        self.editScanButton.setIcon(qta.icon("fa5s.pen", color_disabled="#515669"))
        self.editScanButton.setIconSize(QSize(24, 24))
        self.editScanButton.setProperty("type", "toolbar")
        self.editScanButton.clicked.connect(self.edit_sequence_clicked)

        self.applyPlanningButton.setText("")
        self.applyPlanningButton.setToolTip(
            "Save current FOV and Shim planning"
        )
        self.applyPlanningButton.setIcon(
            qta.icon("fa5s.save")
        )
        self.applyPlanningButton.setIconSize(
            QSize(24, 24)
        )
        self.applyPlanningButton.setProperty(
            "type",
            "toolbar",
        )
        self.applyPlanningButton.setEnabled(False)
        self.applyPlanningButton.clicked.connect(
            self.apply_planning_clicked
        )

        self.deleteScanButton.setText("")
        self.deleteScanButton.setToolTip("Delete selected sequence")
        self.deleteScanButton.setIcon(
            qta.icon("fa5s.trash-alt", color_disabled="#515669")
        )
        self.deleteScanButton.setIconSize(QSize(24, 24))
        self.deleteScanButton.setProperty("type", "toolbar")
        self.deleteScanButton.clicked.connect(self.delete_sequence_clicked)

        self.addScanButton.setText("")
        self.addScanButton.setToolTip("Insert new sequence")
        self.addScanButton.setIcon(qta.icon("fa5s.plus-square"))
        self.addScanButton.setIconSize(QSize(24, 24))
        self.addScanButton.setProperty("type", "toolbar")
        self.addScanButton.setStyleSheet(
            """QPushButton::menu-indicator {
                                                image: none;
                                                subcontrol-position: right top;
                                                subcontrol-origin: padding;
                                            }
            QMenu::item:selected {
                background: #0ff;
                color: red;
            }
            """
        )
        self.add_sequence_menu = QMenu(self)
        self.add_sequence_menu.setStyleSheet(
            """
            QMenu::item:selected {
                background: #E0A526;
                color: #FFF;
            }
            """
        )
        self.addScanButton.setMenu(self.add_sequence_menu)
        self.prepare_sequence_list()

        self.queueWidget.setStyleSheet("background-color: rgba(38, 44, 68, 60);")
        self.queueWidget.itemDoubleClicked.connect(self.edit_sequence_clicked)
        self.queueWidget.itemClicked.connect(self.edit_queue_clicked)
        self.queueWidget.currentItemChanged.connect(self.queue_selection_changed)
        self.queueWidget.installEventFilter(self)

        self.setStyleSheet(
            "QListView::item:selected, QListView::item:hover:selected  { background-color: #E0A526; } QListView::item:hover { background-color: none; } "
        )
        self.scanParametersWidget.setStyleSheet(scanParameters_stylesheet)
        self.scanParametersWidget.insertTab(0, QWidget(), "SEQUENCE")
        self.scanParametersWidget.widget(0).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.setCurrentIndex(0)
        self.scanParametersWidget.setEnabled(False)
        self.scanParametersWidget.widget(1).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.widget(2).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.widget(3).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.widget(4).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.widget(5).setStyleSheet("background-color: #0C1123;")
        self.scanParametersWidget.tabBar().setTabIcon(
            5, qta.icon("fa5s.exclamation-circle", color="#E5554F")
        )
        self.scanParametersWidget.setTabVisible(5, False)
        self.scanParametersWidget.currentChanged.connect(
            self.scanParametersWidgetChanged
        )
        self.larmorUpdateButton.setProperty("type", "toolbar")
        self.larmorUpdateButton.clicked.connect(self.update_larmor_clicked)
        self.larmorUpdateButton.setStyleSheet(
            "QPushButton:hover { background-color: #E0A526; color: #FFF }"
        )
        self.larmorUpdateButton.setIcon(qta.icon("fa5s.check"))
        self.larmorUpdateButton.setText(" Update")
        self.larmorUpdateButton.setToolTip("Update the Larmor frequency")
        # self.larmorUpdateButton.setIconSize(QSize(24, 24))

        self.problemsWidget.setStyleSheet(
            """
            QListView::item
            {
                margin-bottom: 14px;
                padding-left: 8px;
                padding-top: 6px;
                padding-bottom: 6px;
                border-left: 5px solid #E5554F;
            }
            """
        )

        viewer_styles = "QFrame:hover#viewer1Frame, QFrame:hover#viewer2Frame, QFrame:hover#viewer3Frame, QFrame:hover#viewer4Frame { border: 1px solid #E0A526; }"
        self.viewer1Frame.setStyleSheet(viewer_styles)
        self.viewer2Frame.setStyleSheet(viewer_styles)
        self.viewer3Frame.setStyleSheet(viewer_styles)
        self.viewer4Frame.setStyleSheet(viewer_styles)

        viewer1Layout = QHBoxLayout(self.viewer1Frame)
        viewer1Layout.setContentsMargins(0, 0, 0, 0)
        self.viewer1 = ViewerWidget()
        self.viewer1.setProperty("id", "1")
        viewer1Layout.addWidget(self.viewer1)
        self.viewer1Frame.setLayout(viewer1Layout)

        viewer2Layout = QHBoxLayout(self.viewer2Frame)
        viewer2Layout.setContentsMargins(0, 0, 0, 0)
        self.viewer2 = ViewerWidget()
        self.viewer2.setProperty("id", "2")
        viewer2Layout.addWidget(self.viewer2)
        self.viewer2Frame.setLayout(viewer2Layout)

        viewer3Layout = QHBoxLayout(self.viewer3Frame)
        viewer3Layout.setContentsMargins(0, 0, 0, 0)
        self.viewer3 = ViewerWidget()
        self.viewer3.setProperty("id", "3")
        viewer3Layout.addWidget(self.viewer3)
        self.viewer3Frame.setLayout(viewer3Layout)

        # -----------------------------------------------------
        # Fourth slot: scanner-space 3D planning view.
        #
        # This is intentionally NOT a ViewerWidget: the 2D
        # viewers own DICOM/image coordinates while this slot
        # owns scanner XYZ. It shares PlanningState with the
        # three 2D Localizer viewers.
        # -----------------------------------------------------

        viewer4Layout = QHBoxLayout(self.viewer4Frame)
        viewer4Layout.setContentsMargins(0, 0, 0, 0)
        self.planning3d = Planning3DWidget()
        viewer4Layout.addWidget(self.planning3d)
        self.viewer4Frame.setLayout(viewer4Layout)

        # -----------------------------------------------------
        # Tri-planar planning synchronization
        # -----------------------------------------------------

        self.viewer1.planning_changed.connect(
            self.refresh_planning_boxes
        )

        self.viewer2.planning_changed.connect(
            self.refresh_planning_boxes
        )

        self.viewer3.planning_changed.connect(
            self.refresh_planning_boxes
        )

        self.planning3d.planning_changed.connect(
            self.refresh_planning_boxes
        )

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.region_selected.connect(
                self._select_localizer_region
            )

        self.planning3d.region_selected.connect(
            self._select_localizer_region
        )

        self.sequenceResolutionLabel.setStyleSheet(
            "color: #515669; font-size: 18px; font-weight: normal;"
        )
        self.sequenceResolutionLabel.setText(
            "TA: 4.5 min   Voxel Size: 1.0 x 1.0 x 1.0 mm"
        )
        self.sequenceResolutionLabel.setVisible(False)

        self.statusLabel = QLabel()
        self.statusbar.addPermanentWidget(self.statusLabel, 0)
        self.statusLabel.setStyleSheet(
            "QLabel:hover { background-color: none; } QLabel { margin-left: 12px; margin-right: 4px; }"
        )
        self.statusProgress = QProgressBar()
        self.statusProgress.setMinimum(0)
        self.statusProgress.setMaximum(100)
        self.statusbar.addPermanentWidget(self.statusProgress, 0)
        self.statusProgress.setStyleSheet(
            "QProgressBar:hover { background-color: #040919; } QProgressBar::chunk { background-color: #262C44 }"
        )
        dummy_label = QLabel()
        dummy_label.setStyleSheet("QLabel:hover { background-color: none; }")
        self.statusbar.addPermanentWidget(dummy_label, 100)

        self.update_size()

        self.recon_pipe = Communicator(Communicator.UI_RECON)
        self.recon_pipe.received.connect(self.received_recon)
        self.recon_pipe.listen()

        self.acq_pipe = Communicator(Communicator.UI_ACQ)
        self.acq_pipe.received.connect(self.received_acq)
        self.acq_pipe.listen()

        self.monitorTimer = QTimer(self)
        self.monitorTimer.timeout.connect(self.update_monitor_status)
        self.monitorTimer.start(1000)

        self.queue_selection_changed()
        self.init_seqparam_ui()

        self.flexViewerWindow = flexviewer.FlexViewer()
        self.flexViewer = self.flexViewerWindow.viewer

    def received_recon(self, o):
        self.received_message(o, self.recon_pipe)

    def received_acq(self, o):
        self.received_message(o, self.acq_pipe)

    def received_message(self, o, pipe):
        msg_value = o.value
        if isinstance(msg_value, ipc.messages.UserQueryMessage):
            try:
                ok = False
                value = None
                dlg = None
                while value is None:
                    dlg = QInputDialog(self)
                    dlg.setInputMode(
                        dict(
                            text=QInputDialog.TextInput,
                            int=QInputDialog.IntInput,
                            float=QInputDialog.DoubleInput,
                        )[msg_value.input_type]
                    )

                    if msg_value.input_type == "int":
                        dlg.setIntMinimum(int(msg_value.in_min))
                        dlg.setIntMaximum(int(msg_value.in_max))
                    if msg_value.input_type == "float":
                        dlg.setDoubleMinimum(msg_value.in_min)
                        dlg.setDoubleMaximum(msg_value.in_max)

                    dlg.setLabelText(f"Enter {msg_value.request}")
                    dlg.setWindowTitle(msg_value.request.capitalize())
                    dlg.resize(500, 100)
                    ok = dlg.exec_()
                    get_value = dict(
                        text=dlg.textValue, int=dlg.intValue, float=dlg.doubleValue
                    )[msg_value.input_type]
                    value = get_value()
                pipe.send_user_response(response=value, error=False)

            except Exception as e:
                log.exception("Error")
                pipe.send_user_response(error=True)
        elif isinstance(msg_value, ipc.messages.UserAlertMessage):
            try:
                msg = QMessageBox()
                msg.setIcon(
                    dict(
                        information=QMessageBox.Information,
                        warning=QMessageBox.Warning,
                        critical=QMessageBox.Critical,
                    )[msg_value.alert_type]
                )
                msg.setWindowTitle(msg_value.alert_type.capitalize())
                msg.setText(msg_value.message)
                msg.exec_()
            except:
                pipe.send_user_response(error=True)
            else:
                pipe.send_user_response(error=False)
        elif isinstance(msg_value, ipc.messages.SetStatusMessage):
            self.set_status_message(msg_value.message)
        elif isinstance(msg_value, ipc.messages.ShowPlotMessage):
            try:
                sc = MplCanvas(width=7, height=4)
                dlg = CustomMessageBox(self, sc)
                msg_value.plot.show(sc.axes)
                result = dlg.exec_()
                pipe.send_user_response(response=result)
            except:
                pipe.send_user_response(error=True)
                raise
        elif isinstance(msg_value, ipc.messages.ShowDicomMessage):
            try:
                w = ViewerWidget()
                dlg = CustomMessageBox(self, w)
                w.load_dicoms(msg_value.dicom_files)
                result = dlg.exec_()
                pipe.send_user_response(response=result)
            except:
                pipe.send_user_response(error=True)
                raise
        elif isinstance(msg_value, ipc.messages.DoShimMessage):
            if msg_value.message == "start":
                self.shim_dlg = ShimBox(self)
                self.shimSignal.connect(self.shim_dlg.new_data)
                self.shim_dlg.show()
                pipe.send_user_response()
            elif msg_value.message == "get":
                pipe.send_user_response(
                    {
                        "values": self.shim_dlg.current_values.model_dump(),
                        "complete": self.shim_dlg.user_clicked != None,
                    }
                )
            elif msg_value.message == "put":
                # self.shim_dlg.canvas.axes.clear()
                log.info("received put")
                self.shimSignal.emit(msg_value.data)
                # self.shim_dlg.canvas.axes.plot([1, 2, 3, 4, 5, 6])  # [msg_value.data])
                # self.shim_dlg.canvas.axes.up
        elif isinstance(msg_value, ipc.messages.AcqDataMessage):
            try:
                ui_runtime.status_start_time = datetime.fromisoformat(
                    msg_value.start_time
                )
                ui_runtime.status_expected_duration_sec = (
                    msg_value.expected_duration_sec
                )
                ui_runtime.status_disable_statustimer = msg_value.disable_statustimer
                ui_runtime.status_received_acqdata = True
            except Exception as e:
                ui_runtime.status_received_acqdata = False
                log.warning("Received invalid acqdata message")
                log.exception(e)
    
    def _find_localizer_for_gre(self, gre_task):
        """
        Return (folder_path, localizer_task).
        If GRE already has a source_localizer_id,
        restore that exact source.
        Otherwise choose the latest completed
        Localizer from the same examination.
        """
        geometry = gre_task.other.get("geometry")
        if not isinstance(geometry, dict):
            geometry = {}
        next_localizer = gre_task.other.get(
            "next_localizer"
        )
        if not isinstance(next_localizer, dict):
            next_localizer = {}
        source_id = (
            geometry.get("source_localizer_id")
            or next_localizer.get("source_localizer_id")
        )
        paths = []
        if self.planning_scan_path:
            paths.append(Path(self.planning_scan_path))
        for index, entry in enumerate(
            ui_runtime.scan_queue_list
        ):
            if entry.sequence == "localizer":
                paths.append(
                    Path(ui_runtime.get_scan_location(index))
                )
        complete_root = Path(mri4all_paths.DATA_COMPLETE)
        if complete_root.is_dir():
            paths.extend(
                p for p in complete_root.iterdir()
                if p.is_dir()
            )
        matches = []
        visited = set()
        for path in paths:
            if str(path) in visited:
                continue
            visited.add(str(path))
            if not (path / "scan.json").exists():
                continue
            source = task.read_task(str(path))
            if source is None:
                continue
            if source.sequence != "localizer":
                continue
            if source.exam.id != gre_task.exam.id:
                continue
            if source_id is not None:
                if source.id == source_id:
                    return str(path), source
            else:
                if source.results:
                    matches.append((str(path), source))
        if source_id is not None:
            return None
        if not matches:
            return None
        return max(
            matches,
            key=lambda item: item[1].scan_number,
        )

    def _initialize_new_gre(self, scan_path, sequence_type=None):
        gre_task = task.read_task(scan_path)

        if gre_task is None:
            return False

        if sequence_type is None:
            sequence_type = SequenceBase.get_sequence(
                gre_task.sequence
            )

        result = self._find_localizer_for_gre(gre_task)
        if result is None:
            log.warning(
                "No completed Localizer for this GRE"
            )
            return False

        _, localizer_task = result

        try:
            geometry = (
                sequence_type.make_initial_planning_geometry(
                    gre_task.parameters,
                    localizer_task,
                )
            )
        except ValueError as exc:
            log.error(str(exc))
            return False

        if not isinstance(geometry, dict):
            log.warning(
                "Sequence provided no initial planning "
                "geometry"
            )
            return False

        # Copy Shim geometry as a snapshot if available.
        # Never share a mutable dictionary with Localizer.
        planning = localizer_task.other.get(
            "planning", {}
        )

        if isinstance(planning, dict):
            shim_box = planning.get("shim_box")
            if isinstance(shim_box, dict):
                geometry["shim_box"] = copy.deepcopy(
                    shim_box
                )

        gre_task.other["geometry"] = geometry

        return task.write_task(scan_path, gre_task)

    def update_monitor_status(self):
        self.monitorTimer.stop()
        self.sync_queue_widget(False)

        new_status_message = ""

        if ui_runtime.status_acq_active:
            if ui_runtime.status_received_acqdata:
                current_duration = int(
                    (datetime.now() - ui_runtime.status_start_time).total_seconds()
                )
                if ui_runtime.status_expected_duration_sec <= 0:
                    if not ui_runtime.status_disable_statustimer:
                        new_status_message = f"Running scan...  ({str(timedelta(seconds=current_duration))})"
                    self.statusProgress.setVisible(False)
                else:
                    current_percent = int(
                        100 * current_duration / ui_runtime.status_expected_duration_sec
                    )
                    if current_percent > 100:
                        current_percent = 100
                    if not ui_runtime.status_disable_statustimer:
                        new_status_message = f"Running scan...  ({str(timedelta(seconds=current_duration))})"
                    self.statusProgress.setValue(current_percent)
                    self.statusProgress.setVisible(True)
            else:
                new_status_message = "Running scan..."
        elif ui_runtime.status_recon_active:
            new_status_message = "Reconstruction data..."
            ui_runtime.status_received_acqdata = False
            self.statusProgress.setValue(0)
            self.statusProgress.setVisible(False)
        else:
            new_status_message = "Scanner ready"
            ui_runtime.status_received_acqdata = False
            self.statusProgress.setValue(0)
            self.statusProgress.setVisible(False)

        # Update the status widget, but only if the scanner status has changed
        if new_status_message != self.scanner_status_message:
            self.scanner_status_message = new_status_message
            self.set_status_message(self.scanner_status_message)

        if (
            ui_runtime.status_last_completed_scan
            != ui_runtime.status_viewer_last_autoload_scan
        ):
            # Trigger autoload of the last case
            ui_runtime.status_viewer_last_autoload_scan = (
                ui_runtime.status_last_completed_scan
            )

            if ui_runtime.status_last_completed_scan:
                # Autoload the results into the viewers
                self.autoload_results_in_viewer(ui_runtime.status_last_completed_scan)
        self.monitorTimer.start(100)

    def eventFilter(self, source, event):
        if event.type() == QEvent.ContextMenu and source is self.queueWidget:
            if self.queueWidget.currentRow() >= 0:
                if ui_runtime.editor_active == False:
                    menu = QMenu()
                    menu.addAction("Duplicate", self.duplicate_scan_clicked)
                    menu.addAction("Rename...", self.rename_scan_clicked)
                    menu.addAction("Delete", self.delete_sequence_clicked)
                    menu.addSeparator()
                    menu.addAction("Save to browser...")
                    menu.addSeparator()
                    menu.addAction("Show definition...", self.show_definition_clicked)
                    menu.exec_(event.globalPos())
                else:
                    menu = QMenu()
                    menu.addAction("Rename...", self.rename_scan_clicked)
                    menu.exec_(event.globalPos())

        return super(QMainWindow, self).eventFilter(source, event)

    def update_size(self):
        """
        Scales certain UI elements to fit the current screen size.
        """
        screen_width, screen_height = ui_runtime.get_screen_size()

        self.inlineViewerFrame.setMaximumHeight(int(screen_height * 0.475))
        self.inlineViewerFrame.setMinimumHeight(int(screen_height * 0.475))

        self.seqQueueFrame.setMaximumWidth(int(screen_width * 0.25))
        self.seqQueueFrame.setMinimumWidth(int(screen_width * 0.25))
        self.timerFrame.setMaximumWidth(int(screen_width * 0.25))
        self.timerFrame.setMinimumWidth(int(screen_width * 0.25))

    def set_status_message(self, message: str):
        self.statusLabel.setText(message)

    def prepare_examination_ui(self):
        """
        Prepare the exam UI screen for a new patient. Note that the UI is not destroyed when
        closing a patient (it is just moved to the background). Hence, all UI elements need to be
        reset to their initial state.
        """
        self.planning_scan_path = None
        self.planning_state = PlanningState()
        self._gre_planning_state = None
        self._active_gre_task = None
        self._next_localizer_scene = None
        self.applyPlanningButton.setEnabled(False)
        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.clear_planning_context()
        self.planning3d.clear_planning_context()
        self.clear_viewers()
        patient_text = f'<span style="color: #FFF; font-size: 20px; font-weight: bold; ">{ui_runtime.patient_information.get_full_name()}</span><span style="color: #515669; font-size: 20px;">'
        patient_text += chr(0xA0) + chr(0xA0)
        patient_text += f"MRN: {ui_runtime.patient_information.mrn.upper()}</span>"
        self.patientLabel.setText(patient_text)
        self.set_status_message("Scanner ready")
        self.sync_queue_widget(True)

    def clear_examination_ui(self):
        if ui_runtime.editor_active:
            self.stop_scan_edit(False)
        self._clear_native_draft_preview()

    def close_examination_clicked(self):
        ui_runtime.close_patient()

    def shutdown_clicked(self):
        ui_runtime.shutdown()

    def open_protocol_browser(self):
        if ui_runtime.editor_active:
            QMessageBox.information(self, "Protocol browser", "Finish editing the current scan first.")
            return
        # The browser prepares files in its worker; only the UI thread creates
        # the exam's task and modifies scan_queue_list.
        with tempfile.TemporaryDirectory(prefix="mri4all-scan-draft-") as tmp:
            destination = Path(tmp) / "snapshot" if ui_runtime.exam_information.id else None
            browser = protocolbrowser.ProtocolBrowser(
                self, snapshot_destination=destination, allow_native_drafts=True)
            try:
                if browser.exec_() != QDialog.Accepted or browser.prepared_snapshot is None:
                    return
                if not ui_runtime.create_new_imported_scan(browser.prepared_snapshot):
                    raise RuntimeError("Unable to create scan draft. See console log.")
                self.sync_queue_widget(False)
                self.scroll_queue_end()
                from sequence_backend.native_bundle import KIND as NATIVE_BUNDLE_KIND
                if (getattr(browser, "prepared_bundle", None) or {}).get("bundle_kind") == NATIVE_BUNDLE_KIND:
                    self.queueWidget.setCurrentRow(len(ui_runtime.scan_queue_list) - 1)
                    self.set_status_message("Native draft added; execution scheduling not enabled")
                else:
                    self.set_status_message("Validated Pulseq draft added; double-click to run Koma simulation")
            except Exception as exc:
                QMessageBox.warning(self, "Insert to queue failed", str(exc))
            finally:
                browser.deleteLater()

    def prepare_sequence_list(self):
        """
        Insert entries for the installed sequences to the "Add sequence" menu.
        """
        # TODO: Should be replaced with protocol manager in the future
        self.add_sequence_menu.clear()
        library_action = QAction("Pulseq / Native library...", self)
        library_action.triggered.connect(self.open_protocol_browser)
        self.add_sequence_menu.addAction(library_action)
        self.add_sequence_menu.addSeparator()

        sequence_list = sorted(
            SequenceBase.installed_sequences(),
            key=lambda d: SequenceBase.get_sequence(d).get_readable_name(),
        )
        for seq in sequence_list:
            # Adjustment sequences should not be shown here
            if (
                not seq.startswith("adj_") or not seq.startswith("prescan_")
            ) or rt.is_debugging_enabled():
                add_sequence_action = QAction(self)
                seq_name = SequenceBase.get_sequence(seq).get_readable_name()
                add_sequence_action.setText(seq_name)
                add_sequence_action.setProperty("sequence_class", seq)
                add_sequence_action.triggered.connect(self.add_sequence)
                self.add_sequence_menu.addAction(add_sequence_action)

    def add_sequence(self):
        sequence_class = self.sender().property(
            "sequence_class"
        )
        if not ui_runtime.create_new_scan(
            sequence_class
        ):
            log.error("Failed to create new scan")
            return
        sequence_type = SequenceBase.get_sequence(
            sequence_class
        )
        capabilities = (
            sequence_type.get_planning_capabilities()
        )
        if capabilities.uses_reference_images:
            new_index = (
                len(ui_runtime.scan_queue_list) - 1
            )
            scan_path = ui_runtime.get_scan_location(
                new_index
            )
            if not self._initialize_new_gre(
                scan_path,
                sequence_type,
            ):
                log.warning(
                    "Scan created without Localizer planning; "
                    "legacy FOV remains available"
                )
        self.sync_queue_widget(False)
        self.scroll_queue_end()

    def scroll_queue_end(self):
        self.queueWidget.scrollToItem(
            self.queueWidget.item(self.queueWidget.count() - 1)
        )

    def insert_entry_to_queue_widget(self, entry: ScanQueueEntry):
        """
        Create a new UI entry to the queue widget and colors it according the the state of the
        scan task.
        """
        widget_font_color = "#F00"
        widget_background_color = "#F00"
        widget_icon = ""
        if entry.state in ["scheduled_recon", "recon", "complete", "failure"]:
            widget_font_color = "#444"
            widget_background_color = "#777"
        if entry.state in ["created", "scheduled_acq"]:
            widget_font_color = "#FFF"
            widget_background_color = "#3a4266"
        if entry.state == "acq":
            widget_font_color = "#000"
            widget_background_color = "#FFF"
            widget_icon = "circle-notch"
        if entry.state == "complete":
            widget_icon = "check"
        if entry.state == "failure":
            widget_icon = "bolt"
        if entry.state == "scheduled_recon":
            widget_icon = "hourglass-half"
        if entry.state == "recon":
            widget_icon = "cog"
        if entry.state == "scheduled_acq":
            widget_icon = ""
        if entry.state == "created":
            widget_icon = "wrench"

        item = QListWidgetItem()
        tool_tip = f"Class = {entry.sequence}"
        if entry.description:
            tool_tip = f"{entry.description}\n" + tool_tip
        item.setToolTip(tool_tip)
        item.setBackground(QColor(widget_background_color))
        widget = QWidget()
        widget.setStyleSheet(
            "QWidget { background-color: transparent; color: "
            + widget_font_color
            + "; padding-top: 12px; padding-bottom: 12px; } QLabel { padding-left: 6px; }"
        )
        widgetText = QLabel(f"{entry.scan_counter}. {entry.protocol_name}")
        widgetText.setStyleSheet("background-color: transparent;")
        widgetButton = QPushButton("")
        widgetButton.setContentsMargins(0, 0, 0, 0)
        widgetButton.setMaximumWidth(48)
        widgetButton.setFlat(True)
        widgetButton.setProperty("state", str(entry.state))
        if widget_icon:
            if (entry.state != "acq") and (entry.state != "recon"):
                widgetButton.setIcon(
                    qta.icon(f"fa5s.{widget_icon}", color=widget_font_color)
                )
            else:
                widgetButton.setIcon(
                    qta.icon(
                        f"fa5s.{widget_icon}",
                        color=widget_font_color,
                        animation=qta.Spin(widgetButton),
                    )
                )
        widgetButton.setIconSize(QSize(24, 24))
        widgetButton.setStyleSheet("background-color: transparent;")

        imageWidgetButton = QPushButton("")
        imageWidgetButton.setContentsMargins(0, 0, 0, 0)
        imageWidgetButton.setMaximumWidth(32)
        imageWidgetButton.setFlat(True)
        imageWidgetButton.setIcon(qta.icon(f"fa5s.image", color=widget_font_color))
        imageWidgetButton.setIconSize(QSize(24, 24))
        imageWidgetButton.setStyleSheet("background-color: transparent;")
        image_button_menu = QMenu(self)
        view_action = image_button_menu.addAction(
            "Show in Viewer 1", self.load_result_in_viewer
        )
        view_action.setProperty("source", str(entry.folder_name))
        view_action.setProperty("target", "viewer1")
        view_action = image_button_menu.addAction(
            "Show in Viewer 2", self.load_result_in_viewer
        )
        view_action.setProperty("source", str(entry.folder_name))
        view_action.setProperty("target", "viewer2")
        view_action = image_button_menu.addAction(
            "Show in Viewer 3", self.load_result_in_viewer
        )
        view_action.setProperty("source", str(entry.folder_name))
        view_action.setProperty("target", "viewer3")
        #view_action = image_button_menu.addAction(
        #    "Show in Flex Viewer", self.load_result_in_viewer
        #)
        #view_action.setProperty("source", str(entry.folder_name))
        #view_action.setProperty("target", "flex")
        # -------------------------------------------------
        # Result selector for Flex Viewer
        # -------------------------------------------------

        flex_result_menu = (
            image_button_menu.addMenu(
                "Show result in Flex Viewer"
            )
        )

        flex_result_menu.setProperty(
            "source",
            str(entry.folder_name),
        )

        flex_result_menu.aboutToShow.connect(
            self.populate_flex_result_menu
        )
        imageWidgetButton.setMenu(image_button_menu)
        imageWidgetButton.setStyleSheet(
            """QPushButton::menu-indicator {
                                                image: none;
                                                subcontrol-position: right top;
                                                subcontrol-origin: padding;
                                            }
                QPushButton::hover {
                    background-color: #FFF;
                }
            """
        )
        widgetLayout = QHBoxLayout()
        widgetLayout.addWidget(widgetText)
        widgetLayout.addWidget(imageWidgetButton)
        widgetLayout.addWidget(widgetButton)

        if entry.has_results:
            imageWidgetButton.setVisible(True)
        else:
            imageWidgetButton.setVisible(False)

        widgetLayout.setContentsMargins(0, 0, 0, 0)
        widgetLayout.setSpacing(0)
        widget.setLayout(widgetLayout)
        item.setSizeHint(widget.sizeHint())
        self.queueWidget.addItem(item)  # type: ignore
        self.queueWidget.setItemWidget(item, widget)  # type: ignore

    def update_entry_in_queue_widget(self, index: int, entry: ScanQueueEntry):
        widget_font_color = "#F00"
        widget_background_color = "#F00"
        widget_icon = ""
        if entry.state in ["scheduled_recon", "recon", "complete", "failure"]:
            widget_font_color = "#444"
            widget_background_color = "#777"
        if entry.state in ["created", "scheduled_acq"]:
            widget_font_color = "#FFF"
            widget_background_color = "#3a4266"
        if entry.state == "acq":
            widget_font_color = "#000"
            widget_background_color = "#FFF"
            widget_icon = "circle-notch"
        if entry.state == "complete":
            widget_icon = "check"
        if entry.state == "failure":
            widget_icon = "bolt"
        if entry.state == "scheduled_recon":
            widget_icon = "hourglass-half"
        if entry.state == "recon":
            widget_icon = "cog"
        if entry.state == "scheduled_acq":
            widget_icon = ""
        if entry.state == "created":
            widget_icon = "wrench"

        selected_stylesheet = ""
        if index == ui_runtime.editor_queue_index:
            selected_stylesheet = "font-weight: bold; border-left: 16px solid #E0A526;"
        else:
            selected_stylesheet = "font-weight: normal; border-left: 0px solid #000;"

        widget_stylesheet = (
            "QWidget { background-color: transparent; color: "
            + widget_font_color
            + "; padding-top: 12px; padding-bottom: 12px; "
            + selected_stylesheet
            + " } QLabel { padding-left: 7px; color: "
            + widget_font_color
            + "; } "
        )

        self.queueWidget.item(index).setBackground(QColor(widget_background_color))
        selected_widget = self.queueWidget.itemWidget(self.queueWidget.item(index))
        selected_widget.layout().itemAt(0).widget().setText(
            f"{entry.scan_counter}. {entry.protocol_name}"
        )
        selected_widget.layout().itemAt(0).widget().setStyleSheet(widget_stylesheet)

        selected_widget.layout().itemAt(1).widget().setIcon(
            qta.icon(f"fa5s.image", color=widget_font_color)
        )
        if entry.has_results:
            selected_widget.layout().itemAt(1).widget().setVisible(True)
        else:
            selected_widget.layout().itemAt(1).widget().setVisible(False)

        if widget_icon:
            # Only update the icon if the change has state. Otherwise, the animation gets reset during every update
            if str(entry.state) != selected_widget.layout().itemAt(2).widget().property(
                "state"
            ):
                if (entry.state != "acq") and (entry.state != "recon"):
                    selected_widget.layout().itemAt(2).widget().setIcon(
                        qta.icon(f"fa5s.{widget_icon}", color=widget_font_color)
                    )
                else:
                    selected_widget.layout().itemAt(2).widget().setIcon(
                        qta.icon(
                            f"fa5s.{widget_icon}",
                            color=widget_font_color,
                            animation=qta.Spin(
                                selected_widget.layout().itemAt(2).widget()
                            ),
                        )
                    )
        else:
            selected_widget.layout().itemAt(2).widget().setIcon(QIcon())
        selected_widget.layout().itemAt(2).widget().setProperty("state", entry.state)

    last_item_clicked = -1

    def edit_queue_clicked(self):
        pass
        # TODO: Find better way to highlight selected state
        # if (self.queueWidget.currentRow() > -1) and (
        #     self.last_item_clicked == self.queueWidget.currentRow()
        # ):
        #     self.queueWidget.clearSelection()
        #     self.last_item_clicked = -1
        # else:
        #     self.last_item_clicked = self.queueWidget.currentRow()

    def edit_sequence_clicked(self):
        # Prevent switching to another scan while editing
        if ui_runtime.editor_active:
            self.queueWidget.setCurrentRow(ui_runtime.editor_queue_index)
            return

        self.last_item_clicked = -1
        index = self.queueWidget.currentRow()

        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        # Update the scan queue list to ensure that the job can still be deleted at this time
        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.error("Invalid scan queue index selected")
            return

        if scan_entry.sequence == mri4all_defs.IMPORTED_PULSEQ:
            try:
                scan_path = ui_runtime.get_scan_location(index)
                scan_task = task.read_task(scan_path)
                if getattr(scan_task, "native_bundle", None) is not None:
                    self._show_native_draft(index, scan_task)
                    return
                snapshot = task.read_imported_snapshot(scan_path, scan_task)
                report = snapshot["validation"]
                timing = report["physical_timing_s"]
                text = (
                    f"{scan_task.protocol_name}\n"
                    f"TE: {timing['TE'] * 1000:g} ms\nTR: {timing['TR'] * 1000:g} ms\n"
                    f"Sequence duration: {report['duration_s']:g} s\n\n"
                    f"Execution: {Path(scan_path) / mri4all_taskdata.SEQ / 'execution.seq'}\n"
                    "The execution is fixed once scheduled.\n"
                )
                if scan_entry.state == mri4all_states.CREATED:
                    from services.ui.pulseq_planning import can_offer_planning
                    if can_offer_planning(snapshot):
                        from services.ui.pulseq_planning_dialog import (
                            choose_imported_action, edit_imported_plan,
                        )
                        action = choose_imported_action(self, text)
                        if action == "plan":
                            if edit_imported_plan(self, scan_path,
                                    exam_id=ui_runtime.exam_information.id,
                                    scan_id=scan_task.id):
                                self.sync_queue_widget(False)
                                self.set_status_message("Pulseq FOV committed; scan not queued")
                            return
                        if action != "run":
                            return
                    from services.ui.koma_preview_dialog import KomaPreviewDialog
                    dialog = KomaPreviewDialog(text, self, snapshot=snapshot)
                    result = dialog.exec_()
                    if result == QDialog.Accepted:
                        task.schedule_koma(scan_path, options=dialog.options())
                        self.sync_queue_widget(False)
                        self.set_status_message("Koma simulation queued")
                    elif result == KomaPreviewDialog.HardwareCompile:
                        task.schedule_marcos_compile(scan_path)
                        self.sync_queue_widget(False)
                        self.set_status_message("MaRCoS offline hardware preparation queued")
                    elif result == KomaPreviewDialog.HardwareRun:
                        task.schedule_marcos_run(scan_path)
                        self.sync_queue_widget(False)
                        self.set_status_message("MaRCoS hardware request queued; site authorization required")
                else:
                    options = scan_task.pulseq.koma_preview
                    if options is not None:
                        text += (f"\nPhantom sampling: {options.sampling}"
                                 f"\nJulia threads: {options.threads}"
                                 f"\nWorker timeout: {options.timeout_s} s\n")
                        from common.koma_preview import SharedWaterPreviewOptions
                        if isinstance(options, SharedWaterPreviewOptions):
                            text += (f"Requested scanner plane: {options.normal_axis.upper()} = "
                                     f"{options.offset_mm:g} mm\n")
                    if scan_task.pulseq.status == "hardware_prepared":
                        text += ("\nMaRCoS machine code prepared OFFLINE. No hardware execution or ADC data.\nReport: "
                                 + str(Path(scan_path) / mri4all_taskdata.OTHER / 'marcos' / 'report.json'))
                    elif scan_task.pulseq.status == "hardware_rx0_acquired":
                        text += ("\nMaRCoS RX0 received in original complex format. No MRD or reconstruction.\nRaw: "
                                 + str(Path(scan_path) / mri4all_taskdata.RAWDATA / 'raw.npy')
                                 + "\nExecution record: " + str(Path(scan_path) / mri4all_taskdata.OTHER / 'marcos' / 'execution_result.json'))
                    elif scan_task.pulseq.acquisition_mode == "marcos_run":
                        text += ("\nHardware request state: " + scan_entry.state
                                 + "\nA failed/interrupted task is not evidence that scanner output stopped. Do not retry automatically.")
                    elif scan_task.pulseq.status == "acquired_raw_only":
                        text += ("\nRaw acquisition complete; reconstruction not run.\nMRD: "
                                 + str(Path(scan_path) / mri4all_taskdata.RAWDATA / 'acquisition.mrd'))
                    elif scan_task.pulseq.status == "reconstructed":
                        text += "\nMRpro simulation preview complete. Open the image result in a viewer."
                    else:
                        text += "\nQueue state: " + scan_entry.state
                    QMessageBox.information(self, "Imported Pulseq task", text)
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Pulseq draft", str(exc))
            return

        # Protocols can only be edited if they have not been scanned yet
        read_only = True
        if (
            scan_entry.state == mri4all_states.CREATED
            or scan_entry.state == mri4all_states.SCHEDULED_ACQ
        ):
            read_only = False

        # Make the selected item bold
        selected_widget = self.queueWidget.itemWidget(self.queueWidget.currentItem())
        selected_widget.layout().itemAt(0).widget().setStyleSheet(
            "QWidget {font-weight: bold; border-left: 16px solid #E0A526; }"
        )
        self.queueWidget.currentItem().setSelected(False)

        self.start_scan_edit(index, read_only)
        self.scanParametersWidget.setEnabled(True)
        self.queueToolbarFrame.setCurrentIndex(1)
        self.sync_queue_widget(False)

    def start_scan_edit(self, index, read_only=False):
        """
        Edits the selected scan protocol. To that end, the sequence class is instantiated and
        asked to render the sequence parameter UI to the editor. Also, the buttons below the
        queue widget are switched to the editing state.
        """
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        sequence_type = scan_entry.sequence

        log.info(f"Editing protocol {scan_entry.protocol_name} of type {sequence_type}")

        if not sequence_type in SequenceBase.installed_sequences():
            log.error(
                f"Invalid sequence type selected for edit. Sequence {sequence_type} not installed"
            )
            return

        try:
            # Create an instance of the sequence class and buffer it
            ui_runtime.editor_sequence_instance = SequenceBase.get_sequence(
                sequence_type
            )()
        except:
            log.error(f"Failed to create instance of sequence {sequence_type}")
            return

        # Ask the sequence to insert its UI into the first tab of the parameter widget
        self.sequenceResolutionLabel.setText("")
        sequence_ui_container = self.clear_seq_tab_and_return_empty()
        ui_runtime.editor_sequence_instance.init_ui(
            sequence_ui_container, self.sequenceResolutionLabel
        )
        scan_path = ui_runtime.get_scan_location(index)
        if not scan_path:
            log.error("Case has invalid state. Cannot read scan parameters")
            # Needs handling
            pass

        if not read_only:
            task.set_task_state(scan_path, mri4all_files.EDITING, True)
            task.set_task_state(scan_path, mri4all_files.PREPARED, False)

        scan_task = task.read_task(scan_path)
        #self.load_planning_state_from_task(scan_task)
        if scan_task.sequence == "localizer":
            self.set3Viewers()
        ui_runtime.editor_protocol_name = scan_task.protocol_name

        if not ui_runtime.editor_sequence_instance.set_parameters(
            scan_task.parameters, scan_task
        ):
            # TODO: Parameters from task file are invalid. Needs error handling.
            pass

        self.otherParametersTextEdit.setPlainText(json.dumps(scan_task.other, indent=4))
        self.load_seqparam_to_ui(scan_task)

        ui_runtime.editor_scantask = scan_task
        ui_runtime.editor_sequence_instance.write_parameters_to_ui(
            sequence_ui_container
        )

        if (
            scan_task.sequence == "localizer"
            and not read_only
        ):
            success = self._show_next_localizer_planning(
                scan_task,
                editable=True,
            )

            if success:
                sequence_ui_container.FOV_SpinBox.valueChanged.connect(
                    self._next_localizer_fov_changed
                )

        if scan_task.sequence == "gre_3D":
            sequence = ui_runtime.editor_sequence_instance
            sequence.on_planning_geometry_changed = (
                self._refresh_gre_planning_from_task
            )
            self._show_gre_planning(
                scan_task,
                editable=not read_only,
            )
            self.applyPlanningButton.setEnabled(False)
            for viewer in (
                self.viewer1,
                self.viewer2,
                self.viewer3,
            ):
                viewer.planning_editable = not read_only

        # Configure UI for editing
        for i in range(self.scanParametersWidget.count()):
            self.scanParametersWidget.widget(i).setEnabled(read_only == False)

        self.scanParametersWidget.setCurrentIndex(0)
        self.scanParametersWidget.setEnabled(True)
        self.sequenceResolutionLabel.setVisible(True)
        ui_runtime.editor_active = True
        ui_runtime.editor_readonly = read_only
        ui_runtime.editor_queue_index = index

    def stop_scan_edit(self, update_job: bool):
        """
        Ends the protocol editing mode and switches the buttons below the queue widget back
        to their default state.
        """
        if update_job:
            # Update the scan job with the new settings
            scan_path = ui_runtime.get_scan_location(ui_runtime.editor_queue_index)
            ui_runtime.editor_scantask.parameters = (
                ui_runtime.editor_sequence_instance.get_parameters()
            )

            other_data = json.loads(
                self.otherParametersTextEdit.toPlainText()
            )

            merge_ui_other_parameters = getattr(
                ui_runtime.editor_sequence_instance,
                "merge_ui_other_parameters",
                None,
            )

            if callable(
                merge_ui_other_parameters
            ):
                other_data = (
                    merge_ui_other_parameters(
                        other_data
                    )
                )

            if (
                ui_runtime.editor_scantask.sequence
                == "localizer"
                and self._next_localizer_scene is not None
            ):
                other_data["next_localizer"] = (
                    self._next_localizer_scene.as_dict()
                )

            ui_runtime.editor_scantask.other = (
                other_data
            )
            # Store the current exam planning geometry with the scan task.
            if (
                ui_runtime.editor_scantask.sequence
                == "adj_b0_map"
            ):
                if self.planning_scan_path:
                    planning_task = task.read_task(
                        self.planning_scan_path
                    )

                    if planning_task:
                        planning = planning_task.other.get(
                            "planning"
                        )

                        if (
                            planning
                            and "shim_box" in planning
                        ):
                            ui_runtime.editor_scantask.other[
                                "planning"
                            ] = {
                                "shim_box": planning[
                                    "shim_box"
                                ]
                            }
                        else:
                            log.warning(
                                "Localizer has no saved shim box."
                            )
                    else:
                        log.warning(
                            "Unable to read planning localizer."
                        )
                else:
                    log.warning(
                        "No planning localizer is available "
                        "for B0 mapping."
                    )
            self.store_seqparam_from_ui(ui_runtime.editor_scantask)
            ui_runtime.editor_scantask.journal.prepared_at = helper.get_datetime()
            task.write_task(scan_path, ui_runtime.editor_scantask)
            task.set_task_state(scan_path, mri4all_files.EDITING, False)
            task.set_task_state(scan_path, mri4all_files.PREPARED, True)

        # Remove the bold font from the selected item
        for i in range(self.queueWidget.count()):
            selected_widget = self.queueWidget.itemWidget(self.queueWidget.item(i))
            selected_widget.layout().itemAt(0).widget().setStyleSheet(
                "font-weight: normal;"
            )

        self.clear_seq_tab_and_return_empty()
        self.scanParametersWidget.setCurrentIndex(0)
        self.scanParametersWidget.setEnabled(False)
        self.sequenceResolutionLabel.setVisible(False)

        # Delete the sequence instance created for the editor
        if ui_runtime.editor_sequence_instance is not None:
            del ui_runtime.editor_sequence_instance
            ui_runtime.editor_sequence_instance = SequenceBase()

        ui_runtime.editor_active = False
        ui_runtime.editor_readonly = False
        ui_runtime.editor_queue_index = -1
        ui_runtime.editor_scantask = ScanTask()
        self.sync_queue_widget(False)

        if self._active_gre_task is not None:
            self._active_gre_task = None
            self._gre_planning_state = None
            # Return to Localizer acquisition display.
            if self.planning_scan_path:
                folder = Path(
                    self.planning_scan_path
                ).name
                self.autoload_results_in_viewer(folder)

        if self._next_localizer_scene is not None:
            self._next_localizer_scene = None
            if self.planning_scan_path:
                folder = Path(
                    self.planning_scan_path
                ).name
                self.autoload_results_in_viewer(folder)

    def clear_seq_tab_and_return_empty(self):
        old_widget_to_delete = self.scanParametersWidget.widget(0)
        sip.delete(old_widget_to_delete)
        new_container_widget = QWidget()
        self.scanParametersWidget.insertTab(0, new_container_widget, "SEQUENCE")
        self.scanParametersWidget.widget(0).setStyleSheet("background-color: #0C1123;")
        return new_container_widget

    def copy_fov_clicked(self):
        if not self.planning_scan_path:
            log.warning(
                "No localizer planning is available."
            )
            return

        planning_task = task.read_task(
            self.planning_scan_path
        )

        if not planning_task:
            log.error(
                "Unable to read localizer planning task."
            )
            return

        planning = planning_task.other.get(
            "planning"
        )

        if not isinstance(planning, dict):
            log.warning(
                "Localizer planning has not been applied."
            )
            return

        fov_box = planning.get(
            "fov_box"
        )

        if not isinstance(fov_box, dict):
            log.warning(
                "Localizer planning has no FOV box."
            )
            return

        try:
            other_data = json.loads(
                self.otherParametersTextEdit.toPlainText()
            )
        except Exception:
            log.warning(
                "Other parameters contain invalid JSON."
            )
            return

        geometry = other_data.setdefault(
            "geometry",
            {},
        )

        geometry["fov_box"] = dict(
            fov_box
        )

        shim_box = planning.get(
            "shim_box"
        )

        if isinstance(
            shim_box,
            dict,
        ):
            geometry[
                "shim_box"
            ] = dict(
                shim_box
            )

        try:
            localizer_fov_mm = float(
                cm_to_mm(
                    planning_task.parameters[
                        "FOV"
                    ]
                )
            )
        except (KeyError, TypeError, ValueError):
            log.error(
                "Planning localizer has no valid FOV."
            )
            return

        geometry["reference_fov_mm"] = [
            localizer_fov_mm,
            localizer_fov_mm,
            localizer_fov_mm,
        ]

        geometry["coordinate_system"] = (
            "scanner_xyz_v1"
        )

        geometry["reference_origin"] = (
            "scanner_isocenter"
        )

        self.otherParametersTextEdit.setPlainText(
            json.dumps(
                other_data,
                indent=4,
            )
        )

        ui_runtime.editor_scantask.other = (
            other_data
        )

        refresh_planning_ui = getattr(
            ui_runtime.editor_sequence_instance,
            "refresh_planning_ui",
            None,
        )

        if callable(
            refresh_planning_ui
        ):
            refresh_planning_ui()

        log.info(
            "Copied localizer FOV to current scan: "
            + str(fov_box)
        )

    def accept_scan_edit_clicked(self):
        problems_list = []

        ui_widget = self.scanParametersWidget.widget(0)
        # TODO: Pass the full scan task object
        parameters_valid = ui_runtime.editor_sequence_instance.read_parameters_from_ui(
            ui_widget, ui_runtime.editor_scantask
        )
        try:
            json.loads(self.otherParametersTextEdit.toPlainText())
        except:
            parameters_valid = False
            problems_list.append(
                "Other additional parameters have invalid format. Please validate JSON syntax."
            )

        # Validate planned Localizer geometry before
        # allowing this scan to become PREPARED.
        if (
            parameters_valid
            and not ui_runtime.editor_readonly
            and ui_runtime.editor_scantask.sequence
                == "localizer"
            and self._next_localizer_scene is not None
        ):
            candidate = copy.deepcopy(
                ui_runtime.editor_scantask
            )

            candidate.parameters = (
                ui_runtime.editor_sequence_instance
                .get_parameters()
            )

            candidate.other = json.loads(
                self.otherParametersTextEdit.toPlainText()
            )

            candidate.other["next_localizer"] = (
                self._next_localizer_scene.as_dict()
            )

            if not localizer_plan_matches_legacy_acquisition(
                candidate
            ):
                parameters_valid = False

                problems_list.append(
                    "This Localizer planning geometry "
                    "cannot yet be acquired. "
                    "The current sequence generator supports "
                    "only centered, orthogonal Axial, Coronal, "
                    "and Sagittal slices. "
                    "Move/rotation/independent resizing requires "
                    "oblique acquisition support."
                )

        if not parameters_valid:
            self.scanParametersWidget.setTabVisible(5, True)
            self.scanParametersWidget.setStyleSheet(scanParameters_stylesheet_error)
            self.scanParametersWidget.setCurrentIndex(5)
            problems_list = (
                ui_runtime.editor_sequence_instance.get_problems() + problems_list
            )
            self.problemsWidget.clear()
            for problem in problems_list:
                self.problemsWidget.addItem(str(problem))
        else:
            self.scanParametersWidget.setTabVisible(5, False)
            self.scanParametersWidget.setStyleSheet(scanParameters_stylesheet)
            self.scanParametersWidget.setEnabled(False)
            self.queueToolbarFrame.setCurrentIndex(0)
            # Update the task file, but only if the case has not been opened in read-only mode
            self.stop_scan_edit(ui_runtime.editor_readonly == False)

    def discard_scan_edit_clicked(self):
        self.scanParametersWidget.setTabVisible(5, False)
        self.scanParametersWidget.setStyleSheet(scanParameters_stylesheet)
        self.scanParametersWidget.setEnabled(False)
        self.queueToolbarFrame.setCurrentIndex(0)
        self.stop_scan_edit(False)

    def stop_scan_clicked(self):
        index = self.queueWidget.currentRow()

        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        # Update the scan queue list to ensure that the job can still be stopped at this time
        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.error("Invalid scan queue index selected")
            return

        scan_path = ui_runtime.get_scan_location(index)

        if scan_entry.sequence == mri4all_defs.IMPORTED_PULSEQ:
            scan = task.read_task(scan_path)
            if getattr(scan, "native_bundle", None) is not None:
                if scan_entry.state in ("scheduled_acq", "acq"):
                    if task.set_task_state(scan_path, mri4all_files.STOP, True):
                        self.set_status_message("Native CPU simulation cancellation requested")
                    else:
                        self.set_status_message("Could not request cancellation; refresh and retry")
                self.sync_queue_widget(False)
                return
        if scan_entry.state == "scheduled_acq":
            # Revert the case to the "created" state
            task.set_task_state(scan_path, mri4all_files.PREPARED, False)
        if scan_entry.state == "acq":
            if scan_entry.sequence == mri4all_defs.IMPORTED_PULSEQ:
                # Repeated cancellation of simulation must never restart hardware.
                task.set_task_state(scan_path, mri4all_files.STOP, True)
            elif task.has_task_state(scan_path, mri4all_files.STOP):
                control.restart_device()
            else:
                task.set_task_state(scan_path, mri4all_files.STOP, True)
        self.sync_queue_widget(False)

    def sync_queue_widget(self, reset: bool):
        """
        Update/sync the displayed scan queue list according to the list kept by the runtime
        environment (which is synced with the folders and contains information about the
        sequence types and state)
        """
        # Avoid running updates in parallel
        if self.updating_queue_widget:
            return
        self.updating_queue_widget = True

        reset_list = reset
        ui_runtime.update_scan_queue_list()
        if len(ui_runtime.scan_queue_list) != self.queueWidget.count():
            reset_list = True

        if reset_list:
            self.queueWidget.clear()
            for entry in ui_runtime.scan_queue_list:
                self.insert_entry_to_queue_widget(entry)
        else:
            for i in range(len(ui_runtime.scan_queue_list)):
                entry = ui_runtime.get_scan_queue_entry(i)
                if not entry:
                    log.error("Invalid scan queue index while updating widget")
                    continue
                self.update_entry_in_queue_widget(i, entry)

        self.updating_queue_widget = False
        # Native selection follows queue state/location changes without resetting
        # unapplied inputs on an unchanged draft. Avoid replacing a modal editor.
        container = self.scanParametersWidget.widget(0)
        if (not ui_runtime.editor_active and container is not None
                and container.property("nativeDraftPreview")
                and QApplication.activeModalWidget() is None):
            self.queue_selection_changed()

    def delete_sequence_clicked(self):
        index = self.queueWidget.currentRow()

        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        # Update the scan queue list to ensure that the job can still be deleted at this time
        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.error("Invalid scan queue index selected")
            return

        if not (scan_entry.state == "created" or scan_entry.state == "scheduled_acq"):
            # Jobs can only be deleted if they have not been scanned yet
            return

        scan_path = ui_runtime.get_scan_location(index)

        # Delete case the corresponding task folder
        if not task.delete_task(scan_path):
            # TODO: Show error message
            pass
        # Update the scan queue list
        self.sync_queue_widget(True)

    def debug_update_scan_list(self):
        self.sync_queue_widget(False)

    def load_planning_state_from_task(self, scan_task):
        planning = scan_task.other.get("planning")

        if not isinstance(planning, dict):
            return

        for box_name in ("shim_box",):
            box_data = planning.get(box_name)

            if not isinstance(box_data, dict):
                continue

            box = getattr(
                self.planning_state,
                box_name,
            )

            for field_name, value in box_data.items():
                if hasattr(box, field_name):
                    setattr(
                        box,
                        field_name,
                        float(value),
                    )

            box.clamp()
        log.info(
            f"Loaded planning state: {self.planning_state.as_dict()}"
        )

        self.refresh_planning_boxes()

    def apply_planning_clicked(self):
        if not self.planning_scan_path:
            log.warning(
                "No localizer is available for planning."
            )
            return

        scan_task = task.read_task(
            self.planning_scan_path
        )

        if not scan_task:
            log.error(
                "Unable to read localizer scan task."
            )
            return

        if scan_task.sequence != "localizer":
            log.error(
                "Planning source is not a localizer."
            )
            return

        planning = scan_task.other.get(
            "planning", {}
        )

        if not isinstance(planning, dict):
            planning = {}

        # New Localizer planning only updates Shim.
        # Preserve any historical metadata for compatibility.
        planning["shim_box"] = (
            self.planning_state.shim_box.as_dict()
        )

        scan_task.other["planning"] = planning

        if not task.write_task(
            self.planning_scan_path,
            scan_task,
        ):
            log.error(
                "Unable to save localizer planning."
            )
            return

        log.info(
            "Saved localizer planning: "
            + str(
                self.planning_state.as_dict()
            )
        )

    def _set_planning3d_context_from_localizer(
        self,
        scan_task,
    ):
        """
        Give the 3D planning viewer the same shared
        PlanningState and physical Localizer reference FOV
        used by the 2D planning views.
        """

        planning3d = getattr(
            self,
            "planning3d",
            None,
        )

        if planning3d is None:
            return

        try:
            fov_cm = float(
                scan_task.parameters["FOV"]
            )

            fov_m = float(
                cm_to_m(
                    fov_cm
                )
            )

            planning3d.set_planning_context(
                self.planning_state,
                fov_m,
                show_fov=False,
            )

        except (
            KeyError,
            TypeError,
            ValueError,
        ):
            log.warning(
                "3D planning geometry unavailable: "
                "missing or invalid Localizer FOV"
            )

            planning3d.clear_planning_context()

    def _refresh_planning3d_localizer_images(
        self,
    ):
        """
        Collect physical Localizer images from the three
        2D viewers and hand them to the 3D planning view.

        The 3D widget does not read DICOM itself.
        """

        planning3d = getattr(
            self,
            "planning3d",
            None,
        )

        if planning3d is None:
            return

        plane_images = []

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            plane_image = (
                viewer
                .get_localizer_plane_image()
            )

            if plane_image is not None:
                plane_images.append(
                    plane_image
                )

        try:
            planning3d.set_localizer_images(
                plane_images
            )

        except ValueError as exc:
            log.warning(
                "Unable to update 3D Localizer textures: "
                + str(
                    exc
                )
            )

    def _select_localizer_region(self, region_id):
        scene = self._next_localizer_scene

        if scene is None:
            return

        if region_id not in scene.regions:
            return

        scene.select(region_id)

        self.planning3d.select_scene_region(
            region_id
        )

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.refresh_active_region_overlay()

    def refresh_planning_boxes(self):
        """
        One viewer changed the shared Box3D.

        Refresh the OTHER 2D projections and the shared
        read-only 3D planning view.
        """
        source_viewer = (self.sender())
        planning_viewers = (
            self.viewer1,
            self.viewer2,
            self.viewer3,
            self.planning3d,
        )
        if (
            self._active_gre_task is not None
            and self._gre_planning_state is not None
            and source_viewer in planning_viewers
            and getattr(
                source_viewer,
                "planning_state",
                None,
            )
            is self._gre_planning_state
        ):
            geometry = self._active_gre_task.other.get(
                "geometry"
            )

            if isinstance(geometry, dict):
                geometry["fov_box"] = (
                    self._gre_planning_state
                    .fov_box
                    .as_dict()
                )

                geometry["shim_box"] = (
                    self._gre_planning_state
                    .shim_box
                    .as_dict()
                )

                sequence = (
                    ui_runtime.editor_sequence_instance
                )

                if hasattr(
                    sequence,
                    "refresh_planning_ui",
                ):
                    sequence.refresh_planning_ui()
        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            if viewer is source_viewer:
                continue

            viewer.refresh_planning_rois()

        planning3d = getattr(
            self,
            "planning3d",
            None,
        )

        if (
            planning3d is not None
            and planning3d is not source_viewer
        ):
            planning3d.refresh_planning_geometry()

        if self._next_localizer_scene is not None:
            self.planning3d.refresh_other_region_wireframes()
            for viewer in (
                self.viewer1,
                self.viewer2,
                self.viewer3,
            ):
                viewer.refresh_active_region_overlay()

        log.debug(
            "Planning state: "
            + str(
                self.planning_state.as_dict()
            )
        )

    def set1Viewer(self):
        self.viewer1Frame.setVisible(True)
        self.viewer2Frame.setVisible(False)
        self.viewer3Frame.setVisible(False)
        self.viewer4Frame.setVisible(False)
        QTimer.singleShot(1, self.triggerViewerLayoutUpdate)

    def set2Viewers(self):
        self.viewer1Frame.setVisible(True)
        self.viewer2Frame.setVisible(True)
        self.viewer3Frame.setVisible(False)
        self.viewer4Frame.setVisible(False)
        QTimer.singleShot(1, self.triggerViewerLayoutUpdate)

    def set3Viewers(self):
        self.viewer1Frame.setVisible(True)
        self.viewer2Frame.setVisible(True)
        self.viewer3Frame.setVisible(True)
        # Localizer planning is tri-planar + one scanner-space
        # 3D view, so the fourth slot is part of this mode.
        self.viewer4Frame.setVisible(True)
        QTimer.singleShot(1, self.triggerViewerLayoutUpdate)

    def triggerViewerLayoutUpdate(self):
        self.viewer1.layoutUpdate()
        self.viewer2.layoutUpdate()
        self.viewer3.layoutUpdate()

    def show_definition_clicked(self):
        index = self.queueWidget.currentRow()
        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        # Update the scan queue list to ensure that the job can still be deleted at this time
        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.warning("Invalid scan queue index selected")
            return

        taskviewer.show_taskviewer(ui_runtime.get_scan_location(index))

    def rename_scan_clicked(self):
        index = self.queueWidget.currentRow()

        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        # Update the scan queue list to ensure that the job can still be renamed at this time
        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.warning("Invalid scan queue index selected for renaming")
            return
        if not (
            scan_entry.state == mri4all_states.CREATED
            or scan_entry.state == mri4all_states.SCHEDULED_ACQ
        ):
            # Jobs can only be renamed if they have not been scanned yet
            return

        current_name = ""
        if not ui_runtime.editor_active:
            current_name = scan_entry.protocol_name
        else:
            current_name = ui_runtime.editor_scantask.protocol_name

        dlg = QInputDialog(self)
        dlg.setInputMode(QInputDialog.TextInput)
        dlg.setLabelText("Enter protocol name")
        dlg.setWindowTitle("Protocol Name")
        dlg.resize(500, 100)
        dlg.setTextValue(current_name)
        ok = dlg.exec_()
        new_name = dlg.textValue()

        if ok:
            if ui_runtime.editor_active == False:
                ui_runtime.update_scan_queue_list()
                scan_entry = ui_runtime.get_scan_queue_entry(index)

                if (
                    scan_entry.state != mri4all_states.CREATED
                    and scan_entry.state != mri4all_states.SCHEDULED_ACQ
                ):
                    log.warning("Cannot rename scan. Scan has already been started.")
                    # TODO: Post message to UI
                    return

                scan_path = ui_runtime.get_scan_location(index)
                if not scan_path:
                    log.error("Case has invalid state. Cannot read scan parameters")
                    # Needs handling
                    pass
                scan_task = task.read_task(scan_path)
                if scan_task == None:
                    log.error("Failed to read task file")
                    # Needs handling
                    pass
                scan_task.protocol_name = new_name
                ui_runtime.get_scan_queue_entry(index).protocol_name = new_name
                if not task.write_task(scan_path, scan_task):
                    log.error("Failed to write updated task file")
                    # Needs handling
                    pass
            else:
                ui_runtime.editor_scantask.protocol_name = new_name
                ui_runtime.get_scan_queue_entry(index).protocol_name = new_name
                # self.update_entry_in_queue_widget(index, ui_runtime.get_scan_queue_entry(index))

            self.sync_queue_widget(False)

    def duplicate_scan_clicked(self):
        index = self.queueWidget.currentRow()

        if index < 0:
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.error("Invalid scan queue index selected")
            return

        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if not scan_entry:
            log.warning("Invalid scan queue index selected")
            return

        if not ui_runtime.duplicate_sequence(index):
            log.error("Failed to duplicate scan")
            # TODO: Show error message
            return

        ui_runtime.get_scan_queue_entry(
            len(ui_runtime.scan_queue_list) - 1
        ).protocol_name = scan_entry.protocol_name

        self.sync_queue_widget(True)
        self.scroll_queue_end()

    def clear_viewers(self):
        self._clear_imported_localizer_reference()
        self.viewer1.view_data("", "empty", {})
        self.viewer2.view_data("", "empty", {})
        self.viewer3.view_data("", "empty", {})
        self.flexViewerWindow.show_single_view()
        self.flexViewer.view_data("", "empty", {})
    def populate_flex_result_menu(self):
        """
        Populate the Flex Viewer result menu with all
        results belonging to the selected scan.
        """

        result_menu = self.sender()

        if not result_menu:
            return

        # Rebuild every time the menu is opened.
        # This ensures newly generated results appear
        # without rebuilding the entire queue widget.

        result_menu.clear()

        scan_folder = result_menu.property(
            "source"
        )

        if not scan_folder:
            log.warning(
                "Unable to identify scan "
                "for result menu."
            )
            return

        scan_path = (
            mri4all_paths.DATA_COMPLETE
            + "/"
            + scan_folder
        )

        scan_task = task.read_task(
            scan_path
        )

        if not scan_task:
            log.warning(
                "Unable to load scan task "
                "for result menu."
            )
            return

        if len(scan_task.results) == 0:

            empty_action = (
                result_menu.addAction(
                    "No results available"
                )
            )

            empty_action.setEnabled(
                False
            )

            return

        # -------------------------------------------------
        # Add one menu entry for every ResultItem
        # -------------------------------------------------

        result_paths = {
            result.file_path
            for result in scan_task.results
        }

        for result_index, result_item in enumerate(
            scan_task.results
        ):

            if (
                result_item.type == "plot"
                and result_item.file_path.endswith(
                    "_gradients.plot"
                )
            ):
                rf_partner_path = (
                    result_item.file_path[
                        :-len("_gradients.plot")
                    ]
                    + "_rf_adc.plot"
                )

                if rf_partner_path in result_paths:
                    continue

            result_name = (
                result_item.name
            )

            if (
                result_item.type == "plot"
                and result_item.file_path.endswith(
                    "_rf_adc.plot"
                )
            ):
                gradient_partner_path = (
                    result_item.file_path[
                        :-len("_rf_adc.plot")
                    ]
                    + "_gradients.plot"
                )

                if (
                    gradient_partner_path
                    in result_paths
                    and result_name.endswith(
                        " - RF / ADC"
                    )
                ):
                    result_name = result_name[
                        :-len(" - RF / ADC")
                    ]

            if not result_name:

                result_name = (
                    f"Result {result_index + 1}"
                )

            # Show result type as well.
            menu_text = (
                f"{result_name} "
                f"[{result_item.type}]"
            )

            action = (
                result_menu.addAction(
                    menu_text
                )
            )

            action.setProperty(
                "source",
                scan_folder,
            )

            action.setProperty(
                "result_index",
                result_index,
            )

            action.triggered.connect(
                self.load_specific_result_in_flex_viewer
            )

    def show_result_in_flex_viewer(
        self,
        scan_path,
        scan_task,
        result_item,
    ):
        result_path = (
            scan_path
            + "/"
            + result_item.file_path
        )

        file_path = (
            result_item.file_path
        )

        rf_result = None
        gradient_result = None

        if (
            result_item.type == "plot"
            and file_path.endswith(
                "_rf_adc.plot"
            )
        ):
            partner_path = (
                file_path[
                    :-len(
                        "_rf_adc.plot"
                    )
                ]
                + "_gradients.plot"
            )

            rf_result = result_item

            for candidate in (
                scan_task.results
            ):
                if (
                    candidate.type == "plot"
                    and candidate.file_path
                    == partner_path
                ):
                    gradient_result = (
                        candidate
                    )
                    break

        elif (
            result_item.type == "plot"
            and file_path.endswith(
                "_gradients.plot"
            )
        ):
            partner_path = (
                file_path[
                    :-len(
                        "_gradients.plot"
                    )
                ]
                + "_rf_adc.plot"
            )

            gradient_result = (
                result_item
            )

            for candidate in (
                scan_task.results
            ):
                if (
                    candidate.type == "plot"
                    and candidate.file_path
                    == partner_path
                ):
                    rf_result = candidate
                    break

        if (
            rf_result is not None
            and gradient_result
            is not None
        ):
            rf_path = (
                scan_path
                + "/"
                + rf_result.file_path
            )

            gradient_path = (
                scan_path
                + "/"
                + gradient_result.file_path
            )

            self.flexViewerWindow.show_sequence_pair(
                rf_path,
                gradient_path,
                scan_task,
            )

            return

        self.flexViewerWindow.show_single_view()

        self.flexViewer.view_data(
            result_path,
            result_item.type,
            scan_task,
        )

    def load_specific_result_in_flex_viewer(
        self
    ):
        """
        Load one explicitly selected ResultItem
        into the Flex Viewer.
        """

        action = self.sender()

        if not action:
            return

        scan_folder = action.property(
            "source"
        )

        result_index = action.property(
            "result_index"
        )

        if scan_folder is None:
            log.warning(
                "Unable to identify scan "
                "for Flex Viewer."
            )
            return

        if result_index is None:
            log.warning(
                "Unable to identify result "
                "for Flex Viewer."
            )
            return

        scan_path = (
            mri4all_paths.DATA_COMPLETE
            + "/"
            + str(scan_folder)
        )

        scan_task = task.read_task(
            scan_path
        )

        if not scan_task:
            log.warning(
                "Unable to load scan task "
                "for Flex Viewer."
            )
            return

        result_index = int(
            result_index
        )

        if (
            result_index < 0
            or result_index
            >= len(scan_task.results)
        ):

            log.warning(
                "Invalid result index "
                "for Flex Viewer."
            )

            return

        result_item = (
            scan_task.results[
                result_index
            ]
        )

        log.info(
            "Loading result in Flex Viewer: "
            + result_item.name
        )

        self.show_result_in_flex_viewer(
            scan_path,
            scan_task,
            result_item,
        )

    def _show_imported_localizer_reference(self, scan_path, scan_task):
        # Do not replace active legacy planning while the editor owns the views.
        if ui_runtime.editor_active:
            self.set_status_message("Localizer complete; open its result after editing the current scan")
            return False
        from services.ui.localizer_display import show_imported_reference
        try:
            show_imported_reference(self, scan_path, scan_task,
                completed_root=mri4all_paths.DATA_COMPLETE,
                exam_id=ui_runtime.exam_information.id)
        except Exception as exc:
            log.exception("Unable to load imported Localizer reference")
            self.set_status_message("Localizer reference rejected: " + str(exc))
            return False
        self.set_status_message("Localizer reference loaded (scanner space, simulation only)")
        return True

    def _clear_imported_localizer_reference(self):
        from services.ui.localizer_display import clear_imported_reference
        clear_imported_reference(self)

    def load_result_in_viewer(self):
        scan_folder = self.sender().property("source")
        if not scan_folder:
            log.warning("Unable to identify scan for viewers.")
            return
        scan_path = mri4all_paths.DATA_COMPLETE + "/" + scan_folder
        scan_task = task.read_task(scan_path)
        if not scan_task:
            log.warning("Unable load scan task for viewers.")
            return

        target_viewer = self.sender().property("target")
        viewer_number = {
            "viewer1": 1,
            "viewer2": 2,
            "viewer3": 3,
        }.get(target_viewer)

        if viewer_number is not None and is_imported_localizer(scan_task):
            self._show_imported_localizer_reference(scan_path, scan_task)
            return

        result_item = None

        if viewer_number is not None:
            for result in scan_task.results:
                if result.autoload_viewer == viewer_number:
                    result_item = result
                    break

        if result_item is None:
            for result in scan_task.results:
                if result.primary:
                    result_item = result
                    break

        if not result_item:
            log.warning("Unable load scan task for viewers.")
            return
        result_path = scan_path + "/" + result_item.file_path

        target_widget = None
        if target_viewer == "viewer1":
            target_widget = self.viewer1
        elif target_viewer == "viewer2":
            target_widget = self.viewer2
        elif target_viewer == "viewer3":
            target_widget = self.viewer3

        if target_widget is not None:
            self._clear_imported_localizer_reference()
            if (
                scan_task.sequence == "localizer"
                and result_item.type == "dicom"
            ):
                self.planning_scan_path = scan_path
                self.applyPlanningButton.setEnabled(True)

                self.load_planning_state_from_task(scan_task)

                self._set_planning3d_context_from_localizer(
                    scan_task
                )

                orientation = {
                    1: "Axial",
                    2: "Coronal",
                    3: "Sagittal",
                }.get(result_item.autoload_viewer)

                target_widget.clear_reconstruction_overlay_context()

                target_widget.set_planning_context(
                    orientation,
                    self.planning_state,
                    mode="localizer",
                )

            else:

                target_widget.clear_planning_context()

                if (
                    scan_task.processing.recon_mode
                    == "basic3d"
                    and result_item.type == "dicom"
                ):

                    target_widget.set_reconstruction_overlay_context(
                        {
                            1: (1, 0, 2),
                            2: (2, 0, 1),
                            3: (2, 1, 0),
                        }[viewer_number]
                    )

                else:

                    target_widget.clear_reconstruction_overlay_context()

            target_widget.view_data(
                result_path,
                result_item.type,
                scan_task,
            )

            if (
                scan_task.sequence
                == "localizer"
                and result_item.type
                == "dicom"
            ):
                if not ui_runtime.editor_active:
                    preview_task = copy.deepcopy(scan_task)
                    preview_task.other.pop(
                        "next_localizer", None
                    )

                    success = self._show_next_localizer_planning(
                        target_task=preview_task,
                        editable=False,
                        reference_source=(
                            scan_path,
                            scan_task,
                        ),
                    )

                    if not success:
                        self._refresh_planning3d_localizer_images()
                else:
                    self._refresh_planning3d_localizer_images()
        elif target_viewer == "flex":
            self.show_result_in_flex_viewer(
                scan_path,
                scan_task,
                result_item,
            )
        else:
            log.error("Invalid target viewer selected")

    def autoload_results_in_viewer(self, scan_folder):
        if not scan_folder:
            return

        log.info(f"Autoloading results for scan {scan_folder}")

        # Read scan_task for given queue item
        scan_path = mri4all_paths.DATA_COMPLETE + "/" + scan_folder
        scan_task = task.read_task(scan_path)
        if not scan_task:
            log.warning("Unable load scan task for viewers.")
            return
        if is_imported_localizer(scan_task):
            self._show_imported_localizer_reference(scan_path, scan_task)
            return
        if (scan_task.sequence == "localizer"
                or any(item.autoload_viewer in (1, 2, 3) for item in scan_task.results)):
            self._clear_imported_localizer_reference()
        if scan_task.sequence == "localizer":
            self.planning_scan_path = scan_path
            self.applyPlanningButton.setEnabled(True)

            self.load_planning_state_from_task(
                scan_task
            )

            self._set_planning3d_context_from_localizer(
                scan_task
            )

        # Loop over all results of the scan task
        for result_item in scan_task.results:
            result_path = scan_path + "/" + result_item.file_path
            if result_item.autoload_viewer == 1:

                if (
                    scan_task.sequence
                    == "localizer"
                    and result_item.type
                    == "dicom"
                ):

                    self.viewer1.clear_reconstruction_overlay_context()

                    self.viewer1.set_planning_context(
                        "Axial",
                        self.planning_state,
                        mode="localizer",
                    )

                else:

                    self.viewer1.clear_planning_context()

                    if (
                        scan_task.processing.recon_mode
                        == "basic3d"
                        and result_item.type == "dicom"
                    ):

                        self.viewer1.set_reconstruction_overlay_context(
                            (1, 0, 2)
                        )

                    else:

                        self.viewer1.clear_reconstruction_overlay_context()

                self.viewer1.view_data(
                    result_path,
                    result_item.type,
                    scan_task,
                )
            elif result_item.autoload_viewer == 2:

                if (
                    scan_task.sequence
                    == "localizer"
                    and result_item.type
                    == "dicom"
                ):

                    self.viewer2.clear_reconstruction_overlay_context()

                    self.viewer2.set_planning_context(
                        "Coronal",
                        self.planning_state,
                        mode="localizer",
                    )

                else:

                    self.viewer2.clear_planning_context()

                    if (
                        scan_task.processing.recon_mode
                        == "basic3d"
                        and result_item.type == "dicom"
                    ):

                        self.viewer2.set_reconstruction_overlay_context(
                            (2, 0, 1)
                        )

                    else:

                        self.viewer2.clear_reconstruction_overlay_context()

                self.viewer2.view_data(
                    result_path,
                    result_item.type,
                    scan_task,
                )
            elif result_item.autoload_viewer == 3:

                if (
                    scan_task.sequence
                    == "localizer"
                    and result_item.type
                    == "dicom"
                ):

                    self.viewer3.clear_reconstruction_overlay_context()

                    self.viewer3.set_planning_context(
                        "Sagittal",
                        self.planning_state,
                        mode="localizer",
                    )

                else:

                    self.viewer3.clear_planning_context()

                    if (
                        scan_task.processing.recon_mode
                        == "basic3d"
                        and result_item.type == "dicom"
                    ):

                        self.viewer3.set_reconstruction_overlay_context(
                            (2, 1, 0)
                        )

                    else:

                        self.viewer3.clear_reconstruction_overlay_context()

                self.viewer3.view_data(
                    result_path,
                    result_item.type,
                    scan_task,
                )
            elif result_item.autoload_viewer == 4:
                self.show_result_in_flex_viewer(
                    scan_path,
                    scan_task,
                    result_item,
                )
            elif result_item.autoload_viewer == 0:
                continue
            else:
                log.warning("Invalid target viewer provided")

        if (
            scan_task.sequence
            == "localizer"
        ):
            if not ui_runtime.editor_active:
                # This task is the acquired reference image.
                # Build an independent, temporary prescription
                # for the NEXT Localizer scan.
                preview_task = copy.deepcopy(scan_task)

                # Do not interpret old acquisition metadata as
                # the next planned prescription.
                preview_task.other.pop(
                    "next_localizer", None
                )

                success = self._show_next_localizer_planning(
                    target_task=preview_task,
                    editable=False,
                    reference_source=(
                        scan_path,
                        scan_task,
                    ),
                )

                if not success:
                    self._refresh_planning3d_localizer_images()
            else:
                self._refresh_planning3d_localizer_images()

    def _clear_native_draft_preview(self):
        container = self.scanParametersWidget.widget(0)
        if container is not None and container.property("nativeDraftPreview"):
            self.clear_seq_tab_and_return_empty()
            self.scanParametersWidget.setCurrentIndex(0)
            self.scanParametersWidget.setEnabled(False)
            self.sequenceResolutionLabel.setVisible(False)

    def _refresh_native_queue(self):
        # sync_queue_widget already refreshes a Native selection. Do not start
        # a second read of a task that may be moving to ACQ or COMPLETE.
        self.sync_queue_widget(False)

    def _show_native_draft(self, index, scan_task):
        """Edit the selected Native draft in the existing right-hand SEQUENCE tab."""
        from services.ui.native_draft_panel import NativeDraftPanel
        from sequence_backend.library import SequenceLibrary

        location = ui_runtime.get_scan_location(index)
        path = Path(location).absolute() if location else None
        previous = self.scanParametersWidget.widget(0)
        if path is not None and previous is not None and previous.property("nativeDraftPreview"):
            panel = previous.findChild(NativeDraftPanel)
            if panel is not None and panel.matches_scan(path, scan_task):
                # Queue refresh or double-click must not wipe unapplied inputs.
                self.scanParametersWidget.setCurrentIndex(0)
                return
        container = self.clear_seq_tab_and_return_empty()
        container.setProperty("nativeDraftPreview", True)
        layout = QVBoxLayout(container)
        try:
            if scan_task is None or path is None or not path.is_dir():
                raise ValueError("Task location or scan.json temporarily unavailable")
            library = SequenceLibrary(mri4all_paths.DATA_SEQUENCE_LIBRARY)
            # Keep construction detached. On failure, findChild must not see a
            # partially initialized panel on a subsequent queue refresh.
            panel = NativeDraftPanel(library, path, exam_id=ui_runtime.exam_information.id)
            if panel.scan_id != scan_task.id:
                panel.deleteLater()
                raise ValueError("Selected scan changed during editor creation")
            panel.queued.connect(lambda: QTimer.singleShot(0, self._refresh_native_queue))
            layout.addWidget(panel)
        except Exception as exc:
            if scan_task is None or path is None or not path.is_dir():
                text = "Task location or scan.json unavailable. Retrying on queue refresh."
            else:
                # Preserve actual integrity errors. Never bypass bundle checks.
                text = "Unable to open Native parameter editor: " + str(exc)
            message = QLabel(text, container)
            message.setTextFormat(Qt.PlainText)
            message.setWordWrap(True)
            layout.addWidget(message)
        for i in range(self.scanParametersWidget.count()):
            self.scanParametersWidget.widget(i).setEnabled(i == 0)
        self.scanParametersWidget.setCurrentIndex(0)
        self.scanParametersWidget.setEnabled(True)
        self.sequenceResolutionLabel.setVisible(False)

    def queue_selection_changed(self):
        index = self.queueWidget.currentRow()

        if index < 0:
            if not ui_runtime.editor_active:
                self._clear_native_draft_preview()
            self.deleteScanButton.setEnabled(False)
            self.stopScanButton.setEnabled(False)
            self.editScanButton.setEnabled(False)
            return
        if index >= len(ui_runtime.scan_queue_list):
            log.warning("Invalid scan queue index selected")
            return

        ui_runtime.update_scan_queue_list()
        scan_entry = ui_runtime.get_scan_queue_entry(index)
        if scan_entry is None:
            return

        native_draft = False
        if not ui_runtime.editor_active:
            if scan_entry.sequence == mri4all_defs.IMPORTED_PULSEQ:
                location = ui_runtime.get_scan_location(index)
                scan_task = task.read_task(location) if location else None
                if scan_task is None or scan_task.id != scan_entry.id:
                    # Folder rename can occur between the state probe and read.
                    # Keep the refresh marker, but never leave a stale editor
                    # or enabled actions attached to a different task.
                    self._show_native_draft(index, None)
                    self.deleteScanButton.setEnabled(False)
                    self.stopScanButton.setEnabled(False)
                    self.editScanButton.setEnabled(False)
                    return
                if getattr(scan_task, "native_bundle", None) is not None:
                    native_draft = True
                    self._show_native_draft(index, scan_task)
            if not native_draft:
                self._clear_native_draft_preview()

        if (
            scan_entry.state == mri4all_states.CREATED
            or scan_entry.state == mri4all_states.SCHEDULED_ACQ
        ):
            self.deleteScanButton.setEnabled(True)
        else:
            self.deleteScanButton.setEnabled(False)

        if (
            scan_entry.state == mri4all_states.CREATED
            or scan_entry.state == mri4all_states.SCHEDULED_ACQ
        ):
            self.deleteScanButton.setEnabled(True)
        else:
            self.deleteScanButton.setEnabled(False)

        if scan_entry.state in [
            mri4all_states.FAILURE,
            mri4all_states.COMPLETE,
            mri4all_states.SCHEDULED_RECON,
        ]:
            self.stopScanButton.setEnabled(False)
        else:
            self.stopScanButton.setEnabled(True)

        if native_draft:
            self.stopScanButton.setEnabled(scan_entry.state in (mri4all_states.SCHEDULED_ACQ, mri4all_states.ACQ))
        self.editScanButton.setEnabled(True)

    def ui_denoising_strength(self):
        value = self.denoisingSlider.value()
        description = "OFF"
        if value > 0:
            description = "LOW"
        if value > 3:
            description = "MEDIUM"
        if value > 6:
            description = "HIGH"
        self.denoisingValueLabel.setText(description + " (" + str(value) + ")")

    def init_seqparam_ui(self):
        self.denoisingSlider.valueChanged.connect(self.ui_denoising_strength)

    def load_seqparam_to_ui(self, scan_task):
        denoising_strength = scan_task.processing.denoising_strength
        if denoising_strength > 9:
            denoising_strength = 9
        if denoising_strength < 0:
            denoising_strength = 0
        self.denoisingSlider.setValue(denoising_strength)

    def store_seqparam_from_ui(self, scan_task):
        scan_task.processing.denoising_strength = self.denoisingSlider.value()

    def toggle_flexviewer(self):
        if self.flexViewerWindow.isVisible():
            self.flexViewerWindow.setVisible(False)
        else:
            self.flexViewerWindow.setVisible(True)

    def scanParametersWidgetChanged(self, index):
        # TODO: This is just a hack to make the Larmor frequency editable from the UI. Needs to be replaced with a cleaner solution.
        if index == 2:
            cfg.update()
            self.larmorSpinBox.setValue(cfg.LARMOR_FREQ)

    def update_larmor_clicked(self):
        # TODO: This is just a hack to make the Larmor frequency editable from the UI. Needs to be replaced with a cleaner solution.
        from sequences.common.util import reading_json_parameter, writing_json_parameter

        configuration_data = reading_json_parameter()
        configuration_data.rf_parameters.larmor_frequency_MHz = (
            self.larmorSpinBox.value()
        )
        writing_json_parameter(config_data=configuration_data)
        cfg.update()
        pass
    
    def _next_localizer_fov_changed(self, fov_cm):
        scene = self._next_localizer_scene

        if scene is None:
            return

        fov_m = float(cm_to_m(fov_cm))

        if fov_m <= 0:
            return

        new_size_norm = (
            fov_m / scene.reference_fov_m
        )

        plane_axes = {
            "Axial": ("x", "y"),
            "Coronal": ("x", "z"),
            "Sagittal": ("y", "z"),
        }

        for name, axes in plane_axes.items():
            box = scene.regions[name].state.fov_box

            for axis in axes:
                setattr(
                    box,
                    f"size_{axis}",
                    new_size_norm,
                )

            box.clamp()

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.refresh_planning_rois()

        self.planning3d.refresh_planning_geometry()
        self.planning3d.refresh_other_region_wireframes()

    def _show_next_localizer_planning(
        self,
        target_task,
        editable=True,
        reference_source=None,
    ):
        if reference_source is not None:
            result = reference_source
        else:
            result = self._find_localizer_for_gre(
                target_task
            )

        if result is None:
            log.warning(
                "No completed reference Localizer available"
            )
            return False

        source_path, source_task = result

        try:
            scene = make_next_localizer_scene(
                target_task=target_task,
                source_task=source_task,
                shared_shim_box=(
                    self.planning_state.shim_box
                ),
            )
        except (ValueError, TypeError, KeyError) as exc:
            log.error(
                f"Unable to initialize Localizer scene: {exc}"
            )
            return False

        views = (
            (1, "Axial", self.viewer1),
            (2, "Coronal", self.viewer2),
            (3, "Sagittal", self.viewer3),
        )

        image_specs = []

        # Resolve all source images before changing the UI.
        for index, orientation, viewer in views:
            result_item = next(
                (
                    item
                    for item in source_task.results
                    if (
                        item.type == "dicom"
                        and item.autoload_viewer == index
                    )
                ),
                None,
            )

            if result_item is None:
                log.warning(
                    f"Missing reference {orientation} image"
                )
                return False
            image_path = (
                Path(source_path)
                / result_item.file_path
            )
            image_specs.append(
                (orientation, viewer, image_path)
            )
        self._clear_imported_localizer_reference()
        self._next_localizer_scene = scene
        self.planning_scan_path = source_path

        for orientation, viewer, image_path in image_specs:
            viewer.clear_reconstruction_overlay_context()

            viewer.set_next_localizer_scene(
                scene,
                orientation,
                editable=editable,
            )

            # Image pixels and plane geometry belong to
            # the already acquired reference Localizer.
            viewer.view_data(
                str(image_path),
                "dicom",
                source_task,
            )

        self.planning3d.set_multi_region_scene(
            scene,
            editable=editable,
        )

        self._refresh_planning3d_localizer_images()

        self.applyPlanningButton.setEnabled(False)
        self.set3Viewers()

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.refresh_active_region_overlay()

        return True

    def _show_gre_planning(
        self,
        gre_task,
        editable=True,
    ):
        geometry = gre_task.other.get("geometry")

        if not isinstance(geometry, dict):
            return False

        result = self._find_localizer_for_gre(gre_task)
        if result is None:
            log.warning("GRE Localizer source unavailable")
            return False

        localizer_path, localizer_task = result

        try:
            gre_state = PlanningState()

            # Independent copy owned by the current GRE UI.
            gre_state.fov_box = Box3D(
                **copy.deepcopy(geometry["fov_box"])
            )

            if isinstance(
                geometry.get("shim_box"), dict
            ):
                gre_state.shim_box = Box3D(
                    **copy.deepcopy(
                        geometry["shim_box"]
                    )
                )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning(
                f"Invalid GRE planning state: {exc}"
            )
            return False

        views = [
            (1, "Axial", self.viewer1),
            (2, "Coronal", self.viewer2),
            (3, "Sagittal", self.viewer3),
        ]

        # Check all images before replacing any viewer.
        images = []
        for index, orientation, viewer in views:
            item = next(
                (
                    r for r in localizer_task.results
                    if r.type == "dicom"
                    and r.autoload_viewer == index
                ),
                None,
            )

            if item is None:
                log.warning(
                    f"Missing Localizer {orientation} image"
                )
                return False

            images.append((
                orientation,
                viewer,
                str(Path(localizer_path) / item.file_path),
            ))

        self._clear_imported_localizer_reference()
        self._gre_planning_state = gre_state
        self._active_gre_task = gre_task

        for orientation, viewer, image_path in images:
            viewer.clear_reconstruction_overlay_context()

            viewer.set_planning_context(
                orientation,
                gre_state,
                mode="gre",
                editable=editable,
            )

            # Pixel data and physical plane geometry
            # still belong to Localizer.
            viewer.view_data(
                image_path,
                "dicom",
                localizer_task,
            )

        localizer_fov_m = float(
            cm_to_m(localizer_task.parameters["FOV"])
        )

        self.planning3d.set_planning_context(
            gre_state,
            localizer_fov_m,
            show_fov=True,
        )

        self.planning3d.set_planning_editable(
            editable
        )

        self._refresh_planning3d_localizer_images()
        self.set3Viewers()

        return True
    
    def _refresh_gre_planning_from_task(self):
        """
        GRE parameter UI -> GRE planning overlays.
        """
        if self._active_gre_task is None:
            return

        if self._gre_planning_state is None:
            return

        geometry = self._active_gre_task.other.get(
            "geometry", {}
        )

        box_data = geometry.get("fov_box")
        if not isinstance(box_data, dict):
            return

        box = self._gre_planning_state.fov_box

        for key, value in box_data.items():
            if hasattr(box, key):
                setattr(box, key, float(value))

        for viewer in (
            self.viewer1,
            self.viewer2,
            self.viewer3,
        ):
            viewer.refresh_planning_rois()

        self.planning3d.refresh_planning_geometry()

