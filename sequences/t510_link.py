"""A selectable GUI diagnostic, deliberately not an imaging Pulseq sequence."""
from pathlib import Path
import json
import pickle
import tempfile

from sequences import SequenceBase
import common.logger as logger

log = logger.get_logger()


class SequenceT510Link(SequenceBase, registry_key=Path(__file__).stem):
    def __init__(self):
        super().__init__()
        self._confirmed = False
        self.calculated = False
        self.problem_list = []

    @classmethod
    def get_readable_name(cls):
        return 'T510 Link Test (read-only)'

    @classmethod
    def get_description(cls):
        return 'T510 identity query only. No RF, gradient, ADC, or waveform execution.'

    @classmethod
    def get_default_parameters(cls):
        return {'confirm_query': False}

    def get_parameters(self):
        return {'confirm_query': self._confirmed}

    def set_parameters(self, parameters, scan_task):
        self.calculated = False
        self._confirmed = False
        self.problem_list = []
        if (not isinstance(parameters, dict) or set(parameters) != {'confirm_query'}
                or type(parameters['confirm_query']) is not bool):
            self.problem_list.append('Invalid T510 diagnostic parameters')
            return False
        self._confirmed = parameters['confirm_query']
        # Unconfirmed drafts must remain editable. Check again at acquisition.
        return True

    def setup_ui(self, widget):
        from PyQt5.QtWidgets import QVBoxLayout, QLabel, QCheckBox
        layout = widget.layout()
        if layout is None:
            layout = QVBoxLayout(widget)
        text = QLabel('Target: 192.168.2.99 (Scanner IP in Configuration)\n'
                      'Uses configured MaRCoS port. Hardware Simulation must be False.\n'
                      'Sends are_you_real only. No pulse sequence, RF, gradients or ADC.', widget)
        text.setWordWrap(True)
        layout.addWidget(text)
        self._confirm_box = QCheckBox('T510 is idle; read-only query is permitted', widget)
        layout.addWidget(self._confirm_box)
        self._confirm_box.setChecked(self._confirmed)
        self.show_ui_info_text('Read-only connection diagnostic; no image acquisition')
        return True

    def write_parameters_to_ui(self, widget):
        self._confirm_box.setChecked(self._confirmed)
        return True

    def read_parameters_from_ui(self, widget, scan_task):
        self.set_parameters({'confirm_query': bool(self._confirm_box.isChecked())}, scan_task)
        if not self._confirmed:
            self.problem_list.append('Confirm permission to query the idle T510')
        return self.is_valid()

    @staticmethod
    def _stopped(root):
        stop = root/'STOP'
        return stop.exists() or stop.is_symlink()

    def _check_task(self, scan_task):
        from services.acq.t510_link import require
        require(scan_task.sequence == self.get_name() and getattr(scan_task, 'pulseq', None) is None,
                'T510 diagnostic must be a dedicated non-Pulseq task')
        require(self._confirmed and scan_task.parameters == self.get_parameters(),
                'T510 identity query has not been confirmed')
        root = Path(self.get_working_folder())
        require(root.is_dir() and not root.is_symlink() and (root/'scan.json').is_file(),
                'Missing or unsafe diagnostic task folder')
        require(not self._stopped(root), 'T510 link cancelled')
        for name in ('rawdata', 'other'):
            folder = root/name
            require(folder.is_dir() and not folder.is_symlink(), 'Missing or unsafe task folder: '+name)
        require(not any((root/'rawdata').iterdir()) and not scan_task.results,
                'Diagnostic task already has acquisition results')
        for name in ('t510_link.json', 't510_link.plot'):
            path = root/'other'/name
            require(not path.exists() and not path.is_symlink(), 'Existing diagnostic artifact: '+name)
        return root

    def calculate_sequence(self, scan_task):
        self.calculated = False
        self._check_task(scan_task)
        scan_task.processing.recon_mode = 'bypass'
        self.calculated = True
        log.info('T510_LINK prepared read-only diagnostic; no waveform generated')
        return True

    def run_sequence(self, scan_task):
        from services.acq import t510_link
        from common import config
        from common.types import ResultItem
        from external.marcos_client import local_config
        from matplotlib.figure import Figure
        t510_link.require(self.calculated, 'Diagnostic not calculated')
        self.calculated = False  # no re-execution on the same instance
        root = self._check_task(scan_task)
        # ACQ reloads this configuration before every task. Do not use the
        # old import-time local_config.ip_address or hardcode the service port.
        t510_link.require(scan_task.processing.recon_mode == 'bypass', 'Diagnostic reconstruction must remain bypass')
        host, port = t510_link.checked_endpoint(config.get_config(), local_config.port)
        log.info(f'T510_LINK starting read-only query to {host}:{port}')
        report = t510_link.query_identity(host, port,
                    cancelled=lambda: self._stopped(root), notify=log.info)
        self._check_task(scan_task)
        # Reuse the normal ResultItem plot viewer; display text, not fake ADC.
        fig = Figure(figsize=(6, 3))
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(.02, .92, 'T510: HARDWARE IDENTITY REPLY', fontsize=13, weight='bold', va='top')
        ax.text(.02, .72, f"Endpoint: {report['host']}:{report['port']}\n"
                f"Protocol: {report['protocol_version']}\n"
                f"Elapsed: {report['elapsed_s']:.3f} s\n"
                'Read-only query; no waveform or ADC executed.', va='top', fontsize=11)
        result = ResultItem(name='T510 Link', description='Read-only hardware identity reply; no scan',
                            type='plot', primary=True, autoload_viewer=1,
                            file_path='other/t510_link.plot')
        other = root/'other'
        with tempfile.TemporaryDirectory(prefix='.t510-link-', dir=other) as tmp:
            stage = Path(tmp)
            (stage/'t510_link.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            with (stage/'t510_link.plot').open('wb') as f:
                pickle.dump(fig, f)
            self._check_task(scan_task)
            # Queue owns the task exclusively, with no overwrite/retry.
            (stage/'t510_link.json').replace(other/'t510_link.json')
            (stage/'t510_link.plot').replace(other/'t510_link.plot')
        scan_task.results.append(result)
        log.info('T510_LINK diagnostic complete; no imaging acquisition performed')
        return True
