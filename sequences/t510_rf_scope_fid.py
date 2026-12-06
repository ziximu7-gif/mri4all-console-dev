"""Selectable fixed Pulseq FID bench sequence (not an imaging protocol)."""
from pathlib import Path
import json
import pickle
import tempfile

from sequences import SequenceBase
import common.logger as logger

log = logger.get_logger()


class SequenceT510RFScopeFID(SequenceBase, registry_key=Path(__file__).stem):
    GENERATED = False
    SOURCE_LABEL = 'Fixed released fid.seq (Pulseq 1.3, 47 words, 8 x 512 RX).'

    def __init__(self):
        super().__init__()
        self._params = self.get_default_parameters()
        self.calculated = False
        self.problem_list = []

    @classmethod
    def get_readable_name(cls):
        return 'T510 RF-scope FID (bench)'

    @classmethod
    def get_description(cls):
        return 'Released Pulseq FID, eight RX channels. Isolated bare-board only; no imaging.'

    @classmethod
    def get_default_parameters(cls):
        return {'run_on_board': False, 'confirm_bench': False}

    def get_parameters(self):
        return dict(self._params)

    def set_parameters(self, parameters, scan_task):
        self.calculated = False
        self.problem_list = []
        self._params = self.get_default_parameters()
        if (type(parameters) is not dict or set(parameters) != set(self._params)
                or any(type(v) is not bool for v in parameters.values())):
            self.problem_list.append('Invalid T510 bench parameters')
            return False
        self._params = dict(parameters)
        return True

    def setup_ui(self, widget):
        from PyQt5.QtWidgets import QVBoxLayout, QLabel, QCheckBox
        layout = widget.layout() or QVBoxLayout(widget)
        label = QLabel(self.SOURCE_LABEL+'\n'
                       'Default: offline synthetic capture.\n'
                       'Real mode emits RF from the isolated T510 DAC; NOT a patient or imaging scan.\n'
                       'Disconnect external RF amplifier, coils, gradient equipment and magnet.\n'
                       'Use proper 50-ohm bench loads and safe ADC input levels.', widget)
        label.setWordWrap(True)
        layout.addWidget(label)
        self._board = QCheckBox('Run one real RF-scope bench shot on T510', widget)
        self._confirm = QCheckBox('I confirm isolated bench connections, idle board and authorization', widget)
        layout.addWidget(self._board); layout.addWidget(self._confirm)
        self._board.toggled.connect(self._confirm.setEnabled)
        self._board.toggled.connect(lambda checked: None if checked else self._confirm.setChecked(False))
        self.write_parameters_to_ui(widget)
        self.show_ui_info_text(self.SOURCE_LABEL+' No physical gradient or reconstruction')
        return True

    def write_parameters_to_ui(self, widget):
        self._board.setChecked(self._params['run_on_board'])
        self._confirm.setEnabled(self._params['run_on_board'])
        self._confirm.setChecked(self._params['confirm_bench'] and self._params['run_on_board'])
        return True

    def read_parameters_from_ui(self, widget, scan_task):
        from services.acq import t510_rf_scope as bridge
        self.set_parameters({'run_on_board': self._board.isChecked(),
                             'confirm_bench': self._confirm.isChecked()}, scan_task)
        try: bridge.check_parameters(self._params)
        except bridge.BenchError as e: self.problem_list.append(str(e))
        return self.is_valid()

    def _check(self, scan_task):
        from services.acq import t510_rf_scope as bridge
        from common import config
        bridge.require(scan_task.sequence == self.get_name() and getattr(scan_task, 'pulseq', None) is None,
                       'Dedicated RF-scope task required')
        bridge.require(scan_task.parameters == self._params, 'Task parameters changed')
        mode = bridge.check_parameters(self._params)
        if mode == 'board': bridge.check_config(config.get_config())
        root = Path(self.get_working_folder())
        bridge.require(root.is_dir() and not root.is_symlink() and (root/'scan.json').is_file(), 'Invalid task root')
        for name in ('seq','rawdata','other'):
            p = root/name
            bridge.require(p.is_dir() and not p.is_symlink(), 'Invalid task subfolder: '+name)
        bridge.require(not bridge.stopped(root) and not scan_task.results
                       and not any((root/'rawdata').iterdir()) and not any((root/'other').iterdir()),
                       'Task cancelled or already attempted; create a new task after reviewing status')
        return root, mode

    def calculate_sequence(self, scan_task):
        from services.acq import t510_rf_scope as bridge
        self.calculated = False
        root, mode = self._check(scan_task)
        package = bridge.check_package()
        source = root/'seq/execution.seq'
        if self.GENERATED:
            from sequence_backend.t510_fid import generate
            generate(source)
        else:
            with source.open('xb') as f:
                f.write((package/'sequences/fid.seq').read_bytes())
            bridge.require(bridge.digest(source) == bridge.FID_SHA, 'FID snapshot mismatch')
        self._source_sha = bridge.digest(source)
        scan_task.processing.recon_mode = 'bypass'
        self.calculated = True
        log.info(f'T510_RF_SCOPE prepared {"MRI4ALL-generated Pulseq 1.5" if self.GENERATED else "fixed FID"}; '
                 f'mode={mode}; execution_sha256={self._source_sha}; no device command sent')
        return True

    def run_sequence(self, scan_task):
        from services.acq import t510_rf_scope as bridge
        from common.types import ResultItem
        from matplotlib.figure import Figure
        import numpy as np
        bridge.require(self.calculated, 'FID not calculated or already attempted')
        self.calculated = False
        root, mode = self._check(scan_task)
        bridge.require(scan_task.processing.recon_mode == 'bypass', 'Bench task must bypass reconstruction')
        other = root/'other'
        # Persist an attempt before launching; failed/unknown shots are never retried.
        with (other/'t510_rf_scope_attempt.json').open('x', encoding='utf-8') as f:
            json.dump({'mode':mode,'sequence_sha256':self._source_sha,'automatic_retry':False,
                       'mri4all_generated':self.GENERATED}, f)
        log.info(f'T510_RF_SCOPE start {mode}; {self.SOURCE_LABEL}; one shot only')
        with tempfile.TemporaryDirectory(prefix='.t510-fid-', dir=other) as tmp:
            stage = Path(tmp)
            rx, meta = bridge.run_worker(root, stage, mode, notify=log.info,
                                         generated=self.GENERATED, expected_source_sha=self._source_sha)
            bridge.require(not bridge.stopped(root), 'Task cancelled after capture')
            np.save(stage/'raw.npy', rx[0], allow_pickle=False)
            np.save(stage/'raw_rx8.npy', rx, allow_pickle=False)
            fig = Figure(figsize=(7,4))
            ax = fig.add_subplot(111)
            t = np.arange(512)*meta['dwell_us']/1000
            for i, trace in enumerate(rx): ax.plot(t, np.abs(trace), label=f'RX{i}')
            ax.set_xlabel('Time (ms)'); ax.set_ylabel('Magnitude (normalized)')
            ax.set_title(('MRI4ALL generated FID' if self.GENERATED else 'T510 bench FID')+' — '+('hardware' if mode=='board' else 'synthetic OFFLINE'))
            ax.legend(ncol=4, fontsize=8); fig.tight_layout()
            with (stage/'t510_rf_scope.plot').open('wb') as f: pickle.dump(fig, f)
            meta.update(mri4all_reconstruction='bypass', image_acquired=False,
                        raw_rx0_shape=[512], raw_rx8_shape=[8,512], hardware_acquired=mode=='board')
            (stage/'t510_rf_scope.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            bridge.require(not bridge.stopped(root), 'Task cancelled before publishing')
            # Queue owns the task folder; no overwrite of existing results.
            for name in ('raw.npy','raw_rx8.npy'):
                (stage/name).replace(root/'rawdata'/name)
            for name in ('capture.npz','machine_code.bin','t510_rf_scope.plot','t510_rf_scope.json'):
                (stage/name).replace(other/name)
            if self.GENERATED:
                (stage/'t510_execution.seq').replace(root/'seq/t510_execution.seq')
        scan_task.results.append(ResultItem(type='plot', name=('MRI4ALL generated FID (' if self.GENERATED else 'T510 FID (')+mode+')',
            description='Eight-channel bench signal, not an image', file_path='other/t510_rf_scope.plot',
            primary=True, autoload_viewer=1))
        log.info(f'T510_RF_SCOPE complete mode={mode}; rx_shape=(8,512); reconstruction bypass')
        return True


class SequenceMRI4ALLGeneratedFID(SequenceT510RFScopeFID, registry_key='t510_generated_fid'):
    GENERATED = True
    SOURCE_LABEL = 'MRI4ALL-generated Pulseq 1.5 FID: 10 us RF, 400.2283 MHz, 8 x 512 RX.'

    @classmethod
    def get_readable_name(cls):
        return 'MRI4ALL FID (T510 bench)'

    @classmethod
    def get_description(cls):
        return 'Generate our own Pulseq FID, compile for T510, acquire eight channels. Isolated RF-scope bench only.'
