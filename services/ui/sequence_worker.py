"""Run library operations without blocking Qt's event loop."""
from PyQt5.QtCore import QThread, pyqtSignal


class LibraryWorker(QThread):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, operation, *args, parent=None, **kwargs):
        super().__init__(parent)
        self.operation = operation
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            self.succeeded.emit(self.operation(*self.args, **self.kwargs))
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')
