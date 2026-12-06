"""Qt editor smoke test, no network or scan execution."""
from types import SimpleNamespace as NS
import pytest


@pytest.mark.parametrize('key', ['t510_rf_scope_fid', 't510_generated_fid'])
def test_rf_scope_editor(key):
    from PyQt5.QtWidgets import QApplication,QWidget,QLabel
    from sequences import SequenceBase
    app=QApplication.instance() or QApplication([])
    cls=SequenceBase.get_sequence(key); obj=cls()
    widget=QWidget(); info=QLabel(); task=NS()
    try:
        assert obj.init_ui(widget,info)
        assert obj.write_parameters_to_ui(widget)
        assert obj.read_parameters_from_ui(widget,task)
        assert obj.get_parameters()=={'run_on_board':False,'confirm_bench':False}
        obj._board.setChecked(True)
        assert not obj.read_parameters_from_ui(widget,task)
        obj._confirm.setChecked(True)
        assert obj.read_parameters_from_ui(widget,task)
        assert obj.get_parameters()=={'run_on_board':True,'confirm_bench':True}
        obj._board.setChecked(False)
        assert obj.read_parameters_from_ui(widget,task)
        assert obj.get_parameters()=={'run_on_board':False,'confirm_bench':False}
    finally:
        widget.close(); info.close()
