"""Shared Native schema widgets for protocol presets and scan-specific forms."""
from PyQt5.QtWidgets import QComboBox, QLineEdit

from sequence_backend import parameter_schema as typed


class NativeParameterFields:
    def __init__(self):
        self.inputs = {}
        self.display_values = {}

    def create(self, row, value):
        choices = row.get('choices') or ([False, True] if row['type'] == 'boolean' else [])
        if choices:
            field = QComboBox()
            if row.get('optional'):
                field.addItem('Auto', None)
            for choice in choices:
                field.addItem(typed.display(row, choice), choice)
        else:
            field = QLineEdit()
            if row.get('optional'):
                field.setPlaceholderText('Auto or value')
        field.setObjectName('native_parameter_' + row['id'])
        self.inputs[row['id']] = field
        self.set_value(row, field, value)
        return field

    def set_value(self, row, field, value):
        if isinstance(field, QComboBox):
            for index in range(field.count()):
                item = field.itemData(index)
                if type(item) is type(value) and item == value:
                    field.setCurrentIndex(index)
                    return
            for index in range(field.count()):
                if field.itemData(index) == value:
                    field.setCurrentIndex(index)
                    return
            raise ValueError(f"{row['id']}: value is not in the official choices")
        text = typed.display(row, value)
        # Preserve the exact canonical value for every untouched display string.
        self.display_values[row['id']] = (text, value)
        field.setText(text)

    def values(self, rows):
        values = {}
        for row in rows:
            key = row['id']
            field = self.inputs[key]
            if isinstance(field, QComboBox):
                if field.currentIndex() < 0:
                    raise ValueError(f'{key}: select a value')
                values[key] = field.currentData()
            else:
                text, canonical = self.display_values[key]
                values[key] = canonical if field.text() == text else typed.parse_display(row, field.text())
        return typed.select_values(rows, values)
