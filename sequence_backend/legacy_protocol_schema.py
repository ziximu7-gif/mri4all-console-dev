"""Read-only inventory of the original MRI4ALL sequence GUI contracts.

This module deliberately does not import PyQt or instantiate sequence classes.
It reads the legacy sequence Python source and Qt Designer .ui files with the
Python standard library, so it can be used by offline tooling and tests.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


SCHEMA_VERSION = 1
DEFAULT_SEQUENCE_ROOT = Path(__file__).resolve().parents[1] / "sequences"

_WIDGET_TYPES = {
    "QSpinBox": "integer",
    "QDoubleSpinBox": "number",
    "QComboBox": "string",
    "QCheckBox": "boolean",
    "QRadioButton": "boolean",
    "QLineEdit": "string",
    "QSlider": "integer",
    "QLabel": "display",
}

_LABELS = {
    "TE": "TE",
    "TE1": "TE 1",
    "TE2": "TE 2",
    "TR": "TR",
    "FA": "Flip Angle",
    "flipangle": "Flip Angle",
    "NSA": "Averages",
    "FOV": "FOV",
    "baseresolution": "Base Resolution",
    "Base_Resolution": "Base Resolution",
    "slices": "Partitions",
    "Slices": "Partitions",
    "BW": "Bandwidth",
    "orientation": "Encoding Orientation",
    "Orientation": "Orientation",
    "trajectory": "Trajectory",
    "Trajectory": "Trajectory",
    "ordering": "Ordering",
    "Ordering": "Ordering",
    "readout_direction": "Readout Direction",
    "PE_Ordering": "PE Ordering",
    "PF": "Partial Fourier",
    "ETL": "Echo Train Length",
    "Slice_Thickness": "Slice Thickness",
    "ADC_samples": "ADC Samples",
    "ADC_duration": "ADC Duration",
    "Gradient": "Gradient",
    "view_traj": "Visualize Trajectory",
    "debug_plot": "Debug Plot",
    "Plot_Timing": "Plot Timing",
}

_UNITS = {
    "TE": "ms", "TE1": "ms", "TE2": "ms", "TR": "ms",
    "FOV": "cm", "Slice_Thickness": "mm",
    "BW": "Hz", "FA": "degrees", "flipangle": "degrees",
    "ADC_samples": "samples", "ADC_duration": "us",
    "ETL": "echoes", "NSA": "averages", "PF": "fraction",
    "baseresolution": "samples", "Base_Resolution": "samples",
    "slices": "partitions", "Slices": "partitions",
}

_DISPLAY_UNITS = {
    "ms": ("ms", 1.0),
    "cm": ("cm", 1.0),
    "mm": ("mm", 1.0),
    "Hz": ("kHz", 0.001),
    "degrees": ("deg", 1.0),
    "us": ("us", 1.0),
}

_GROUPS = {
    "Timing": {"TE", "TE1", "TE2", "TR"},
    "RF": {"FA", "flipangle"},
    "Geometry": {
        "FOV", "Slice_Thickness", "orientation", "Orientation",
        "readout_direction",
    },
    "Acquisition": {
        "NSA", "BW", "baseresolution", "Base_Resolution", "slices",
        "Slices", "trajectory", "Trajectory", "ordering", "Ordering",
        "PE_Ordering", "PF", "ETL", "ADC_samples", "ADC_duration",
        "Gradient",
    },
    "Display": {"view_traj", "debug_plot", "Plot_Timing"},
    "Hardware": {"confirm_query", "run_on_board", "confirm_bench"},
}


class LegacySchemaError(ValueError):
    """The legacy source does not expose a statically readable schema."""


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None


def _method(class_node, name):
    return next(
        (node for node in class_node.body
         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
         and node.name == name),
        None,
    )


def _return_expression(function_node):
    if function_node is None:
        return None
    for node in function_node.body:
        if isinstance(node, ast.Return):
            return node.value
    return None


def _return_dict(function_node):
    expression = _return_expression(function_node)
    if not isinstance(expression, ast.Dict):
        return {}
    result = {}
    for key_node, value_node in zip(expression.keys, expression.values):
        key = _literal(key_node)
        value = _literal(value_node)
        if isinstance(key, str):
            result[key] = value
    return result


def _registry_key(class_node, module_stem):
    for keyword in class_node.keywords:
        if keyword.arg != "registry_key":
            continue
        value = keyword.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
        # The standard legacy declaration is registry_key=Path(__file__).stem.
        if isinstance(value, ast.Attribute) and value.attr == "stem":
            return module_stem
    return None


def _find_module(sequence_name, sequence_root):
    direct = sequence_root / (sequence_name + ".py")
    if direct.is_file():
        return direct
    for path in sorted(sequence_root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and _registry_key(node, path.stem) == sequence_name:
                return path
    raise LegacySchemaError(f"Unknown legacy sequence: {sequence_name}")


def _find_class(tree, sequence_name, module_stem):
    candidates = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    for node in candidates:
        if _registry_key(node, module_stem) == sequence_name:
            return node
    if sequence_name == module_stem:
        for node in candidates:
            if _method(node, "get_default_parameters") is not None:
                return node
    raise LegacySchemaError(f"No sequence class found for {sequence_name}")


def _class_parameter_defaults(class_node):
    values = {}
    for node in class_node.body:
        target = None
        value_node = None
        if isinstance(node, ast.AnnAssign):
            target, value_node = node.target, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value_node = node.targets[0], node.value
        if isinstance(target, ast.Name) and target.id.startswith("param_"):
            value = _literal(value_node)
            if value is not None:
                values[target.id[len("param_"):]] = value
    return values


def _parameter_attribute_map(class_node):
    result = {}
    expression = _return_expression(_method(class_node, "get_parameters"))
    if not isinstance(expression, ast.Dict):
        return result
    for key_node, value_node in zip(expression.keys, expression.values):
        key = _literal(key_node)
        if (isinstance(key, str) and isinstance(value_node, ast.Attribute)
                and isinstance(value_node.value, ast.Name)
                and value_node.value.id == "self"):
            result[key] = value_node.attr
    return result


def _widget_read_map(class_node):
    result = {}
    function = _method(class_node, "read_parameters_from_ui")
    if function is None:
        return result
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"):
            continue
        for child in ast.walk(node.value):
            if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
                continue
            accessor = child.func
            widget = accessor.value
            if (isinstance(widget, ast.Attribute)
                    and isinstance(widget.value, ast.Name)
                    and widget.value.id == "widget"):
                result[target.attr] = {
                    "name": widget.attr,
                    "getter": accessor.attr,
                }
                break
    return result



def _hidden_widget_names(class_node):
    result = set()
    function = _method(class_node, "setup_ui")
    if function is None:
        return result
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        target = node.func.value
        is_hidden = node.func.attr == "hide"
        if node.func.attr == "setVisible" and node.args:
            is_hidden = _literal(node.args[0]) is False
        if is_hidden and (isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "widget"):
            result.add(target.attr)
    return result


def _runtime_combo_choices(class_node):
    result = {}
    function = _method(class_node, "setup_ui")
    if function is None:
        return result
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        target = node.func.value
        if not (isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "widget"):
            continue
        if node.func.attr == "addItems" and node.args:
            values = _literal(node.args[0])
            if isinstance(values, (list, tuple)):
                result.setdefault(target.attr, []).extend(
                    value for value in values if isinstance(value, str)
                )
        elif node.func.attr == "addItem" and node.args:
            value = _literal(node.args[0])
            if isinstance(value, str):
                result.setdefault(target.attr, []).append(value)
    return result


def _xml_value(parent, property_name, default=None):
    prop = parent.find(f"./property[@name='{property_name}']")
    if prop is None or len(prop) == 0:
        return default
    value = prop[0]
    text = value.text
    if value.tag in {"number", "int"}:
        try:
            return int(text)
        except (TypeError, ValueError):
            return default
    if value.tag == "double":
        try:
            return float(text)
        except (TypeError, ValueError):
            return default
    if value.tag == "bool":
        return str(text).lower() == "true"
    if value.tag == "string":
        return text or ""
    return default


def _ui_widgets(ui_path):
    if not ui_path.is_file():
        return {}
    try:
        root = ET.parse(ui_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise LegacySchemaError(f"Cannot parse Qt Designer file {ui_path}: {exc}") from exc
    result = {}
    for widget in root.findall(".//widget"):
        name = widget.attrib.get("name")
        klass = widget.attrib.get("class")
        if not name or not klass:
            continue
        if klass not in _WIDGET_TYPES:
            continue
        if klass == "QLabel" and not (name.startswith("Planning") and name.endswith("_Value")):
            continue
        items = []
        if klass == "QComboBox":
            for item in widget.findall("./item"):
                text = _xml_value(item, "text", "")
                items.append(text)
        minimum_default = 0
        maximum_default = 99
        step_default = 1
        decimals_default = 2
        record = {
            "name": name,
            "qt_class": klass,
            "type": _WIDGET_TYPES[klass],
            "minimum": _xml_value(widget, "minimum", minimum_default)
                if klass in {"QSpinBox", "QDoubleSpinBox", "QSlider"} else None,
            "maximum": _xml_value(widget, "maximum", maximum_default)
                if klass in {"QSpinBox", "QDoubleSpinBox", "QSlider"} else None,
            "single_step": _xml_value(widget, "singleStep", step_default)
                if klass in {"QSpinBox", "QDoubleSpinBox", "QSlider"} else None,
            "decimals": _xml_value(widget, "decimals", decimals_default)
                if klass == "QDoubleSpinBox" else None,
            "max_length": _xml_value(widget, "maxLength", 32767)
                if klass == "QLineEdit" else None,
            "checked": _xml_value(widget, "checked", False)
                if klass in {"QCheckBox", "QRadioButton"} else None,
            "text": _xml_value(widget, "text", "")
                if klass in {"QCheckBox", "QRadioButton"} else "",
            "choices": items,
            "suffix": _xml_value(widget, "suffix", "")
                if klass in {"QSpinBox", "QDoubleSpinBox"} else "",
        }
        result[name] = record
    return result


def _group(parameter_id):
    for group, members in _GROUPS.items():
        if parameter_id in members:
            return group
    return "Other"


def _compile_mode(parameter_id):
    if _group(parameter_id) == "Display":
        return "ui_only"
    if parameter_id in {"orientation", "Orientation", "readout_direction"}:
        return "geometry"
    if _group(parameter_id) == "Hardware":
        return "hardware_control"
    # FOV and Slice Thickness alter generated physical events; they are not
    # geometry-only display fields. No field is marked Soft Delay here.
    return "generator"


def _parameter_type(default, widget):
    if widget:
        return widget["type"]
    if isinstance(default, bool):
        return "boolean"
    if isinstance(default, int):
        return "integer"
    if isinstance(default, float):
        return "number"
    if isinstance(default, str):
        return "string"
    return "unknown"


def _readable_name(class_node, method_name, fallback):
    value = _literal(_return_expression(_method(class_node, method_name)))
    return value if isinstance(value, str) else fallback


def describe_legacy_sequence(sequence_name, *, sequence_root=None):
    """Return original parameters, UI controls and hidden class defaults.

    Values/ranges are read from the legacy class and .ui file. Validation rules
    remain owned by the original sequence class and are not inferred here.
    """
    root = Path(sequence_root or DEFAULT_SEQUENCE_ROOT).expanduser().resolve()
    module_path = _find_module(sequence_name, root)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    class_node = _find_class(tree, sequence_name, module_path.stem)
    defaults = _return_dict(_method(class_node, "get_default_parameters"))
    class_defaults = _class_parameter_defaults(class_node)
    key_to_attribute = _parameter_attribute_map(class_node)
    widget_reads = _widget_read_map(class_node)
    hidden_widgets = _hidden_widget_names(class_node)
    ui_path = root / sequence_name / "interface.ui"
    widgets = _ui_widgets(ui_path)
    for widget_name, choices in _runtime_combo_choices(class_node).items():
        if widget_name in widgets:
            widgets[widget_name]["choices"] = list(dict.fromkeys(
                [*widgets[widget_name]["choices"], *choices]
            ))

    parameter_ids = list(dict.fromkeys([*defaults, *key_to_attribute]))
    parameters = []
    used_widgets = set()
    for parameter_id in parameter_ids:
        attribute = key_to_attribute.get(parameter_id)
        if attribute is None:
            attribute = "param_" + parameter_id
        attribute_suffix = attribute.removeprefix("param_")
        default_known = parameter_id in defaults or attribute_suffix in class_defaults
        default = defaults.get(parameter_id, class_defaults.get(attribute_suffix))
        read = widget_reads.get(attribute)
        widget = widgets.get(read["name"]) if read else None
        if widget is None:
            token = re.sub(r"[^a-z0-9]", "", parameter_id.lower())
            candidates = [
                candidate for candidate in widgets.values()
                if re.sub(r"[^a-z0-9]", "", candidate["name"].lower()).startswith(token)
            ]
            if len(candidates) == 1:
                widget = candidates[0]
        if widget:
            used_widgets.add(widget["name"])
        kind = _parameter_type(default, widget)
        choices = list(widget["choices"]) if widget and widget["choices"] else []
        unit = _UNITS.get(parameter_id, "")
        display_unit, display_scale = _DISPLAY_UNITS.get(unit, (unit, 1.0))
        parameters.append({
            "id": parameter_id,
            "legacy_attribute": attribute,
            "name": _LABELS.get(parameter_id, parameter_id.replace("_", " ")),
            "type": kind,
            "default": default,
            "default_known": bool(default_known),
            "unit": unit,
            "display_unit": display_unit,
            "display_scale": display_scale,
            "min": widget["minimum"] if widget and kind in {"integer", "number"} else None,
            "max": widget["maximum"] if widget and kind in {"integer", "number"} else None,
            "step": widget["single_step"] if widget and kind in {"integer", "number"} else None,
            "precision": widget["decimals"] if widget and kind == "number" else None,
            "choices": choices,
            "group": _group(parameter_id),
            "widget": (
                "spinbox" if widget and widget["qt_class"] == "QSpinBox" else
                "double_spinbox" if widget and widget["qt_class"] == "QDoubleSpinBox" else
                "combobox" if widget and widget["qt_class"] == "QComboBox" else
                "checkbox" if widget and widget["qt_class"] in {"QCheckBox", "QRadioButton"} else
                "line_edit" if widget and widget["qt_class"] == "QLineEdit" else
                "none"
            ),
            "widget_name": widget["name"] if widget else None,
            "widget_getter": read["getter"] if read else None,
            "widget_bound_to_reader": read is not None,
            "ui_suffix": widget["suffix"] if widget else "",
            "widget_text": widget["text"] if widget else "",
            "ui_hidden": bool(widget and widget["name"] in hidden_widgets),
            "ui_exposed": bool(widget and widget["name"] not in hidden_widgets),
            "compile_mode": _compile_mode(parameter_id),
            "mapping_status": "not_mapped",
        })

    auxiliary_controls = []
    for name, widget in widgets.items():
        if name in used_widgets:
            continue
        auxiliary_controls.append({
            **widget,
            "role": "auxiliary",
            "hidden": name in hidden_widgets,
            "group": "Planning" if name.startswith("Planning") else "Other",
        })

    internal_parameters = []
    mapped_attributes = set(key_to_attribute.values())
    for suffix, value in class_defaults.items():
        attribute = "param_" + suffix
        if attribute not in mapped_attributes:
            internal_parameters.append({
                "id": suffix,
                "legacy_attribute": attribute,
                "default": value,
                "reason": "class_default_not_exposed_by_get_parameters",
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "schema_kind": "mri4all_legacy_protocol",
        "sequence_name": sequence_name,
        "module": module_path.name,
        "class_name": class_node.name,
        "readable_name": _readable_name(class_node, "get_readable_name", sequence_name),
        "description": _readable_name(class_node, "get_description", ""),
        "ui_file": str(ui_path.relative_to(root)) if ui_path.is_file() else None,
        "has_ui_file": ui_path.is_file(),
        "parameters": parameters,
        "auxiliary_controls": auxiliary_controls,
        "internal_parameters": internal_parameters,
        "validation_owner": "legacy_sequence.validate_parameters",
        "validation_rules_extracted": False,
        "notes": [
            "Parameter defaults come from get_default_parameters(), with class param_* defaults used only when a key is missing.",
            "Widget ranges and choices come from the matching Qt Designer .ui control.",
            "The original sequence validate_parameters() remains authoritative.",
            "No parameter is Soft Delay eligible until a sequence-specific probe and compiler validation pass.",
        ],
    }


def list_legacy_sequences(*, sequence_root=None):
    root = Path(sequence_root or DEFAULT_SEQUENCE_ROOT).expanduser().resolve()
    names = []
    for module_path in sorted(root.glob("*.py")):
        if module_path.name.startswith("_"):
            continue
        try:
            tree = ast.parse(module_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if _method(node, "get_default_parameters") is None:
                continue
            name = _registry_key(node, module_path.stem)
            if name:
                names.append(name)
    return sorted(set(names))


def build_legacy_inventory(*, sequence_root=None):
    root = Path(sequence_root or DEFAULT_SEQUENCE_ROOT).expanduser().resolve()
    sequences = [
        describe_legacy_sequence(name, sequence_root=root)
        for name in list_legacy_sequences(sequence_root=root)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_kind": "mri4all_legacy_protocol_inventory",
        "sequence_root": str(root),
        "sequence_count": len(sequences),
        "sequences": sequences,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export original MRI4ALL GUI parameter schemas.")
    parser.add_argument("--sequence-root", type=Path, default=DEFAULT_SEQUENCE_ROOT)
    parser.add_argument("--sequence", action="append", dest="sequences")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.sequence_root.expanduser().resolve()
    if args.sequences:
        records = [describe_legacy_sequence(name, sequence_root=root) for name in args.sequences]
        report = {
            "schema_version": SCHEMA_VERSION,
            "schema_kind": "mri4all_legacy_protocol_inventory",
            "sequence_root": str(root),
            "sequence_count": len(records),
            "sequences": records,
        }
    else:
        report = build_legacy_inventory(sequence_root=root)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"Wrote {report['sequence_count']} sequence schemas to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
