"""Wire format shared by the agent, task manager and isolated live canvas."""

import re

from desktop_control import CAPTURE_FIELDS, capture_options
from python_sandbox import validate_script
from permissions import INPUT, Terms


MAX_PIXELS = 32 * 1024**2
MAX_VIEWS = 100
MAX_SOURCES = 16


def worker_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[\w -]{1,48}', name) or name.strip() != name:
        raise ValueError('Use 1–48 letters, digits, spaces, hyphens or underscores for the worker name')
    return name


def check_size(width, height):
    if min(width, height) < 1 or max(width, height) > 32768 or width * height > MAX_PIXELS:
        raise ValueError("Live image must fit 32 megapixels and 32768 pixels per side")


def box(value, *, placement=False):
    if (not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value)
            or min(value[:2]) < (-32768 if placement else 0) or max(value[:2]) > 32768):
        raise ValueError("Expected a live [x,y,width,height] rectangle")
    check_size(*value[2:])
    return value


def index(value, field, minimum=0):
    if type(value) is not int or not minimum <= value <= 0xffffffff:
        raise ValueError(f"Invalid live {field}")


def validate_views(views, names, *, dynamic=False, monitors=()):
    if not isinstance(views, list) or len(views) > MAX_VIEWS:
        raise ValueError("Expected at most 100 live views")
    total = 0
    for view in views:
        if not isinstance(view, dict):
            raise ValueError("Expected live view objects")
        if 'monitor' in view:
            index(view['monitor'], 'view monitor')
            if monitors != 'all' and view['monitor'] not in monitors:
                raise ValueError('View monitor outside live destinations')
        if 'type' in view:
            if (view['type'] not in ('line', 'ellipse', 'rect', 'text', 'erase') or
                    len(str(view.get('text', ''))) > 512):
                raise ValueError("Expected a live drawing primitive with at most 512 characters")
            continue
        allowed = {'monitor', 'rect', 'crop', 'opacity', 'fit', 'rotate', 'flip_x', 'flip_y'}
        if dynamic and 'array' in view:
            size = view['array']
            if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int for v in size):
                raise ValueError("Expected RGBA [width,height]")
            check_size(*size)
            total += size[0] * size[1]
            if total > MAX_PIXELS:
                raise ValueError("Live pixel output limit exceeded")
            allowed.add('array')
        else:
            if not isinstance(view.get('source'), str) or view['source'] not in names:
                raise ValueError("Expected a declared live source name")
            allowed.add('source')
        if set(view) - allowed or view.get('fit', 'contain') not in ('contain', 'stretch', 'cover'):
            raise ValueError("Invalid live view fields or fit")
        if 'rect' in view:
            box(view['rect'], placement=True)
        if 'crop' in view:
            box(view['crop'])
        for field in ('flip_x', 'flip_y'):
            if type(view.get(field, False)) is not bool:
                raise ValueError(f"Expected boolean {field}")
        for field, low, high in [('opacity', 0, 1), ('rotate', -360, 360)]:
            v = view.get(field, 0)
            if type(v) not in (int, float) or not low <= v <= high:
                raise ValueError(f"Invalid live {field}")


def validate_live(spec, python_enabled):
    if 'monitors' in spec:
        if 'monitor' in spec or 'output' in spec:
            raise ValueError('Use monitors or a single monitor with optional output, not both')
        selection = spec['monitors']
        if selection != 'all':
            if not isinstance(selection, list) or not selection:
                raise ValueError('Expected all or a nonempty list of live monitors')
            for i in selection:
                index(i, 'destination monitor')
            if len(set(selection)) != len(selection):
                raise ValueError('Specify each live destination monitor once')
    else:
        index(spec.get('monitor'), 'destination monitor')
        if 'output' in spec:
            box(spec['output'])
    rate = spec.get('fps', 'auto')
    if rate != 'auto' and (type(rate) is not int or not 1 <= rate <= 360):
        raise ValueError("Expected auto or 1..360 live fps")
    if type(spec.get('sync', False)) is not bool:
        raise ValueError("Expected boolean sync")
    sources = spec.get('sources')
    if not isinstance(sources, list) or len(sources) > MAX_SOURCES or not sources and 'code' not in spec:
        raise ValueError("Expected up to 16 named live sources; empty requires code")
    inputs = spec.get('inputs', [])
    if not isinstance(inputs, list) or type(spec.get('simulate', False)) is not bool:
        raise ValueError('Specify input contracts and boolean simulate')
    kinds = [Terms.parse(i).kind for i in inputs]
    if not set(kinds) <= INPUT or len(set(kinds)) != len(kinds) or inputs and 'code' not in spec:
        raise ValueError('Specify each input capability once, with live code')
    windows = spec.get('worker_windows', [])
    if (not isinstance(windows, list) or len(windows) > 16 or windows and 'code' not in spec
            or len({worker_name(n).casefold() for n in windows}) != len(windows)):
        raise ValueError('Specify up to 16 distinct worker windows with live code')
    names = set()
    for src in sources:
        if not isinstance(src, dict):
            raise ValueError("Expected live source objects")
        name = src.get('name')
        if not isinstance(name, str) or not re.fullmatch('[a-zA-Z_]\\w{0,47}', name) or name in names:
            raise ValueError("Expected unique live source identifiers")
        names.add(name)
        if 'region' in src:
            box(src['region'])
        allowed = {'name', 'region', 'color_mode'}
        if 'window' in src:
            index(src['window'], 'window', 1)
            index(src.get('pid'), 'pid', 1)
            allowed.update(('window', 'pid'))
        else:
            index(src.get('monitor'), 'source monitor')
            allowed.update(('monitor', *CAPTURE_FIELDS))
        capture_options(src, 'original')
        if set(src) - allowed:
            raise ValueError("Unknown or conflicting live source fields")
    validate_views(spec.get('views', []), names, monitors=spec.get('monitors', ()))
    if 'code' in spec:
        if not python_enabled:
            raise ValueError("Live code requires the Python sandbox")
        validate_script(spec['code'], 1)
    elif not spec.get('views'):
        raise ValueError("Live tasks require views or code")
    return {'monitor', 'monitors', 'output', 'sources', 'views', 'code', 'fps', 'sync', 'inputs', 'simulate',
            'worker_windows'}


def validate_intents(intents):
    if not isinstance(intents, list) or len(intents) > 16:
        raise ValueError('Expected at most 16 input intents')
    for pair in intents:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('Expected an input operation and value')
        op, value = pair
        if op == 'window':
            valid = (isinstance(value, list) and len(value) == 3 and worker_name(value[0])
                     and type(value[2]) is bool)
            if valid and value[1] is not None:
                box(value[1], placement=True)
        elif op in ('set_keys', 'tap'):
            valid = (isinstance(value, list) and (op != 'tap' or value) and len(value) <= 8 and
                     all(isinstance(k, str) and k.isprintable() and 1 <= len(k) <= 40 for k in value))
        elif op == 'type':
            valid = isinstance(value, str) and 1 <= len(value) <= 32
        elif op in ('move', 'scroll'):
            valid = (isinstance(value, list) and len(value) == 2 and
                     all(type(n) is int and abs(n) <= 2400 for n in value))
        elif op in ('click', 'set_buttons'):
            buttons = [value] if op == 'click' else value
            valid = (isinstance(buttons, list) and len(buttons) <= 3 and
                     all(v in ('left', 'middle', 'right') for v in buttons))
        else:
            valid = False
        if not valid:
            raise ValueError('Invalid live input intent')
