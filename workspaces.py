"""Named, native-only checkpoints. Launch restore and permission settings are separate."""

import json
import re

from PySide6.QtCore import QSettings

from desktop_control import checked_screens
from workspace_agents import definitions as worker_definitions


def definitions(tasks):
    items = []
    for task in tasks.values():
        spec = task.spec.copy()
        spec.pop('restore', None)
        if 'source_id' in spec and spec['source_id'] not in tasks:
            raise ValueError('Remove the callback with a missing source before saving')
        items.append(dict(id=task.id, spec=spec, visible=task.visible))
    return items


class WorkspaceStore:
    def __init__(self, settings, desktop):
        self.settings = settings
        self.desktop = desktop
        bridge = desktop.control_bridge
        self.prefix = f'workspaces/v1/{bridge.profile.value}/{bridge.python_mode or "off"}/'

    def names(self):
        return sorted((key[len(self.prefix):] for key in self.settings.allKeys() if key.startswith(self.prefix)),
                      key=str.casefold)

    def key(self, name):
        if not isinstance(name, str) or not re.fullmatch(r'[\w -]{1,60}', name) or not name.strip() == name:
            raise ValueError('Use 1–60 letters, digits, spaces, hyphens or underscores for the workspace name')
        return self.prefix + name

    def layout(self):
        checked_screens(self.desktop)
        return [[name, serial, *rect, scale] for _, name, serial, rect, scale in self.desktop.monitor_layout]

    @property
    def current(self):
        return self.desktop.control_bridge.workspace

    def _write(self, key, value):
        if value is None:
            self.settings.remove(key)
        else:
            self.settings.setValue(key, value)
        self.settings.sync()

    def save(self, name, brief, *, blank=False):
        key = self.key(name)
        replace = not blank and self.current and self.current['name'] == name
        if not replace and any(n.casefold() == name.casefold() for n in self.names()):
            raise ValueError('That workspace already exists. Choose a different name.')
        records = [] if blank else definitions(self.desktop.tasks.tasks)
        workers = [] if blank else [w.spec for w in self.desktop.control_bridge.workers.items.values()]
        data = dict(brief=brief, tasks=records, workers=workers, layout=self.layout() if records or workers else [])
        self.validate(data)
        previous = self.settings.value(key)
        self._write(key, json.dumps(data, allow_nan=False))
        if self.settings.status() != QSettings.Status.NoError:
            # QSettings retains the new value in memory even when sync fails.
            self._write(key, previous)
            raise OSError('Could not write workspace settings')
        if replace:
            self.desktop.control_bridge.workspace = dict(name=name, brief=brief)

    @staticmethod
    def validate(data):
        if (not isinstance(data, dict) or set(data) - {'workers'} != {'brief', 'tasks', 'layout'}
                or not isinstance(data['tasks'], list) or not isinstance(data['layout'], list)):
            raise ValueError('Invalid workspace configuration')
        data['workers'] = worker_definitions(data.get('workers', []))
        if not isinstance(data['brief'], str) or len(data['brief']) > 4000:
            raise ValueError('Use at most 4,000 characters for the design brief')
        seen = set()
        for item in data['tasks']:
            if (not isinstance(item, dict) or set(item) != {'id', 'visible', 'spec'}
                    or not isinstance(item['id'], str) or not re.fullmatch('[0-9a-f]{32}', item['id'])
                    or item['id'] in seen or type(item['visible']) is not bool
                    or not isinstance(item['spec'], dict) or 'restore' in item['spec']):
                raise ValueError('Invalid or duplicate workspace task')
            seen.add(item['id'])

    def read(self, name):
        raw = self.settings.value(self.key(name))
        if not isinstance(raw, str):
            raise ValueError('Workspace not found')
        data = json.loads(raw)
        self.validate(data)
        return data

    def stage(self, name):
        data = self.read(name)
        if (data['tasks'] or data['workers']) and data['layout'] != self.layout():
            raise ValueError('This workspace needs its original monitor layout')
        return dict(name=name, brief=data['brief']), self.desktop.tasks.stage_workspace(data['tasks']), data['workers']

    def activate(self, name, *, new_brief=None):
        if new_brief is not None:
            self.save(name, new_brief, blank=True)
        staged = None
        try:
            workspace, staged, workers = self.stage(name)
            self.desktop.control_bridge.activate_workspace(workspace, staged)
            self.desktop.control_bridge.workers.reset(workers)
            return staged
        except Exception:
            if new_brief is not None:
                self._write(self.key(name), None)
            if staged is not None:
                staged.close()
            raise
