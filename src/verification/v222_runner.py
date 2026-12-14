"""Verification protocol fixed before candidate generation."""
from .official_runner_v164 import OfficialRunner

HOLDOUT = 222731


class Runner(OfficialRunner):
    def arguments(self, task, salt):
        if salt == 'v222-holdout':
            args = super().arguments(task, '')
            if '--seed' not in self.help[task]:
                raise ValueError(f'{task} has no independent seed option')
            return [*args, '--seed', str(HOLDOUT)]
        return super().arguments(task, salt)
