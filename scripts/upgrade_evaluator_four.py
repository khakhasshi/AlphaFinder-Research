"""Group slot accounting from the historical scheduler, isolated for testing."""

from pathlib import Path


class GroupSlots:
    def __init__(self, limit=4):
        self.limit = limit
        self.active = set()

    def prune(self):
        self.active = {
            g for g in self.active if not Path(g).with_name("result.json").exists()
        }

    def admit(self, group):
        self.prune()
        if group in self.active:
            return True
        if len(self.active) >= self.limit:
            return False
        self.active.add(group)
        return True
