"""Persist JSON training state and validate its identity and integrity."""
from .storage import checked, publish


class Checkpoint:
    def __init__(self, path, key):
        self.path = path
        self.key = key

    def load(self):
        return checked(self.path, self.key) if self.path.exists() else None

    def save(self, state):
        publish(self.path, self.key, state)
