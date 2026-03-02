import os
import pickle

import numpy as np


class K8sVolumeStore(object):
    """Filesystem-backed artifact access (maps to mounted volume storage)."""

    def exists(self, path):
        return os.path.exists(path)

    def load_npy(self, path):
        return np.load(path)

    def save_npy(self, path, payload):
        np.save(path, payload)

    def load_pickle(self, path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def save_pickle(self, path, payload, protocol=2):
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=protocol)


class MongoMetadataStore(object):
    """In-memory metadata store placeholder for MongoDB-backed metadata APIs."""

    def __init__(self):
        self._records = {}

    def upsert(self, key, value):
        self._records[key] = value

    def get(self, key, default=None):
        return self._records.get(key, default)


class KafkaEventBus(object):
    """In-memory event bus placeholder for Kafka-backed integration events."""

    def __init__(self):
        self._events = []

    def publish(self, topic, payload):
        self._events.append((topic, payload))

    def events(self):
        return list(self._events)

