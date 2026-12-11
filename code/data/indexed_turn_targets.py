"""Read pre-encoded TURN targets one protein at a time from a frozen release."""
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

from ss_prediction.data.turn_sidecar import (
    DSSP8ResidueSidecar, SS8_LABELS, TURN_TYPE_NAMES, TurnWindowSidecar, sequence_sha256,
)
from ss_prediction.models.turn_multitask import GEOMETRY_SCHEMA_VERSION, IGNORE_INDEX


class IndexedTargets:
    def __init__(self, manifest, task, classic_names):
        config = json.loads(Path(manifest).read_text())
        if (config["format"] != "turn_target_arrays_v1"
                or config["modern_names"] != list(TURN_TYPE_NAMES)
                or config["dssp8_names"] != list(SS8_LABELS)
                or config["geometry_version"] != GEOMETRY_SCHEMA_VERSION):
            raise ValueError("incompatible TURN target array schema")
        if classic_names and list(classic_names) != config["classic_names"]:
            raise ValueError("classic subtype vocabulary differs from frozen targets")
        self.with_classic = bool(classic_names)
        self.task = task
        self.path = (Path(manifest).resolve().parent / config["database"]).resolve()
        digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != config["database_sha256"]:
            raise ValueError("indexed TURN target database hash mismatch")
        self.connection = None
        self.pid = None

    def __getstate__(self):
        return dict(self.__dict__, connection=None, pid=None)

    def materialize(self, protein_id, sequence):
        if os.getpid() != self.pid:
            if self.connection is not None:
                self.connection.close()
            self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)
            self.pid = os.getpid()
        column = {"turn": "turn_targets", "dssp8": "dssp8_targets"}[self.task]
        row = self.connection.execute(
            f"SELECT sequence_sha256, {column} FROM targets WHERE protein_id = ?", (str(protein_id),)
        ).fetchone()
        if row is None:
            raise KeyError(f"no indexed targets for {protein_id}")
        if row[0] != sequence_sha256(sequence):
            raise ValueError(f"indexed target sequence mismatch for {protein_id}")
        with np.load(io.BytesIO(row[1]), allow_pickle=False) as arrays:
            targets = {key: arrays[key] for key in arrays.files}
        if self.task == "turn" and not self.with_classic:
            targets["turn_classic_type_labels"].fill(IGNORE_INDEX)
        return targets


def open_target_sidecar(path, task, classic_names=None, allow_missing=False):
    if path is None:
        return None
    if str(path).endswith(".targets.json"):
        if allow_missing:
            raise ValueError("frozen indexed targets require exact protein coverage")
        return IndexedTargets(path, task, classic_names)
    if task == "turn":
        return TurnWindowSidecar(path, classic_subtype_names=classic_names, allow_missing_ids=allow_missing)
    return DSSP8ResidueSidecar(path, allow_missing_ids=allow_missing)
