"""Export exact sequence-window predictions for a frozen TURN evaluation split."""
import gzip
import hashlib
import json
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import torch

from ss_prediction.data.turn_sidecar import sequence_sha256
from ss_prediction.models.turn_multitask import IGNORE_INDEX, TURN_TYPE_NAMES


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TurnWindowExport:
    def __init__(self, destination, config, dataset, checkpoint, *, training_seed):
        self.destination = Path(destination)
        if self.destination.exists():
            raise FileExistsError(self.destination)
        self.temporary = tempfile.TemporaryDirectory(dir=self.destination.parent)
        self.stage = Path(self.temporary.name) / "release"
        self.stage.mkdir()
        self.config = config
        self.dataset = dataset
        self.checkpoint = Path(checkpoint)
        self.training_seed = training_seed
        self.weights = config["turn_task"]["loss_weights"]
        if not self.weights.get("presence") or dataset.frozen_family_by_row is None:
            raise ValueError("TURN export requires a supervised presence head and frozen CATH superfamilies")
        self.modern = list(TURN_TYPE_NAMES) if self.weights.get("subtype") else []
        self.classic = list(config["turn_task"].get("classic_subtype_names", [])) if self.weights.get("classic_subtype") else []
        self.seen = set()
        self.ids = set()
        self.windows = 0
        self.scored = 0
        self.stack = ExitStack()
        self.streams = {key: self.stack.enter_context(gzip.open(self.stage / (key + ".jsonl.gz"), "wt", encoding="utf-8"))
                        for key in ("truth", "predictions", "mask", "family")}

    def _write(self, stream, row):
        self.streams[stream].write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def add(self, batch, outputs):
        size = len(batch["sequences"])
        scores = outputs["turn_presence_logits"].detach().float().softmax(-1).cpu()
        expected = batch["turn_presence_labels"].shape
        if scores.shape != (*expected, 2) or expected[0] != size:
            raise ValueError("presence output/window dimension mismatch")
        heads = []
        for labels, logits, target, truth_key, prob_key in (
            (self.modern, "turn_type_logits", "turn_type_labels", "type18_or_other", "type_probabilities"),
            (self.classic, "turn_classic_type_logits", "turn_classic_type_labels", "classic_type", "classic_type_probabilities"),
        ):
            if labels:
                probs = outputs[logits].detach().float().softmax(-1).cpu()
                if probs.shape != (*expected, len(labels)) or batch[target].shape != expected:
                    raise ValueError(f"subtype output/window dimension mismatch: {logits}")
                heads.append((labels, probs, batch[target], truth_key, prob_key))
        for n, seq in enumerate(batch["sequences"]):
            pid, idx = str(batch["protein_ids"][n]), int(batch["dataset_indices"][n])
            family = str(batch["family_keys"][n])
            if pid in self.ids or idx in self.seen or family != self.dataset.frozen_family_by_row[idx]:
                raise ValueError(f"duplicate or mismatched frozen evaluation member: {pid}")
            self.seen.add(idx)
            self.ids.add(pid)
            self._write("family", {"sequence_id":pid, "family_id":family})
            sh = sequence_sha256(seq)
            for i in range(max(0, len(seq) - 3)):
                key = {"sequence_id":pid, "sequence_sha256":sh, "window_id":f"{pid}:{sh}:{i}"}
                label = int(batch["turn_presence_labels"][n, i])
                truth = dict(key, window_start_index0=i, label_primary_7A={0:"non_turn", 1:"positive", IGNORE_INDEX:"unknown"}[label])
                prediction = dict(key, start_index0=i, p_turn=float(scores[n, i, 1]))
                for names, probs, targets, truth_key, prob_key in heads:
                    code = int(targets[n, i])
                    if code != IGNORE_INDEX and (label != 1 or not 0 <= code < len(names)):
                        raise ValueError(f"invalid conditional subtype for {pid} at {i}")
                    truth[truth_key] = None if code == IGNORE_INDEX else names[code]
                    prediction[prob_key] = dict(zip(names, probs[n, i].tolist()))
                self._write("truth", truth)
                self._write("predictions", prediction)
                self._write("mask", {"window_id":key["window_id"], "include":label != IGNORE_INDEX})
                self.scored += int(label != IGNORE_INDEX)
                self.windows += 1

    def finalize(self):
        self.stack.close()
        if self.seen != set(self.dataset.indices) or not self.seen:
            raise ValueError("incomplete TURN prediction coverage")
        binding = self.config["data"]["split_manifest"]
        split_path = self.dataset.data_dir / binding["path"]
        if digest_file(split_path) != binding["sha256"]:
            raise ValueError("split manifest changed during evaluation")
        target_path = Path(self.config["turn_task"]["sidecar_path"])
        if not target_path.is_absolute():
            target_path = Path(__file__).resolve().parents[2] / target_path
        inputs = {str(f.resolve()):digest_file(f) for f in (self.checkpoint, split_path, target_path, Path(__file__))}
        if inputs[str(target_path.resolve())] != json.loads(split_path.read_text())["sidecar_manifest_sha256"]:
            raise ValueError("TURN sidecar is not the frozen split's target release")
        split_manifest = json.loads(split_path.read_text())
        binding = dict(training_seed=self.training_seed, checkpoint_sha256=inputs[str(self.checkpoint.resolve())], track=split_manifest["track"],
                       assignment_sha256=split_manifest["assignment_sha256"], dataset_sha256=split_manifest["dataset_sha256"])
        outputs = {str(self.destination / f.name):digest_file(f) for f in self.stage.iterdir()}
        receipt = dict(generated_at=datetime.now(timezone.utc).isoformat(), split=self.dataset.split, model_binding=binding,
                       proteins=len(self.seen), windows=self.windows, binary_scorable=self.scored, inputs=inputs,
                       outputs=outputs, config_sha256=hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest(),
                       presence_score="softmax positive class", classic_names=self.classic, modern_names=self.modern)
        (self.stage / "receipt.json").write_text(json.dumps(receipt, indent=2))
        self.stage.rename(self.destination)
        self.temporary.cleanup()
        return str(self.destination / "receipt.json")
