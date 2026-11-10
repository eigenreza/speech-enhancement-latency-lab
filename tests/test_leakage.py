"""Leakage rules: speakers and noise sources never cross between training and testing."""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "prepared" / "manifests"
SPLITS = json.loads((ROOT / "config" / "splits.json").read_text())
NOISE = json.loads((ROOT / "config" / "noise.json").read_text())


def test_configured_speakers_are_disjoint():
    train = set(SPLITS["train_speakers"]) - set(SPLITS["dev_speakers"])
    dev, test = set(SPLITS["dev_speakers"]), set(SPLITS["test_speakers"])
    assert set(SPLITS["dev_speakers"]) <= set(SPLITS["train_speakers"])
    assert not (train & dev) and not (train & test) and not (dev & test)


def test_sweep_noise_never_used_in_training():
    env = NOISE["demand_environment_of_valentini_noise"]
    trained = {env[n] for n in NOISE["valentini_train_noises"] if n in env}
    assert not trained & set(NOISE["sweep_candidate_environments"])


def test_valentini_train_and_test_noise_types_are_disjoint():
    assert not set(NOISE["valentini_train_noises"]) & set(NOISE["valentini_test_noises"])


@pytest.mark.skipif(not MANIFESTS.exists(), reason="data not prepared")
def test_prepared_splits_respect_the_rules():
    rows = {s: list(csv.DictReader((MANIFESTS / f"{s}.csv").open(encoding="utf-8"))) for s in ("train", "dev", "test")}
    speakers = {s: {r["speaker"] for r in rs} for s, rs in rows.items()}
    assert not speakers["train"] & speakers["dev"]
    assert not speakers["train"] & speakers["test"]
    assert not speakers["dev"] & speakers["test"]
    assert speakers["dev"] == set(SPLITS["dev_speakers"])
    assert speakers["test"] == set(SPLITS["test_speakers"])
    ids = [r["id"] for rs in rows.values() for r in rs]
    assert len(ids) == len(set(ids))
    train_noise = {r["noise"] for r in rows["train"] + rows["dev"]}
    test_noise = {r["noise"] for r in rows["test"]}
    assert train_noise == set(NOISE["valentini_train_noises"])
    assert test_noise == set(NOISE["valentini_test_noises"])
