"""Configuration helpers (YAML -> nested attribute dict)."""
import copy
import hashlib
import json
import os

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
DEFAULT_CFG = os.path.join(ROOT, "configs", "default.yaml")


class Cfg(dict):
    """dict with attribute access (cfg.embed.delta)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def load_config(path=None, overrides=None):
    """Load YAML config; `overrides` is a dict like {"embed.delta": 32}."""
    with open(path or DEFAULT_CFG, "r", encoding="utf-8") as f:
        cfg = _wrap(yaml.safe_load(f))
    return with_overrides(cfg, overrides or {})


def with_overrides(cfg, overrides):
    cfg = _wrap(copy.deepcopy(dict(cfg)))
    for key, val in overrides.items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError("unknown config key: %s" % key)
        node[parts[-1]] = val
    return cfg


def cfg_hash(cfg, n=10):
    """Short stable hash of a config (used to name cache files)."""
    s = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:n]


POST_HOC = ("decision", "integrity.min_cluster", "integrity.k_sigma", "integrity.t_abs", "register.consensus_min")


def core_hash(cfg, n=10):
    """Hash of the configuration without the parameters of the decision stage.  The decision
    thresholds are re-applied to the stored scores when the tables are built.  The two test
    parameters of the integrity code are evaluated on a grid in E7; the tamper columns stored
    by E1, E2, E6 and E6b use the values configured at run time.  After a change of
    integrity.k_sigma or integrity.t_abs these experiments stop and ask to be run again
    (E1, E2, E6 with --fresh; E6b with --reverify, which keeps the regenerated images), see
    experiments/common.py: begin()."""
    c = copy.deepcopy(json.loads(json.dumps(cfg, default=str)))
    for key in POST_HOC:
        node, parts = c, key.split(".")
        for part in parts[:-1]:
            node = node.get(part, {})
        node.pop(parts[-1], None)
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:n]
