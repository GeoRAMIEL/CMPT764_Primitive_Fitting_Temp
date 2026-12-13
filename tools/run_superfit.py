"""Run SuperFit's mesh_to_assembly.py with AlgorithmConfig overrides from a JSON file.

Usage: python tools/run_superfit.py <overrides.json> <mesh_to_assembly args...>

The repo sets its config inside main_shape_wise() via main_setting() and
set_config_ablation(); we wrap set_config_ablation so our overrides are applied last.
They therefore show up in the config.json SuperFit saves next to each result.
JSON keys are AlgorithmConfig fields; the key "preset" names a function in
superfit.utils.config (e.g. "high_cost_mode") applied before the field overrides.
DECOMPOSE_CONFIG is merged into the default dict instead of replacing it.
"""
import json
import sys

from superfit.utils import config as cfg

overrides = json.load(open(sys.argv.pop(1)))
_original_set_config_ablation = cfg.set_config_ablation


def set_config_ablation_with_overrides(ablation, fastmode=True):
    _original_set_config_ablation(ablation, fastmode=fastmode)
    fields = dict(overrides)
    if "preset" in fields:
        getattr(cfg, fields.pop("preset"))()
    if "DECOMPOSE_CONFIG" in fields:
        cfg.AlgorithmConfig.DECOMPOSE_CONFIG = {**cfg.AlgorithmConfig.DECOMPOSE_CONFIG,
                                                **fields.pop("DECOMPOSE_CONFIG")}
    for key, value in fields.items():
        if not hasattr(cfg.AlgorithmConfig, key):
            raise KeyError(f"Unknown AlgorithmConfig field: {key}")
        setattr(cfg.AlgorithmConfig, key, value)


cfg.set_config_ablation = set_config_ablation_with_overrides

import scripts.mesh_to_assembly as m2a  # noqa: E402  (calls cfg.set_config_ablation at run time)

m2a.cli_main()
