"""Checkpoint loading shared by the scripts."""

import pathlib

import flax


def load_base_params(path):
    """Parameters of the NNBF base state from a checkpoint, plain or projected (params under 'base')."""
    params = flax.serialization.msgpack_restore(pathlib.Path(path).read_bytes())["params"]
    return params["base"] if "base" in params else params
