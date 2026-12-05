"""Unit tests for GGUF metadata inspection without loading model weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gguf import GGUFWriter

from mgmoe.gguf_inspect import inspect_gguf


def test_inspect_gguf_reads_expert_and_non_expert_bytes(tmp_path: Path) -> None:
    gguf_file = tmp_path / "synthetic-26b.gguf"
    writer = GGUFWriter(str(gguf_file), "gemma4")
    writer.add_uint32("gemma4.attention.sliding_window", 1024)
    writer.add_uint32("gemma4.attention.head_count_kv", 8)
    writer.add_uint32("gemma4.attention.key_length", 256)

    # 1 MiB non-expert tensor + two 2 MiB routed expert tensors on layers 0 and 1.
    writer.add_tensor("token_embd.weight", np.zeros((256, 1024), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((512, 1024), dtype=np.float32))
    writer.add_tensor("blk.1.ffn_up_exps.weight", np.zeros((512, 1024), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    geom = inspect_gguf(gguf_file, model_key="26b")
    assert geom.estimated is False
    assert geom.is_moe is True
    assert geom.non_expert_mib == 1.0
    assert geom.expert_layer_mib[0] == 2.0
    assert geom.expert_layer_mib[1] == 2.0
    assert geom.sliding_window == 1024
