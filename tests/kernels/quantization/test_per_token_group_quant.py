# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch


from vllm_metax.platform import MacaPlatform

pytestmark = pytest.mark.requires_maca


# Adapted from vLLM v0.33.0 tests/kernels/quantization/test_per_token_group_quant.py.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("rows", "width"), [(0, 128), (1, 128), (7, 384), (33, 512)])
@pytest.mark.parametrize("group_size", [64, 128])
def test_native_int8_group_quant_tail_and_zero_groups(
    device, dtype, rows, width, group_size
):
    MacaPlatform.import_kernels()
    torch.manual_seed(42)
    x = torch.randn(rows, width, device=device, dtype=dtype) * 8
    x[:, :group_size] = 0
    groups = x.float().unflatten(-1, (-1, group_size))
    eps = 1e-10
    expected_scales = groups.abs().amax(-1).clamp_min(eps) / 127
    scaled = groups / expected_scales.unsqueeze(-1)
    expected_codes = scaled.round().clamp(-128, 127).to(torch.int8).flatten(1)
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty_like(expected_scales)

    torch.ops._C.per_token_group_quant_int8(
        x, codes, scales, group_size, eps, -128.0, 127.0
    )

    torch.testing.assert_close(scales, expected_scales, atol=0, rtol=1e-6)
    torch.testing.assert_close(codes, expected_codes, atol=1, rtol=0)
    assert (codes[:, :group_size] == 0).all()


# Regression test for the DeepSeek/GLM DSA int8 indexer path.  The Indexer
# forward has q shaped [num_tokens, n_head, head_dim]; mcoplib's
# per_token_group_quant_8bit requires the output scale to be 2D, so callers
# must flatten to [num_tokens*n_head, head_dim] before quantizing and restore
# the head dimension afterwards.  Passing the 3D tensor directly produces a 3D
# scale and fails the native op's `output_s.dim() == 2` check.
@pytest.mark.parametrize("seq", [1, 7])
@pytest.mark.parametrize("n_head", [32])
@pytest.mark.parametrize("head_dim", [128])
def test_int8_indexer_query_needs_2d_flatten(device, seq, n_head, head_dim):
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_group_quant_int8,
    )

    MacaPlatform.import_kernels()
    torch.manual_seed(42)

    q = torch.randn(seq, n_head, head_dim, device=device, dtype=torch.bfloat16)

    # BEFORE the fix this called per_token_group_quant_int8(q.contiguous(), 128)
    # and crashed with a 3D output_s.  The correct call follows the fp8 path /
    # upstream vLLM: flatten, quantize, restore.
    q_flat = q.reshape(-1, head_dim)
    q_input, q_scale = per_token_group_quant_int8(q_flat.contiguous(), head_dim)
    q_input = q_input.view(seq, n_head, head_dim)
    q_scale = q_scale.reshape(seq, n_head)

    assert q_input.shape == (seq, n_head, head_dim)
    assert q_scale.shape == (seq, n_head)
    assert q_input.dtype == torch.int8
    assert q_scale.dtype == torch.float32
