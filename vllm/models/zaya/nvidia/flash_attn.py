# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm._xpu_ops import xpu_ops

flash_attn = xpu_ops.flash_attn_varlen_func
