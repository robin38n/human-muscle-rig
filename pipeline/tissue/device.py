import functools
import os

import warp as wp

wp.config.log_level = wp.LOG_WARNING


@functools.cache
def here():
    allowed = os.environ.get("PIPELINE_GPU") != "0"
    return wp.get_device("cuda:0" if allowed and wp.is_cuda_available() else "cpu")


def kernel(function):
    options = {"max_unroll": 1 if here().is_cuda else 5}
    return wp.kernel(function, enable_backward=False, module="unique", module_options=options)


def run(kernel, many, *given):
    if many:
        wp.launch(kernel, many, given, device=here(), block_dim=128)


def zeros(shape, kind):
    return wp.zeros(shape, dtype=kind, device=here())


def given(array, kind):
    return wp.array(array, dtype=kind, device=here())
