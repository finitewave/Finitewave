from types import SimpleNamespace

import numpy as np

from finitewave.core.kernel import (
    LoopKernelGenerator,
    VectorizedKernelGenerator,
)
from finitewave.numerics.backends.context import NumbaContext
from finitewave.simulation.model import AlievPanfilov
from finitewave.simulation import CardiacSimulation


def calc_inner(value):
    return backend_exp(value) #?


def calc_outer(value):
    return calc_inner(value) + 1


def test_model_function_binding_does_not_mutate_original_globals():
    ops = SimpleNamespace(
        calc_inner=calc_inner,
        calc_outer=calc_outer,
    )

    bound = NumbaContext().bind_model_functions(
        ops,
        {"backend_exp": np.exp},
    )

    assert "backend_exp" not in calc_inner.__globals__
    assert bound["calc_outer"](0.0) == 2.0


def test_loop_kernel_can_be_inspected_before_compilation():
    kernel = LoopKernelGenerator().generate(AlievPanfilov())

    assert "for position in kernel_range(len(indexes))" in kernel.source
    assert "@njit" not in kernel.source
    assert "@njit" not in kernel.step_source
    assert not kernel.is_built
    assert not kernel.is_compiled


def test_vectorized_kernel_has_no_explicit_spatial_loop():
    kernel = VectorizedKernelGenerator().generate(AlievPanfilov())

    assert "for i in range(len(indexes))" not in kernel.source
    assert "@jax.jit" not in kernel.source
    assert not kernel.is_compiled


def test_replacing_source_invalidates_executable_forms():
    kernel = LoopKernelGenerator().generate(AlievPanfilov())
    kernel.python_function = lambda: None
    kernel.compiled_function = lambda: None

    kernel.replace_source(kernel.source + "\n")

    assert kernel.python_function is None
    assert kernel.compiled_function is None


def test_replacing_step_source_invalidates_step_and_kernel_forms():
    kernel = LoopKernelGenerator().generate(AlievPanfilov())
    kernel.python_step = lambda: None
    kernel.compiled_step = lambda: None
    kernel.python_function = lambda: None
    kernel.compiled_function = lambda: None

    kernel.replace_step_source(kernel.step_source + "\n")

    assert kernel.python_step is None
    assert kernel.compiled_step is None
    assert kernel.python_function is None
    assert kernel.compiled_function is None


def test_simulation_builds_kernel_before_initialization():
    simulation = CardiacSimulation(dt=0.01, t_max=0.02)
    simulation.cardiac_model = AlievPanfilov()

    kernel = simulation.build_model_kernel()

    assert simulation.cardiac_model.kernel is kernel
    assert "def ionic_kernel" in kernel.source
    assert not kernel.is_compiled
