import textwrap

from ..kernel_generator import KernelGenerator


class VectorizedKernelGenerator(KernelGenerator):
    """Generate a model kernel using whole-array operations."""

    def generate(self, model):
        kernel = self._new_spatial_kernel(model)
        kernel_args = self._collect_kernel_arguments(kernel)
        result_names = self._generate_result_names(kernel)
        step_call = (
            f"{', '.join(result_names)} = "
            f"{kernel.step_name}({', '.join(kernel.step_args)})"
        )
        values = ["rhs_value"]
        values.extend(
            f"{name}_new" for name in kernel.state_vars if name != "u"
        )
        body = self._join_blocks(
            step_call,
            self._generate_observers(kernel),
            f"return {', '.join(values)}",
        )
        kernel.source = (
            f"def {kernel.name}({', '.join(kernel_args)}):\n"
            f"{textwrap.indent(body, '    ')}"
        )
        kernel.argument_names = tuple(
            name for name in kernel_args if name not in kernel.common_args
        )
        self._extend_step_source(kernel)
        return kernel
