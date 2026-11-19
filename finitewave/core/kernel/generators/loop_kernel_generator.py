import textwrap

from ..kernel_generator import KernelGenerator


class LoopKernelGenerator(KernelGenerator):
    """Generate a model kernel with an explicit loop over tissue indexes."""

    def generate(self, model):
        kernel = self._new_spatial_kernel(model)
        kernel_args = self._collect_kernel_arguments(kernel)
        step_args = self._generate_step_arguments(kernel)
        result_names = self._generate_result_names(kernel)

        step_call = (
            f"{', '.join(result_names)} = "
            f"{kernel.step_name}({', '.join(step_args)})"
        )
        updates = self._generate_state_updates(kernel)
        observers = self._generate_observers(kernel)
        loop_body = self._join_blocks(step_call, updates, observers)
        loop = (
            "for position in kernel_range(len(indexes)):\n"
            "    index = indexes[position]\n"
            f"{textwrap.indent(loop_body, '    ')}"
        )
        body = self._join_blocks(loop, self._generate_output(kernel))
        kernel.source = (
            f"def {kernel.name}({', '.join(kernel_args)}):\n"
            f"{textwrap.indent(body, '    ')}"
        )
        kernel.argument_names = tuple(
            name for name in kernel_args if name not in kernel.common_args
        )
        self._extend_step_source(kernel)
        return kernel

    def _generate_state_updates(self, kernel):
        lines = ["rhs[index] = rhs_value"]
        lines.extend(
            f"{name}[index] = {name}_new"
            for name in kernel.state_vars
            if name != "u"
        )
        return self._join_lines(lines)
