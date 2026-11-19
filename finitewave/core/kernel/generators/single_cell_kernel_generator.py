import textwrap

from ..kernel_generator import KernelGenerator


class SingleCellKernelGenerator(KernelGenerator):
    """Generate a sequential pacing kernel for one cardiac cell."""

    def __init__(self, history=False):
        self.history = history

    def generate(self, model):
        kernel = self._new_single_cell_kernel(model, self.history)
        kernel_args = self._collect_kernel_arguments(kernel)
        result_names = self._generate_result_names(kernel)
        lines = [
            "for index in range(1, len(stim_current)):",
            "    u = u + dt * stim_current[index - 1]",
            (
                f"    {', '.join(result_names)} = "
                f"{kernel.step_name}({', '.join(kernel.step_args)})"
            ),
        ]
        lines.extend(
            f"    {name} = {name}_new"
            for name in kernel.state_vars
            if name != "u"
        )
        lines.append("    u = u + dt * rhs_value")
        if self.history:
            lines.append("    u_history[index] = u")

        output = ", ".join(kernel.output_names)
        if len(kernel.output_names) == 1:
            output += ","
        lines.append(f"return {output}")

        kernel.source = (
            f"def {kernel.name}({', '.join(kernel_args)}):\n"
            f"{textwrap.indent(chr(10).join(lines), '    ')}"
        )
        kernel.argument_names = tuple(
            name for name in kernel_args if name not in kernel.common_args
        )
        return kernel
