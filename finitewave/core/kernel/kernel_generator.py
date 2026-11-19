from abc import ABC, abstractmethod
import ast
import inspect
import textwrap

import numpy as np

from .model_kernel import ModelKernel
from .observer import ObserverSpec


class KernelGenerator(ABC):
    """Generate backend-neutral model-kernel source from a cardiac model."""

    @abstractmethod
    def generate(self, model):
        raise NotImplementedError

    def _new_spatial_kernel(self, model):
        array_names = list(model.state_vars)
        scalar_names = []
        for name in model.state_pars:
            if np.isscalar(getattr(model, name)):
                scalar_names.append(name)
            else:
                array_names.append(name)

        return self._new_kernel(
            model=model,
            name="ionic_kernel",
            common_args=("dt", "indexes", "rhs", "u"),
            array_names=array_names,
            scalar_names=scalar_names,
            observers=self._collect_observers(model),
            output_names=(
                "rhs",
                *(name for name in model.state_vars if name != "u"),
            ),
        )

    def _new_single_cell_kernel(self, model, history):
        common_args = ["stim_current", "dt", "u"]
        if history:
            common_args.append("u_history")

        return self._new_kernel(
            model=model,
            name="prepacing_kernel",
            common_args=common_args,
            array_names=(),
            scalar_names=(
                name for name in (*model.state_vars, *model.state_pars)
                if name != "u"
            ),
            observers=(),
            output_names=model.state_vars,
            parallel=False,
        )

    @staticmethod
    def _new_kernel(
        model,
        name,
        common_args,
        array_names,
        scalar_names,
        observers,
        output_names,
        parallel=True,
    ):
        step = model.ops.ionic_step
        return ModelKernel(
            name=name,
            ops=model.ops,
            step_name=step.__name__,
            step_source=textwrap.dedent(inspect.getsource(step)).strip(),
            step_args=inspect.signature(step).parameters,
            common_args=common_args,
            array_names=array_names,
            scalar_names=scalar_names,
            state_vars=model.state_vars,
            observers=observers,
            output_names=output_names,
            parallel=parallel,
        )

    @staticmethod
    def _collect_observers(model):
        result = []
        names = set()
        for observer in model.observers:
            name, expression, step_outputs, kernel_args = observer.generate(
                model.state_vars
            )
            if name in names:
                raise ValueError(f"Duplicate observer name '{name}'.")
            names.add(name)
            result.append(
                ObserverSpec(
                    name=name,
                    expression=expression,
                    step_outputs=sorted(step_outputs),
                    kernel_args=sorted(kernel_args),
                )
            )
        return tuple(result)

    @staticmethod
    def _collect_kernel_arguments(kernel):
        names = []
        for name in (
            *kernel.common_args,
            *kernel.array_names,
            *kernel.scalar_names,
            *kernel.observer_kernel_args,
        ):
            if name not in names:
                names.append(name)
        return names

    @staticmethod
    def _generate_step_arguments(kernel):
        array_names = set(kernel.array_names)
        array_names.add("u")
        return [
            f"{name}[index]" if name in array_names else name
            for name in kernel.step_args
        ]

    @staticmethod
    def _generate_observers(kernel):
        return "\n".join(
            observer.expression for observer in kernel.observers
        )

    @staticmethod
    def _generate_output(kernel):
        return f"return {', '.join(kernel.output_names)}"

    @staticmethod
    def _join_lines(lines):
        return "\n".join(lines)

    @staticmethod
    def _join_blocks(*blocks):
        return "\n\n".join(
            block for block in blocks if block and block.strip()
        )

    @staticmethod
    def _generate_result_names(kernel):
        names = ["rhs_value"]
        names.extend(
            f"{name}_new" for name in kernel.state_vars if name != "u"
        )
        for name in kernel.observer_step_outputs:
            if name not in names:
                names.append(name)
        return names

    @staticmethod
    def _extend_step_source(kernel):
        """Add values required by observers to ionic_step's return.
        
        Explanation:
        Because we now use inonic_step as a separate entity, we need to make sure that 
        the values required by observers are returned by ionic_step. 
        This method modifies the source code of ionic_step to include those values in its return statement.

        Important note: User must be aware that those values actually exist inside the step's body.
        """
        if not kernel.observer_step_outputs:
            return

        tree = ast.parse(kernel.step_source)
        function = tree.body[0]
        returns = [
            node for node in function.body if isinstance(node, ast.Return)
        ]
        if len(returns) != 1:
            raise ValueError(
                "ionic_step must contain exactly one top-level return statement."
            )

        return_node = returns[0]
        values = (
            list(return_node.value.elts)
            if isinstance(return_node.value, ast.Tuple)
            else [return_node.value]
        )
        returned_names = {
            value.id for value in values if isinstance(value, ast.Name)
        }
        for name in kernel.observer_step_outputs:
            if name not in returned_names:
                values.append(ast.Name(id=name, ctx=ast.Load()))

        return_node.value = ast.Tuple(elts=values, ctx=ast.Load())
        ast.fix_missing_locations(tree)
        kernel.step_source = ast.unparse(tree)
