from abc import ABC, abstractmethod
from types import FunctionType


class BackendContext(ABC):

    # Namespace examples:
    # Numba: 
    # { 
    # "kernel_range": numba.prange,
    # "exp": numpy.exp,
    # "log": numpy.log,
    # "sqrt": numpy.sqrt,
    # "calc_rhs": compiled_calc_rhs,
    # ...
    # }
    # Jax (mlx is the same):
    # { 
    # "kernel_range": range,
    # "exp": jax.numpy.exp,
    # "log": jax.numpy.log,
    # "sqrt": jax.numpy.sqrt,
    # "calc_where": jax.numpy.where,
    # "calc_rhs": jax_calc_rhs,
    # ...
    # }

    name = ""

    def build(self, kernel):
        """
        Build Python functions from step_source and kernel source.
        """
        namespace = self.kernel_namespace(kernel)

        kernel.python_step = self._build_function(
            name=kernel.step_name,
            source=kernel.step_source,
            namespace=namespace,
        )

        kernel.compiled_step = self.compile_step(
            kernel.python_step,
            kernel=kernel,
        )

        kernel_namespace = dict(namespace)
        kernel_namespace[kernel.step_name] = kernel.compiled_step

        kernel.python_function = self._build_function(
            name=kernel.name,
            source=kernel.source,
            namespace=kernel_namespace,
        )

        return kernel.python_function

    def compile(self, kernel):
        """
        Compile the complete model kernel.
        """
        if kernel.python_function is None:
            self.build(kernel)

        kernel.compiled_function = self.compile_kernel(
            kernel.python_function,
            kernel=kernel,
        )

        return kernel.compiled_function

    @staticmethod
    def _build_function(name, source, namespace):
        local_namespace = {}

        exec(
            source,
            namespace,
            local_namespace,
        )

        return local_namespace[name]

    def bind_model_functions(
        self,
        ops,
        namespace,
        prefix="calc_",
        exclude=(),
    ):
        """Clone model operations into this backend's namespace.

        Cloning prevents Numba, JAX, and MLX bindings from modifying the
        shared globals of the original model module.
        """
        excluded = set(exclude)
        functions = {
            name: getattr(ops, name)
            for name in dir(ops)
            if name.startswith(prefix)
            and name not in excluded
            and callable(getattr(ops, name))
        }
        bound = {
            name: self._clone_function(function, namespace)
            for name, function in functions.items()
        }
        for function in bound.values():
            function.__globals__.update(bound)
        return bound

    @staticmethod
    def _clone_function(function, namespace):
        function_globals = {
            **function.__globals__,
            **namespace,
        }
        clone = FunctionType(
            function.__code__,
            function_globals,
            name=function.__name__,
            argdefs=function.__defaults__,
            closure=function.__closure__,
        )
        clone.__kwdefaults__ = function.__kwdefaults__
        clone.__annotations__ = dict(function.__annotations__)
        clone.__dict__.update(function.__dict__)
        clone.__doc__ = function.__doc__
        clone.__module__ = function.__module__
        clone.__qualname__ = function.__qualname__
        return clone

    @abstractmethod
    def kernel_namespace(self, kernel):
        """
        Globals used by generated step and kernel functions.
        """
        raise NotImplementedError

    def compile_step(self, function, *, kernel):
        """
        Compile the cell-level ionic step.

        Default implementation leaves it as a Python function.
        """
        return function

    @abstractmethod
    def compile_kernel(self, function, *, kernel):
        """
        Compile the complete model kernel.
        """
        raise NotImplementedError

    def synchronize(self, *values):
        return values
