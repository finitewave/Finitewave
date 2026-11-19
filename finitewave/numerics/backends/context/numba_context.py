from finitewave.core.backend.context import BackendContext


class NumbaContext(BackendContext):
    """Numba compilation and model-function bindings."""

    name = "numba"

    def model_namespace(self, ops):
        from numba import njit, prange
        import numpy as np

        def calc_where(condition, x, y):
            return x if condition else y

        namespace = {
            "njit": njit,
            "prange": prange,
            "np": np,
            "log": np.log,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "abs": np.abs,
            "tanh": np.tanh,
            "calc_where": njit(cache=True)(calc_where),
        }
        functions = self.bind_model_functions(
            ops,
            namespace,
            exclude=("calc_where",),
        )
        compiled = {
            name: njit(cache=True)(function)
            for name, function in functions.items()
        }
        for function in functions.values():
            function.__globals__.update(compiled)

        return {**namespace, **compiled}

    def compile_step(self, function, *, kernel):
        from numba import njit
        return njit(fastmath=True)(function)

    def compile_kernel(self, function, *, kernel):
        from numba import njit
        return njit(parallel=kernel.parallel, fastmath=True)(function)

    def kernel_namespace(self, kernel):
        return {
            **self.model_namespace(kernel.ops),
            # Preserve the sequential loop semantics of the previous Numba
            # generator.  A future context option can select numba.prange (must be checked first)
            "kernel_range": range,
        }
