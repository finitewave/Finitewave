from finitewave.core.backend.context import BackendContext


class MLXContext(BackendContext):
    """MLX compilation and model-function bindings."""

    name = "mlx"

    def model_namespace(self, ops):
        import mlx.core as mx

        namespace = {
            "mx": mx,
            "log": mx.log,
            "exp": mx.exp,
            "sqrt": mx.sqrt,
            "abs": mx.abs,
            "tanh": mx.tanh,
            "calc_where": mx.where,
        }
        functions = self.bind_model_functions(
            ops,
            namespace,
            exclude=("calc_where",),
        )
        return {**namespace, **functions}

    def kernel_namespace(self, kernel):
        return {
            **self.model_namespace(kernel.ops),
            "kernel_range": range,
        }

    def compile_kernel(self, function, *, kernel):
        import mlx.core as mx
        return mx.compile(function)
