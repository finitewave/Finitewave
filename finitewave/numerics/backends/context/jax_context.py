from finitewave.core.backend.context import BackendContext


class JAXContext(BackendContext):
    """JAX compilation and model-function bindings."""

    name = "jax"

    def model_namespace(self, ops):
        import jax
        import jax.numpy as jnp

        namespace = {
            "jax": jax,
            "log": jnp.log,
            "exp": jnp.exp,
            "sqrt": jnp.sqrt,
            "abs": jnp.abs,
            "tanh": jnp.tanh,
            "calc_where": jnp.where,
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
        import jax
        return jax.jit(
            function,
            static_argnames=kernel.scalar_names,
        )
