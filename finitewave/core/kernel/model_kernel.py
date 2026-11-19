class ModelKernel:
    """Generated model kernel and all of its executable forms.

    A generator fills the backend-neutral source and argument metadata.  A
    backend context then fills the Python and compiled function attributes.
    """

    def __init__(
        self,
        name,
        ops,
        step_name,
        step_source,
        step_args,
        common_args,
        array_names,
        scalar_names,
        state_vars,
        observers,
        output_names,
        parallel=True,
    ):
        self.name = name
        self.ops = ops
        self.step_name = step_name
        self.step_source = step_source
        self.step_args = tuple(step_args)
        self.common_args = tuple(common_args)
        self.array_names = tuple(array_names)
        self.scalar_names = tuple(scalar_names)
        self.state_vars = tuple(state_vars)
        self.observers = tuple(observers)
        self.output_names = tuple(output_names)
        self.parallel = parallel

        self.source = None
        self.argument_names = ()
        self.python_step = None
        self.compiled_step = None
        self.python_function = None
        self.compiled_function = None

    @property
    def function(self):
        if self.compiled_function is not None:
            return self.compiled_function
        if self.python_function is not None:
            return self.python_function
        raise RuntimeError("Model kernel has not been built.")

    @property
    def is_built(self):
        return self.python_function is not None

    @property
    def is_compiled(self):
        return self.compiled_function is not None

    @property
    def observer_step_outputs(self):
        names = []
        for observer in self.observers:
            for name in observer.step_outputs:
                if name not in names:
                    names.append(name)
        return tuple(names)

    @property
    def observer_kernel_args(self):
        names = []
        for observer in self.observers:
            for name in observer.kernel_args:
                if name not in names:
                    names.append(name)
        return tuple(names)

    def replace_source(self, source):
        """Replace outer-kernel source and invalidate its executable forms."""
        self.source = source
        self.python_function = None
        self.compiled_function = None

    def replace_step_source(self, source):
        """Replace ionic-step source and invalidate all executable forms."""
        self.step_source = source
        self.python_step = None
        self.compiled_step = None
        self.python_function = None
        self.compiled_function = None
