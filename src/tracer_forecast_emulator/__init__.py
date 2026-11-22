"""DESI tracer forecasts and the neural emulators trained on them.

The public entry points, importable from here:

    forecast(analysis, tracer, N_tracers, *, quantity=None, **cosmology)
        One Fisher forecast, computed exactly as the training labels are.
    predict(ckpt, inputs)
        A trained emulator's physical targets for a batch of inputs.
    emulator_box(ckpt)
        The input box a checkpoint was trained on.
    EmulatorExtrapolationWarning
        What `predict` warns with outside that box.

They live in `tracer_forecast_emulator.util` and are resolved on first use, so
importing the package does not pull in torch, jax or desilike.
"""

_PUBLIC = ("forecast", "predict", "emulator_box", "EmulatorExtrapolationWarning")

__all__ = list(_PUBLIC)


def __getattr__(name):
    if name in _PUBLIC:
        from tracer_forecast_emulator import util
        return getattr(util, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_PUBLIC))
