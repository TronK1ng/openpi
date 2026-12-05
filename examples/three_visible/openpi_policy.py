"""Load the trained OpenPI policy with the same configuration as training."""

from pathlib import Path


def make_policy(options):
    from train_openpi import build_config, create_policy, read_run_inputs

    training_config = options.get("training_config")
    if not isinstance(training_config, str) or not training_config:
        raise ValueError("OpenPI policy options require a training_config JSON path")
    inputs = read_run_inputs(Path(training_config))
    return create_policy(inputs, build_config(inputs))
