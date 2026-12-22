"""Compatibility entry point for training DV-CERNet."""
from train_dv_cernet import make_config, parse_args, run


if __name__ == "__main__":
    run(make_config(parse_args()))
