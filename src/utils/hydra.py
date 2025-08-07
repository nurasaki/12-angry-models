from omegaconf import OmegaConf
from termcolor import cprint

def print_config(cfg, color=None):
    """
    Print the configuration tree
    :param cfg: configuration file
    :return: None
    """
    sep = 80
    print("="*sep)
    cprint("Hydra configuration:", color=color)
    print("="*sep)
    cprint(OmegaConf.to_yaml(cfg, resolve=False), color=color)
    print("="*sep)
