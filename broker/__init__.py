"""Bramhaand broker for Rubin/LSST observations and Roman light curves.

The application version is independent of the BinML research package and
the version of the model that scored a particular observation.
"""
from .config import BrokerConfig

__version__ = "2.43.3"
__all__ = ["BrokerConfig", "__version__"]
