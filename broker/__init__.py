"""BinML Roman Microlensing Alert Broker & Live Observatory Dashboard.

A lightweight, low-cost (~$10-$20/mo AWS Lightsail us-east-1) live microlensing triage
broker powered by BinML (gap-aware checkpoint), designed for Roman's ~2-day photometry
turnaround and plug-compatible with ``kunalb541/Brahmaand``.
"""
from .config import BrokerConfig

__version__ = "1.5.0"
__all__ = ["BrokerConfig", "__version__"]
