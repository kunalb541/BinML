"""Pluggable photometry ingestors (RMDC26 replay, 6-class bulge replay, RAPID Kafka, MAST S3)."""
from .base import BaseIngestor, TelemetryChunk
from .rmdc26_replay import BulgeReplayIngestor
from .roman_live import MastS3ParquetIngestor, RapidKafkaIngestor

__all__ = [
    "BaseIngestor",
    "TelemetryChunk",
    "BulgeReplayIngestor",
    "RapidKafkaIngestor",
    "MastS3ParquetIngestor",
]
