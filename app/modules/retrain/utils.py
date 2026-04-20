"""
Utility functions for the retrain module.

Provides helpers for CSV compression/decompression and other retrain operations.
"""

import logging
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["unzip_csv", "zip_csv"]


def unzip_csv(csv_path: Path) -> None:
    """
    Decompress CSV from zip archive if it exists.

    If <name>.zip exists alongside the expected CSV path, extract <name>.csv
    from the archive to the CSV location. If the CSV already exists, this is a no-op.

    Args:
        csv_path: Expected path to the CSV file (e.g., train.csv)

    Raises:
        zipfile.BadZipFile: If the zip archive is corrupted.
        FileNotFoundError: If the zip exists but doesn't contain the expected CSV.
    """
    zip_path = csv_path.with_suffix(".zip")

    # If zip doesn't exist or CSV already exists, nothing to do
    if not zip_path.exists() or csv_path.exists():
        return

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Extract the CSV file with the same name
            csv_name = csv_path.name
            if csv_name not in zf.namelist():
                raise FileNotFoundError(
                    f"CSV '{csv_name}' not found in archive {zip_path}"
                )
            zf.extract(csv_name, path=csv_path.parent)
        logger.info("Decompressed %s → %s", zip_path, csv_path)
    except zipfile.BadZipFile as e:
        logger.error("Corrupted zip archive at %s: %s", zip_path, e)
        raise


def zip_csv(csv_path: Path) -> None:
    """
    Compress CSV to a zip archive and delete the plain CSV.

    Converts <name>.csv → <name>.zip, then removes the original CSV file.
    If the CSV doesn't exist, this is a no-op.

    Args:
        csv_path: Path to the CSV file to compress (e.g., train.csv)

    Raises:
        FileNotFoundError: If the CSV file doesn't exist when attempting compression.
    """
    if not csv_path.exists():
        return

    zip_path = csv_path.with_suffix(".zip")
    try:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, arcname=csv_path.name)
        csv_path.unlink()  # Remove the original CSV
        logger.info("Compressed %s → %s (original removed)", csv_path, zip_path)
    except Exception as e:
        logger.error("Failed to compress %s: %s", csv_path, e)
        raise
