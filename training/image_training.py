from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def build_image_datasets(data_dir: str = "data/images", image_size: tuple[int, int] = (224, 224), batch_size: int = 16):
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Image data directory not found: {data_path}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=image_size,
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=image_size,
        batch_size=batch_size,
    )
    class_names = list(train_ds.class_names)
    print("class_names:", class_names)
    return train_ds, val_ds, class_names
