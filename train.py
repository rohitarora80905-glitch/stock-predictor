# ============================================================
#  train.py  –  Training pipeline with callbacks & logging
# ============================================================

import os, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
import config
from model import build_model


def train(X_train: np.ndarray, y_train: np.ndarray,
          X_val:   np.ndarray, y_val:   np.ndarray,
          save_path: str = config.MODEL_PATH) -> tuple[keras.Model, dict]:
    """
    Build, train, and save the LSTM model.

    Returns
    -------
    model   : trained Keras model
    history : dict with training curves
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    input_shape = (X_train.shape[1], X_train.shape[2])   # (W, F)
    print(f"\n[Train] Input shape : {input_shape}")
    print(f"[Train] Train samples: {len(X_train)}  |  Val samples: {len(X_val)}")

    model = build_model(input_shape)
    model.summary()

    # ------ Callbacks ------
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0
        ),
        keras.callbacks.TensorBoard(
            log_dir=f"runs/{int(time.time())}",
            histogram_freq=1
        )
    ]

    # ------ Training ------
    t0 = time.time()
    hist = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - t0
    print(f"\n[Train] Finished in {elapsed:.1f}s  |  Best val_loss: "
          f"{min(hist.history['val_loss']):.6f}")

    return model, hist.history
