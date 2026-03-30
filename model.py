# ============================================================
#  model.py  –  Stacked LSTM with Attention for stock prediction
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config


# ------------------------------------------------------------------
# Custom Temporal-Attention Layer
# ------------------------------------------------------------------

class TemporalAttention(layers.Layer):
    """
    Learns a soft weighting over the LSTM time steps so the model can
    focus on the most informative moments in the window.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="attn_W",
                                 shape=(input_shape[-1], 1),
                                 initializer="glorot_uniform",
                                 trainable=True)
        self.b = self.add_weight(name="attn_b",
                                 shape=(input_shape[1], 1),
                                 initializer="zeros",
                                 trainable=True)
        super().build(input_shape)

    def call(self, x):
        # x: (batch, time_steps, features)
        score  = tf.tanh(tf.matmul(x, self.W) + self.b)  # (B, T, 1)
        alpha  = tf.nn.softmax(score, axis=1)              # (B, T, 1)
        context = tf.reduce_sum(alpha * x, axis=1)         # (B, features)
        return context


# ------------------------------------------------------------------
# Model Builder
# ------------------------------------------------------------------

def build_model(input_shape: tuple,
                lstm1: int  = config.LSTM_UNITS_1,
                lstm2: int  = config.LSTM_UNITS_2,
                dense: int  = config.DENSE_UNITS,
                dropout: float = config.DROPOUT,
                lr: float   = config.LEARNING_RATE) -> keras.Model:
    """
    Architecture:
        Input → LSTM-1 (return_sequences) → Dropout
              → LSTM-2 (return_sequences) → Dropout
              → TemporalAttention
              → Dense → Dropout → Dense(1)

    input_shape : (window_size, num_features)
    """
    inp = keras.Input(shape=input_shape, name="window_input")

    # First LSTM block
    x = layers.LSTM(lstm1, return_sequences=True,
                    name="lstm_1")(inp)
    x = layers.Dropout(dropout, name="drop_1")(x)

    # Second LSTM block
    x = layers.LSTM(lstm2, return_sequences=True,
                    name="lstm_2")(x)
    x = layers.Dropout(dropout, name="drop_2")(x)

    # Attention pooling
    x = TemporalAttention(name="attention")(x)

    # Fully connected head
    x = layers.Dense(dense, activation="relu", name="fc_1")(x)
    x = layers.Dropout(dropout / 2, name="drop_3")(x)
    out = layers.Dense(1, name="output")(x)

    model = keras.Model(inputs=inp, outputs=out, name="LSTM_Attention")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="huber",           # robust to outliers vs plain MSE
        metrics=["mae"]
    )

    return model


def load_model(path: str = config.MODEL_PATH) -> keras.Model:
    model = keras.models.load_model(
        path,
        custom_objects={"TemporalAttention": TemporalAttention}
    )
    print(f"[Model] Loaded from {path}")
    return model
