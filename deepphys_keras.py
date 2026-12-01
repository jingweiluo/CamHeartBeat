"""Self-contained DeepPhys (Keras) model for CamHeartBeat.

DeepPhys has no standalone open-source repo; this is the minimal slice of the
PhysBench Keras implementation (`models.DeepPhys_end_to_end` and its two
dependencies `CAN` + `Attention_mask`) lifted into CamHeartBeat so the DeepPhys
backend is self-contained and ships without a PhysBench dependency.

Only the inference path is kept: the TS-CAN / PhysNet / EfficientPhys model zoo,
the FLOPs profiler, and the import-time GPU configuration from the original
`models.py` are intentionally dropped.

Source: https://github.com/KegangWangCCNU/PhysBench_Archived (models.py)
Matching weights: models/DeepPhys_CCNU.h5
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras import layers


class Attention_mask(layers.Layer):
    """Spatial attention normalization used by the appearance branch."""

    def call(self, x):
        xsum = K.sum(x, axis=1, keepdims=True)
        xsum = K.sum(xsum, axis=2, keepdims=True)
        xshape = K.int_shape(x)
        return x / xsum * xshape[1] * xshape[2] * 0.5

    def get_config(self):
        return super().get_config()


def CAN(nb_filters1, nb_filters2, input_shape, kernel_size=(3, 3), dropout_rate1=0.25,
        dropout_rate2=0.5, pool_size=(2, 2), nb_dense=128):
    """Two-branch (motion + appearance) Convolutional Attention Network."""
    diff_input = layers.Input(shape=input_shape)
    rawf_input = layers.Input(shape=input_shape)

    d1 = layers.Conv2D(nb_filters1, kernel_size, padding='same', activation='tanh')(diff_input)
    d2 = layers.Conv2D(nb_filters1, kernel_size, activation='tanh')(d1)

    r1 = layers.Conv2D(nb_filters1, kernel_size, padding='same', activation='tanh')(rawf_input)
    r2 = layers.Conv2D(nb_filters1, kernel_size, activation='tanh')(r1)

    g1 = layers.Conv2D(1, (1, 1), padding='same', activation='sigmoid')(r2)
    g1 = Attention_mask()(g1)
    gated1 = layers.multiply([d2, g1])

    d3 = layers.AveragePooling2D(pool_size)(gated1)
    d4 = layers.Dropout(dropout_rate1)(d3)

    r3 = layers.AveragePooling2D(pool_size)(r2)
    r4 = layers.Dropout(dropout_rate1)(r3)

    d5 = layers.Conv2D(nb_filters2, kernel_size, padding='same', activation='tanh')(d4)
    d6 = layers.Conv2D(nb_filters2, kernel_size, activation='tanh')(d5)

    r5 = layers.Conv2D(nb_filters2, kernel_size, padding='same', activation='tanh')(r4)
    r6 = layers.Conv2D(nb_filters2, kernel_size, activation='tanh')(r5)

    g2 = layers.Conv2D(1, (1, 1), padding='same', activation='sigmoid')(r6)
    g2 = Attention_mask()(g2)
    gated2 = layers.multiply([d6, g2])

    d7 = layers.AveragePooling2D(pool_size)(gated2)
    d8 = layers.Dropout(dropout_rate1)(d7)

    d9 = layers.Flatten()(d8)
    d10 = layers.Dense(nb_dense, activation='tanh')(d9)
    d11 = layers.Dropout(dropout_rate2)(d10)
    out = layers.Dense(1)(d11)
    return keras.models.Model(inputs=[diff_input, rawf_input], outputs=out)


class DeepPhys_end_to_end(keras.Model):
    """End-to-end DeepPhys: takes a raw face-crop sequence, returns per-frame BVP diff.

    `call` does the frame differencing and per-frame standardization internally,
    so callers must feed raw normalized frames (not pre-differenced ones).
    """

    def __init__(self, size=(36, 36)):
        super().__init__()
        self.size = size
        self.deepphys = CAN(32, 64, (*size, 3))

    def call(self, x):
        x_ = x[1:] - x[:-1]
        x_ = (x_ - tf.reshape(tf.reduce_mean(x_, axis=(1, 2)), (-1, 1, 1, 3))) / \
            tf.reshape(tf.math.reduce_std(x_, axis=(1, 2)) + 1e-6, (-1, 1, 1, 3))
        return self.deepphys((
            tf.concat([x_, tf.zeros([1, *self.size, 3])], axis=0),
            tf.expand_dims(tf.reduce_mean(x, axis=(0,)), axis=0),
        ))
