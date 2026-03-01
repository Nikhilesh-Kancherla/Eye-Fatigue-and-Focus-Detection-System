import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.metrics import Precision, Recall
import matplotlib.pyplot as plt
import numpy as np

IMG_SIZE = 96
BATCH_SIZE = 64
INITIAL_EPOCHS = 30

TRAIN_DIR = os.path.join('data', 'train')
VAL_DIR = os.path.join('data', 'val')
TEST_DIR = os.path.join('data', 'test')

CHECKPOINT_PATH = 'best_mobilenet_model.keras'
FINAL_MODEL_KERAS = 'eye_state_mobilenetv2.keras'
FINAL_MODEL_H5 = 'eye_state_mobilenetv2.h5'


def build_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=False,
    )

    # Moderate augmentation to simulate webcam conditions without massive CPU overhead
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1)),
        layers.RandomBrightness(factor=0.2),
        layers.RandomContrast(factor=0.2),
    ])

    rescale = layers.Rescaling(1.0 / 255)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    test_ds = test_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds, data_augmentation, rescale


class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision = Precision()
        self.recall = Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)

    def result(self):
        p = self.precision.result()
        r = self.recall.result()
        return 2 * ((p * r) / (p + r + tf.keras.backend.epsilon()))

    def reset_state(self):
        self.precision.reset_state()
        self.recall.reset_state()


def build_model(data_augmentation, rescale):
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet',
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = rescale(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer='l2')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', Precision(name='precision'), Recall(name='recall'), F1Score(name='f1_score')],
    )

    return model, base_model


def display_metrics(model, dataset, name):
    print(f"\n--- Final Results for {name} ---")
    metrics = model.evaluate(dataset, verbose=0)
    for name, val in zip(model.metrics_names, metrics):
        print(f"{name.capitalize()}: {val:.4f}")


def main():
    for path in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if not os.path.isdir(path):
            raise FileNotFoundError(f'Missing directory: {path}')

    train_ds, val_ds, test_ds, data_augmentation, rescale = build_datasets()

    model, base_model = build_model(data_augmentation, rescale)

    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=2,
        restore_best_weights=True,
    )

    checkpoint = ModelCheckpoint(
        CHECKPOINT_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
    )

    print("Starting training (10 epochs for faster recovery)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[early_stop, checkpoint],
        verbose=1,
    )

    display_metrics(model, train_ds, "Training")
    display_metrics(model, val_ds, "Validation")

    model.save(FINAL_MODEL_KERAS)
    print(f"\nModel saved to {FINAL_MODEL_KERAS}")


if __name__ == '__main__':
    main()

