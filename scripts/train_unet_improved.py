import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# PATHS
# ============================================================

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

TRAIN_IMAGES = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "train",
    "images"
)

TRAIN_MASKS = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "train",
    "unet_masks"
)

VAL_IMAGES = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "val",
    "images"
)

VAL_MASKS = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "val",
    "unet_masks"
)

MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "unet_refuge_improved.keras"
)


# ============================================================
# PARAMETERS
# ============================================================

IMG_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 20
NUM_CLASSES = 3


# ============================================================
# U-NET MODEL
# ============================================================

def conv_block(x, filters):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        activation="relu"
    )(x)

    return x


def build_unet():

    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Encoder
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, 256)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # Bottleneck
    c5 = conv_block(p4, 512)

    # Decoder
    u6 = layers.UpSampling2D((2, 2))(c5)
    u6 = layers.Concatenate()([u6, c4])
    c6 = conv_block(u6, 256)

    u7 = layers.UpSampling2D((2, 2))(c6)
    u7 = layers.Concatenate()([u7, c3])
    c7 = conv_block(u7, 128)

    u8 = layers.UpSampling2D((2, 2))(c7)
    u8 = layers.Concatenate()([u8, c2])
    c8 = conv_block(u8, 64)

    u9 = layers.UpSampling2D((2, 2))(c8)
    u9 = layers.Concatenate()([u9, c1])
    c9 = conv_block(u9, 32)

    outputs = layers.Conv2D(
        NUM_CLASSES,
        1,
        activation="softmax"
    )(c9)

    return Model(inputs, outputs)


# ============================================================
# FOREGROUND DICE LOSS
# ============================================================

def foreground_dice_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.int32)

    y_true_one_hot = tf.one_hot(
        y_true,
        depth=NUM_CLASSES
    )

    # Ignore background (class 2)
    true_fg = y_true_one_hot[:, :, :, :2]
    pred_fg = y_pred[:, :, :, :2]

    intersection = tf.reduce_sum(
        true_fg * pred_fg,
        axis=[1, 2]
    )

    denominator = tf.reduce_sum(
        true_fg + pred_fg,
        axis=[1, 2]
    )

    dice = (
        2.0 * intersection + 1e-6
    ) / (
        denominator + 1e-6
    )

    mean_dice = tf.reduce_mean(dice)

    return 1.0 - mean_dice


# ============================================================
# COMBINED LOSS
# ============================================================

def combined_loss(y_true, y_pred):

    ce_loss = tf.keras.losses.sparse_categorical_crossentropy(
        y_true,
        y_pred
    )

    ce_loss = tf.reduce_mean(ce_loss)

    dice_loss = foreground_dice_loss(
        y_true,
        y_pred
    )

    return ce_loss + dice_loss


# ============================================================
# DATA LOADING
# ============================================================

def load_image(path):

    image = tf.io.read_file(path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image


def load_mask(path):

    mask = tf.io.read_file(path)

    mask = tf.image.decode_png(
        mask,
        channels=1
    )

    mask = tf.image.resize(
        mask,
        [IMG_SIZE, IMG_SIZE],
        method="nearest"
    )

    mask = tf.cast(
        mask[:, :, 0],
        tf.int32
    )

    return mask


def load_pair(image_path, mask_path):

    image = load_image(image_path)
    mask = load_mask(mask_path)

    return image, mask


# ============================================================
# CREATE DATASETS
# ============================================================

train_image_files = sorted([
    os.path.join(TRAIN_IMAGES, f)
    for f in os.listdir(TRAIN_IMAGES)
    if f.lower().endswith(".jpg")
])

train_mask_files = sorted([
    os.path.join(TRAIN_MASKS, f)
    for f in os.listdir(TRAIN_MASKS)
    if f.lower().endswith(".png")
])

val_image_files = sorted([
    os.path.join(VAL_IMAGES, f)
    for f in os.listdir(VAL_IMAGES)
    if f.lower().endswith(".jpg")
])

val_mask_files = sorted([
    os.path.join(VAL_MASKS, f)
    for f in os.listdir(VAL_MASKS)
    if f.lower().endswith(".png")
])


print("Training images:", len(train_image_files))
print("Training masks :", len(train_mask_files))
print("Validation images:", len(val_image_files))
print("Validation masks :", len(val_mask_files))


if len(train_image_files) != len(train_mask_files):
    raise ValueError("Training image/mask count mismatch!")

if len(val_image_files) != len(val_mask_files):
    raise ValueError("Validation image/mask count mismatch!")


train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_image_files, train_mask_files)
)

train_dataset = train_dataset.map(
    load_pair,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_dataset = train_dataset.shuffle(400)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    (val_image_files, val_mask_files)
)

val_dataset = val_dataset.map(
    load_pair,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_dataset = val_dataset.batch(
    BATCH_SIZE
)

val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# BUILD AND COMPILE MODEL
# ============================================================

print()
print("Building improved U-Net...")

model = build_unet()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss=combined_loss,
    metrics=["accuracy"]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print()
print("Starting improved U-Net training...")
print()

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping
    ]
)


# ============================================================
# FINAL SAVE
# ============================================================

model.save(MODEL_PATH)

print()
print("===================================")
print("IMPROVED U-NET TRAINING COMPLETED")
print("===================================")
print("Model saved at:")
print(MODEL_PATH)