import tensorflow as tf
from tensorflow.keras import optimizers
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent))

from unet_model import build_unet


# Paths
BASE = Path(r"C:\Users\HP\Downloads\glaucoma_project\processed_data\segmentation\REFUGE2")

TRAIN_IMAGES = BASE / "train" / "images"
TRAIN_MASKS = BASE / "train" / "unet_masks"

VAL_IMAGES = BASE / "val" / "images"
VAL_MASKS = BASE / "val" / "unet_masks"


IMG_SIZE = (256, 256)
BATCH_SIZE = 4
EPOCHS = 20
NUM_CLASSES = 3


def load_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    return image


def load_mask(mask_path):
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.cast(mask, tf.int32)
    mask = tf.squeeze(mask, axis=-1)
    return mask


def create_dataset(image_folder, mask_folder, shuffle=False):

    image_paths = sorted([str(p) for p in image_folder.glob("*.jpg")])
    mask_paths = sorted([str(p) for p in mask_folder.glob("*.png")])

    if len(image_paths) != len(mask_paths):
        raise ValueError(
            f"Image/mask count mismatch: "
            f"{len(image_paths)} images, {len(mask_paths)} masks"
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, mask_paths)
    )

    def load_data(image_path, mask_path):
        image = load_image(image_path)
        mask = load_mask(mask_path)
        return image, mask

    dataset = dataset.map(
        load_data,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(image_paths))

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


print("Loading training dataset...")
train_dataset = create_dataset(
    TRAIN_IMAGES,
    TRAIN_MASKS,
    shuffle=True
)

print("Loading validation dataset...")
val_dataset = create_dataset(
    VAL_IMAGES,
    VAL_MASKS,
    shuffle=False
)


print("Building U-Net...")
model = build_unet(
    input_shape=(256, 256, 3),
    num_classes=NUM_CLASSES
)


model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)


model.summary()


print("\nStarting U-Net training...\n")


history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)


# Save trained model
MODEL_DIR = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\models"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "unet_refuge.keras"

model.save(MODEL_PATH)

print("\nU-Net training completed!")
print("Model saved at:")
print(MODEL_PATH)