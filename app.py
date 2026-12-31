
import os
import uuid
import numpy as np
import tensorflow as tf

from scipy import ndimage
from flask import Flask, render_template, request
from PIL import Image

# ==================================================
# 1. APPLICATION SETTINGS
# ==================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.config["UPLOAD_FOLDER"] = os.path.join(
    BASE_DIR, "static", "uploads"
)

app.config["RESULT_FOLDER"] = os.path.join(
    BASE_DIR, "static", "results"
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

# ==================================================
# 2. MODEL PATHS
# ==================================================

UNET_PATH = os.path.join(
    BASE_DIR,
    "models",
    "unet_refuge_improved.keras"
)

CLASSIFIER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "efficientnetb0_glaucoma.keras"
)

# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

print("Loading U-Net model...")

unet_model = tf.keras.models.load_model(
    UNET_PATH,
    compile=False
)

print("Loading EfficientNetB0 model...")

classifier_model = tf.keras.models.load_model(
    CLASSIFIER_PATH,
    compile=False
)

print("Both models loaded successfully!")

# ==================================================
# 4. U-NET PREPROCESSING
# ==================================================

def preprocess_for_unet(image):

    resized = image.resize(
        (256, 256),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        resized,
        dtype=np.float32
    )

    array = array / 255.0

    return np.expand_dims(array, axis=0)


# ==================================================
# 5. CLASSIFIER PREPROCESSING
# ==================================================

def preprocess_for_classifier(image):

    resized = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        resized,
        dtype=np.float32
    )

    # EfficientNetB0 has built-in input rescaling.
    return np.expand_dims(array, axis=0)


# ==================================================
# 6. U-NET SEGMENTATION
# ==================================================

def predict_segmentation(image):

    input_array = preprocess_for_unet(image)

    prediction = unet_model.predict(
        input_array,
        verbose=0
    )

    mask = np.argmax(
        prediction[0],
        axis=-1
    ).astype(np.uint8)

    return mask


# ==================================================
# 7. CDR CALCULATION
# ==================================================

def calculate_cdr(mask):

    # Project class mapping:
    # 0 = Optic cup
    # 1 = Optic disc rim
    # 2 = Background

    cup_region = (mask == 0)

    disc_region = np.isin(
        mask,
        [0, 1]
    )

    # Find connected components in the complete disc.
    structure = np.ones(
        (3, 3),
        dtype=np.uint8
    )

    labeled_disc, number_of_components = ndimage.label(
        disc_region,
        structure=structure
    )

    if number_of_components == 0:
        return None

    # Identify the largest connected component.
    component_sizes = np.bincount(
        labeled_disc.ravel()
    )

    component_sizes[0] = 0

    largest_component = np.argmax(
        component_sizes
    )

    main_disc = (
        labeled_disc == largest_component
    )

    # Keep only cup pixels belonging to the main disc.
    main_cup = cup_region & main_disc

    cup_rows = np.where(
        np.any(main_cup, axis=1)
    )[0]

    disc_rows = np.where(
        np.any(main_disc, axis=1)
    )[0]

    if len(cup_rows) == 0:
        return None

    if len(disc_rows) == 0:
        return None

    # Vertical cup and disc diameters.
    cup_diameter = (
        cup_rows[-1] - cup_rows[0] + 1
    )

    disc_diameter = (
        disc_rows[-1] - disc_rows[0] + 1
    )

    if disc_diameter <= 0:
        return None

    cdr = cup_diameter / disc_diameter

    return float(cdr)


# ==================================================
# 8. SAVE COLORED SEGMENTATION MASK
# ==================================================

def save_mask(mask, output_path):

    height, width = mask.shape

    colored = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # Optic cup = Red
    colored[mask == 0] = [255, 0, 0]

    # Optic disc rim = Green
    colored[mask == 1] = [0, 255, 0]

    # Background = Black
    colored[mask == 2] = [0, 0, 0]

    Image.fromarray(colored).save(
        output_path
    )


# ==================================================
# 9. EFFICIENTNET CLASSIFICATION
# ==================================================

def predict_classification(image):

    input_array = preprocess_for_classifier(image)

    output = classifier_model.predict(
        input_array,
        verbose=0
    )[0][0]

    # Model sigmoid output represents normal probability.
    normal_probability = float(output)

    glaucoma_probability = (
        1.0 - normal_probability
    )

    if glaucoma_probability >= 0.5:

        label = "Glaucoma predicted"

        confidence = glaucoma_probability

    else:

        label = "Normal predicted"

        confidence = normal_probability

    return (
        label,
        confidence,
        glaucoma_probability
    )


# ==================================================
# 10. HOME PAGE AND IMAGE UPLOAD
# ==================================================

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":

        return render_template("index.html")

    uploaded_file = request.files.get("image")

    if (
        uploaded_file is None
        or uploaded_file.filename == ""
    ):

        return render_template(
            "index.html",
            error="Please select a retinal image."
        )

    try:

        # Read uploaded retinal image.
        image = Image.open(
            uploaded_file.stream
        ).convert("RGB")

        # Generate unique filenames.
        unique_id = uuid.uuid4().hex

        upload_name = unique_id + ".png"

        mask_name = unique_id + "_mask.png"

        upload_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            upload_name
        )

        mask_path = os.path.join(
            app.config["RESULT_FOLDER"],
            mask_name
        )

        # Save original uploaded image.
        image.save(upload_path)

        # Run U-Net segmentation.
        print("Running U-Net segmentation...")

        mask = predict_segmentation(image)

        # Calculate cup-to-disc ratio.
        print("Calculating CDR...")

        cdr = calculate_cdr(mask)

        # Save segmentation visualization.
        save_mask(
            mask,
            mask_path
        )

        # Run EfficientNetB0 classification.
        print("Running EfficientNetB0 classification...")

        (
            label,
            confidence,
            glaucoma_probability
        ) = predict_classification(image)

        print("Image analysis completed!")

        # Display results.
        return render_template(
            "index.html",

            uploaded_image=upload_name,

            mask_image=mask_name,

            cdr=cdr,

            classification=label,

            confidence=round(
                confidence * 100,
                2
            ),

            glaucoma_probability=round(
                glaucoma_probability * 100,
                2
            )
        )

    except Exception:

        app.logger.exception(
            "Image processing failed"
        )

        return render_template(
            "index.html",
            error=(
                "Unable to process this image. "
                "Please upload another image."
            )
        )


# ==================================================
# 11. RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
