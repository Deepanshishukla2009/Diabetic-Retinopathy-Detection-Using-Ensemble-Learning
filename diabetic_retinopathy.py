# ============================================================
# DIABETIC RETINOPATHY DETECTION AND CLASSIFICATION
# EfficientNetB3 + MobileNetV2 Weighted Ensemble
# Dataset: APTOS 2019 Blindness Detection
# ============================================================


# 1. Import Required Libraries

import os
import shutil
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import cv2

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    cohen_kappa_score,
    mean_absolute_error
)

from IPython.display import display

tf.keras.utils.set_random_seed(42)

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))


# 2. Mount Google Drive

from google.colab import drive

drive.mount('/content/drive')


# 3. Copy Dataset to Colab Local Storage

SOURCE = "/content/drive/MyDrive/DR_project/dataset"
DESTINATION = "/content/DR_dataset"

if not os.path.exists(DESTINATION):
    shutil.copytree(SOURCE, DESTINATION)

print("Dataset copied successfully!")
print(os.listdir(DESTINATION))


# 4. Load Dataset

DATA_DIR = "/content/DR_dataset"

CSV_PATH = os.path.join(DATA_DIR, "train.csv")
IMAGE_DIR = os.path.join(DATA_DIR, "train_images")

df = pd.read_csv(CSV_PATH)

df["image_path"] = df["id_code"].astype(str).apply(
    lambda x: os.path.join(IMAGE_DIR, x + ".png")
)

missing = (~df["image_path"].map(os.path.isfile)).sum()

print("Total images:", len(df))
print("Missing images:", missing)

assert missing == 0, "Some images are missing!"

display(df.head())


# 5. Dataset Class Distribution

class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

counts = df["diagnosis"].value_counts().sort_index()

print(counts)

plt.figure(figsize=(9, 4))

plt.bar(
    class_names,
    counts.reindex(range(5), fill_value=0)
)

plt.title("APTOS 2019 Class Distribution")
plt.xlabel("DR Severity")
plt.ylabel("Number of Images")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# 6. Display Sample Retinal Images

fig, axes = plt.subplots(1, 5, figsize=(15, 4))

for grade in range(5):

    sample = df[df["diagnosis"] == grade].iloc[0]

    image = cv2.imread(sample["image_path"])
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    axes[grade].imshow(image)
    axes[grade].set_title(class_names[grade])
    axes[grade].axis("off")

plt.tight_layout()
plt.show()


# 7. Train, Validation and Test Split

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["diagnosis"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["diagnosis"],
    random_state=42
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# 8. Image Preprocessing

IMG_SIZE = 224
BATCH_SIZE = 16


def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_png(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(image, tf.float32)

    return image, label


def make_dataset(dataframe, shuffle=False):

    paths = dataframe["image_path"].values

    labels = dataframe["diagnosis"].values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if shuffle:

        ds = ds.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)

    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = make_dataset(train_df, shuffle=True)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)

print("Datasets prepared!")


# 9. Class Weight Calculation

classes = np.unique(train_df["diagnosis"])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["diagnosis"]
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

print("Class weights:", class_weights)


# ============================================================
# MODEL 1: EFFICIENTNETB3
# ============================================================


# 10. Build EfficientNetB3 Model

from tensorflow.keras.applications import EfficientNetB3

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    RandomFlip,
    RandomRotation,
    RandomZoom,
    Rescaling
)

from tensorflow.keras.models import Model


def build_efficientnet():

    base = EfficientNetB3(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base.trainable = False

    inputs = Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Data Augmentation

    x = RandomFlip("horizontal")(inputs)

    x = RandomRotation(0.05)(x)

    x = RandomZoom(0.1)(x)

    # Feature Extraction

    x = base(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    # Five-Class Classification

    outputs = Dense(
        5,
        activation="softmax"
    )(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


efficientnet_model = build_efficientnet()

efficientnet_model.summary()


# 11. Train EfficientNetB3

SAVE_DIR = "/content/drive/MyDrive/DR_project/models"

os.makedirs(SAVE_DIR, exist_ok=True)

eff_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(
            SAVE_DIR,
            "best_efficientnetb3.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

]

start = time.time()

history_eff = efficientnet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    class_weight=class_weights,
    callbacks=eff_callbacks
)

print(
    "Training time:",
    round((time.time() - start) / 60, 2),
    "minutes"
)


# ============================================================
# MODEL 2: MOBILENETV2
# ============================================================


# 12. Build MobileNetV2 Model

from tensorflow.keras.applications import MobileNetV2


def build_mobilenet():

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base.trainable = False

    inputs = Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Data Augmentation

    x = RandomFlip("horizontal")(inputs)

    x = RandomRotation(0.05)(x)

    x = RandomZoom(0.1)(x)

    # MobileNetV2 Input Rescaling

    x = Rescaling(
        1.0 / 127.5,
        offset=-1
    )(x)

    # Feature Extraction

    x = base(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    # Five-Class Classification

    outputs = Dense(
        5,
        activation="softmax"
    )(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


mobilenet_model = build_mobilenet()

mobilenet_model.summary()


# 13. Train MobileNetV2

mobile_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(
            SAVE_DIR,
            "best_mobilenetv2.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

]

history_mobile = mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    class_weight=class_weights,
    callbacks=mobile_callbacks
)


# ============================================================
# WEIGHTED ENSEMBLE LEARNING
# ============================================================


# 14. Load Best Saved Models

efficientnet_model = tf.keras.models.load_model(
    os.path.join(
        SAVE_DIR,
        "best_efficientnetb3.keras"
    )
)

mobilenet_model = tf.keras.models.load_model(
    os.path.join(
        SAVE_DIR,
        "best_mobilenetv2.keras"
    )
)

print("Both models loaded successfully!")


# 15. Generate Validation Predictions

val_prob_eff = efficientnet_model.predict(val_ds)

val_prob_mobile = mobilenet_model.predict(val_ds)

y_val = val_df["diagnosis"].to_numpy()


# 16. Select Best Ensemble Weights Using Grid Search

best_weight = 0.0
best_f1 = -1.0

for weight in np.arange(0, 1.01, 0.1):

    combined = (
        weight * val_prob_eff
        + (1 - weight) * val_prob_mobile
    )

    predictions = np.argmax(
        combined,
        axis=1
    )

    score = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    if score > best_f1:

        best_f1 = score

        best_weight = float(weight)


print(
    "EfficientNet weight:",
    round(best_weight, 2)
)

print(
    "MobileNet weight:",
    round(1 - best_weight, 2)
)

print(
    "Validation Macro-F1:",
    round(best_f1, 4)
)


# 17. Generate Final Test Predictions

y_true = test_df["diagnosis"].to_numpy()

prob_eff = efficientnet_model.predict(test_ds)

prob_mobile = mobilenet_model.predict(test_ds)

pred_eff = np.argmax(
    prob_eff,
    axis=1
)

pred_mobile = np.argmax(
    prob_mobile,
    axis=1
)

prob_ensemble = (
    best_weight * prob_eff
    + (1 - best_weight) * prob_mobile
)

pred_ensemble = np.argmax(
    prob_ensemble,
    axis=1
)


# ============================================================
# PERFORMANCE EVALUATION
# ============================================================


# 18. Calculate Evaluation Metrics

def evaluate(name, actual, predicted):

    return {

        "Model": name,

        "Accuracy": accuracy_score(
            actual,
            predicted
        ),

        "Precision": precision_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),

        "F1": f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),

        "QWK": cohen_kappa_score(
            actual,
            predicted,
            weights="quadratic"
        ),

        "MAGE": mean_absolute_error(
            actual,
            predicted
        )

    }


results = pd.DataFrame([

    evaluate(
        "EfficientNetB3",
        y_true,
        pred_eff
    ),

    evaluate(
        "MobileNetV2",
        y_true,
        pred_mobile
    ),

    evaluate(
        "Weighted Ensemble",
        y_true,
        pred_ensemble
    )

])

display(results.round(4))


# 19. Model Performance Comparison Graph

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

results.set_index("Model")[metrics].T.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# 20. Confusion Matrices

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 5)
)

predictions = [
    pred_eff,
    pred_mobile,
    pred_ensemble
]

names = [
    "EfficientNetB3",
    "MobileNetV2",
    "Ensemble"
]

for ax, pred, name in zip(
    axes,
    predictions,
    names
):

    cm = confusion_matrix(
        y_true,
        pred,
        labels=range(5)
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()
plt.show()


# ============================================================
# SEVERITY-DISTANCE ERROR ANALYSIS
# ============================================================


# 21. Mean Absolute Grade Error (MAGE)

errors = np.abs(
    y_true - pred_ensemble
)

print("MAGE:", np.mean(errors))

plt.figure(figsize=(7, 4))

plt.hist(
    errors,
    bins=np.arange(-0.5, 5.5, 1),
    edgecolor="black"
)

plt.xticks(range(5))

plt.xlabel("Absolute Grade Error")

plt.ylabel("Number of Images")

plt.title("Severity-Distance Error Analysis")

plt.show()


# 22. Training Accuracy and Loss Graphs

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4)
)

axes[0].plot(
    history_eff.history["accuracy"],
    label="EfficientNet Training"
)

axes[0].plot(
    history_eff.history["val_accuracy"],
    label="EfficientNet Validation"
)

axes[0].set_title(
    "EfficientNetB3 Accuracy"
)

axes[0].legend()

axes[1].plot(
    history_mobile.history["loss"],
    label="MobileNet Training"
)

axes[1].plot(
    history_mobile.history["val_loss"],
    label="MobileNet Validation"
)

axes[1].set_title(
    "MobileNetV2 Loss"
)

axes[1].legend()

plt.tight_layout()
plt.show()


# ============================================================
# FINAL RETINAL IMAGE PREDICTION
# ============================================================


# 23. Predict a Sample Test Image

sample = test_df.iloc[0]

image = cv2.imread(
    sample["image_path"]
)

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

image = cv2.resize(
    image,
    (IMG_SIZE, IMG_SIZE)
)

input_image = np.expand_dims(
    image.astype("float32"),
    axis=0
)

p1 = efficientnet_model.predict(
    input_image,
    verbose=0
)[0]

p2 = mobilenet_model.predict(
    input_image,
    verbose=0
)[0]

combined = (
    best_weight * p1
    + (1 - best_weight) * p2
)

predicted_grade = int(
    np.argmax(combined)
)

actual_grade = int(
    sample["diagnosis"]
)

plt.figure(figsize=(5, 5))

plt.imshow(image)

plt.title(
    f"Actual: {class_names[actual_grade]}\n"
    f"Predicted: {class_names[predicted_grade]}"
)

plt.axis("off")

plt.show()

print(
    "Model probability:",
    round(float(np.max(combined)), 4)
)

print(
    "Grade error:",
    abs(actual_grade - predicted_grade)
)


# ============================================================
# SAVE FINAL RESULTS AND CONFIGURATION
# ============================================================


# 24. Save Model Comparison Results

results.to_csv(
    os.path.join(
        SAVE_DIR,
        "comparison_results.csv"
    ),
    index=False
)


# 25. Save Ensemble Configuration

with open(
    os.path.join(
        SAVE_DIR,
        "ensemble_config.json"
    ),
    "w"
) as f:

    json.dump({

        "efficientnet_weight": best_weight,

        "mobilenet_weight": 1 - best_weight,

        "image_size": IMG_SIZE,

        "class_names": class_names

    }, f, indent=2)


print("Results saved successfully!")


# ============================================================
# END OF PROJECT
# ============================================================
