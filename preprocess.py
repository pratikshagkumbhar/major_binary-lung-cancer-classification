# preprocess.py
import tensorflow as tf
import os
import numpy as np
from collections import Counter

# ----- USER SETTINGS -----
DATA_DIR = "dataset"        # root folder containing train/, val/, test/
IMG_SIZE = (224, 224)      # image size for model input
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
# --------------------------

train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")
test_dir = os.path.join(DATA_DIR, "test")


print("Train dir:", train_dir)
print("Val dir:", val_dir)
print("Test dir:", test_dir)

# ---- Load datasets from directories ----
# Assumes subfolders inside train/, val/, test/ are: 'cancerous' and 'non_cancerous'
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels="inferred",
    label_mode="binary",      # produces 0/1 labels
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    seed=123
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    labels="inferred",
    label_mode="binary",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    labels="inferred",
    label_mode="binary",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False
)

# ---- Print class names and counts ----
print("Class names (from train):", train_ds.class_names)

def dataset_counts(directory):
    counts = {}
    for cls in os.listdir(directory):
        cls_path = os.path.join(directory, cls)
        if os.path.isdir(cls_path):
            counts[cls] = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png','.jpg','.jpeg'))])
    return counts

print("Train counts:", dataset_counts(train_dir))
print("Val counts:", dataset_counts(val_dir))
print("Test counts:", dataset_counts(test_dir))

# ---- Normalize: create a small pipeline function ----
normalization_layer = tf.keras.layers.Rescaling(1./255)

def prepare_for_training(ds, cache=True, shuffle_buffer_size=1000):
    ds = ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=AUTOTUNE)
    if cache:
        # If you have limited RAM, set cache=False or use cache('/tmp/dataset.cache') to cache on disk
        ds = ds.cache()
    if shuffle_buffer_size:
        ds = ds.shuffle(buffer_size=shuffle_buffer_size)
    ds = ds.prefetch(buffer_size=AUTOTUNE)
    return ds

# Apply
train_ds = prepare_for_training(train_ds, cache=True, shuffle_buffer_size=1000)
val_ds   = prepare_for_training(val_ds, cache=True, shuffle_buffer_size=None)
test_ds  = prepare_for_training(test_ds, cache=False, shuffle_buffer_size=None)

# ---- Quick sanity checks ----
for images, labels in train_ds.take(1):
    print("One training batch - images shape:", images.shape)
    print("One training batch - labels shape:", labels.shape)
    print("Pixel value range (min, max):", tf.reduce_min(images).numpy(), tf.reduce_max(images).numpy())

# Print distribution from the dataset pipeline (double-check)
def get_label_distribution(ds, steps=1000):
    labels = []
    for batch_images, batch_labels in ds.take(steps):
        vals = batch_labels.numpy().astype(int).flatten().tolist()
        labels.extend(vals)
    return Counter(labels)


print("Label distribution in train_ds (0=non_cancerous,1=cancerous):", get_label_distribution(train_ds))
print("Label distribution in val_ds :", get_label_distribution(val_ds))
print("Label distribution in test_ds:", get_label_distribution(test_ds))

# ---- Save example batch to disk (optional) ----
save_examples = True
if save_examples:
    import matplotlib.pyplot as plt
    outdir = "preprocess_examples"
    os.makedirs(outdir, exist_ok=True)
    for i, (imgs, labs) in enumerate(train_ds.take(1)):
        imgs = imgs.numpy()
        labs = labs.numpy().astype(int)
        for j in range(min(9, imgs.shape[0])):
            fig = plt.figure()
            plt.imshow(imgs[j].astype("float32"))
            plt.title("label: {}".format(labs[j]))
            plt.axis("off")
            fig.savefig(os.path.join(outdir, f"sample_{i}_{j}.png"))
            plt.close(fig)
    print(f"Saved sample images to {outdir}")

print("Preprocessing finished successfully.")
