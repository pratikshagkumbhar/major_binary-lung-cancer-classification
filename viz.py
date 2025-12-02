import tensorflow as tf
import matplotlib.pyplot as plt
import os
import numpy as np
import random
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# SETTINGS
DATA_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SAVE_DIR = "visualizations"
os.makedirs(SAVE_DIR, exist_ok=True)

train_dir = os.path.join(DATA_DIR, "train")

# ---------------------------
# LOAD DATASET (NO SHUFFLE)
# ---------------------------
ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    shuffle=False,
    batch_size=BATCH_SIZE
)

class_names = ds.class_names
print("Classes:", class_names)

# ---------------------------
# 1. CLASS DISTRIBUTION PLOT
# ---------------------------
counts = {}
for cls in class_names:
    cls_path = os.path.join(train_dir, cls)
    counts[cls] = len([
        f for f in os.listdir(cls_path) 
        if f.lower().endswith(('.png','.jpg','.jpeg'))
    ])

plt.figure(figsize=(6,4))
plt.bar(counts.keys(), counts.values())
plt.title("Class Distribution in Training Set")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "class_distribution.png"))
plt.close()
print("Saved class_distribution.png")

# ---------------------------
# 2. SAMPLE IMAGES GRID
# ---------------------------
# Get one batch
images, labels = next(iter(ds))
images = images.numpy().astype("uint8")
labels = labels.numpy().astype(int)

plt.figure(figsize=(10,10))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(images[i])
    label = "Cancerous" if labels[i] == 1 else "Non-Cancerous"
    plt.title(label)
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "sample_grid.png"))
plt.close()
print("Saved sample_grid.png")

# ---------------------------
# 3. OPTIONAL: AUGMENTATION DEMO
# ---------------------------
from tensorflow.keras import layers

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

aug_img = data_augmentation(images[:9])

plt.figure(figsize=(10,10))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(aug_img[i].numpy().astype("uint8"))
    plt.title("Augmented")
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "augmentation_examples.png"))
plt.close()
print("Saved augmentation_examples.png")

print("All visualizations generated successfully.")

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import random
import os
from PIL import Image

os.makedirs("eda_outputs", exist_ok=True)

# ---------------- SAFE LABEL EXTRACTION ----------------
# convert TF tensors, numpy arrays, lists, everything into ints
clean_labels = []
for lbl in labels:
    if isinstance(lbl, (list, np.ndarray)):
        clean_labels.append(int(lbl[0]))
    else:
        clean_labels.append(int(lbl))

# ---------------- SAFE IMAGE SHAPE EXTRACTION ----------------
widths = []
heights = []
np_images = []

for img in images:
    if isinstance(img, Image.Image):
        arr = np.array(img)
    else:
        arr = img.numpy() if hasattr(img, "numpy") else np.array(img)
    np_images.append(arr)
    heights.append(arr.shape[0])
    widths.append(arr.shape[1])

# ---------------- 1. CLASS DISTRIBUTION ----------------
plt.figure(figsize=(6,4))
sns.countplot(x=clean_labels)
plt.title("Class Distribution (0 = Benign, 1 = Malignant)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_outputs/class_distribution.png")
plt.close()

# ---------------- 2. IMAGE SIZE DISTRIBUTION ----------------
plt.figure(figsize=(6,4))
sns.histplot(widths, kde=True)
plt.title("Image Width Distribution")
plt.xlabel("Width")
plt.tight_layout()
plt.savefig("eda_outputs/width_distribution.png")
plt.close()

plt.figure(figsize=(6,4))
sns.histplot(heights, kde=True)
plt.title("Image Height Distribution")
plt.xlabel("Height")
plt.tight_layout()
plt.savefig("eda_outputs/height_distribution.png")
plt.close()

# ---------------- 3. RANDOM IMAGE GRID ----------------
plt.figure(figsize=(10,10))
for i in range(9):
    idx = random.randint(0, len(np_images)-1)
    plt.subplot(3,3,i+1)
    plt.imshow(np_images[idx], cmap="gray")
    plt.title(f"Class: {clean_labels[idx]}")
    plt.axis("off")
plt.suptitle("Random Samples From Dataset")
plt.tight_layout()
plt.savefig("eda_outputs/random_grid.png")
plt.close()

# ---------------- 4. PIXEL INTENSITY DISTRIBUTION ----------------
pixel_values = []
for arr in np_images:
    pixel_values.extend(arr.flatten())

plt.figure(figsize=(6,4))
sns.histplot(pixel_values, bins=50, kde=True)
plt.title("Pixel Intensity Distribution")
plt.xlabel("Pixel Value")
plt.tight_layout()
plt.savefig("eda_outputs/pixel_intensity.png")
plt.close()

# ---------------- 5. CONTRAST ANALYSIS ----------------
idx = random.randint(0, len(np_images)-1)
img = np_images[idx]

p2, p98 = np.percentile(img, (2, 98))
enhanced = np.clip((img - p2) * 255 / (p98 - p2 + 1e-6), 0, 255)

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(enhanced, cmap="gray")
plt.title("Contrast Enhanced")
plt.axis("off")

plt.suptitle("Contrast Improvement Example")
plt.tight_layout()
plt.savefig("eda_outputs/contrast_example.png")
plt.close()

print("EDA completed successfully. All images saved inside eda_outputs/ folder.")
