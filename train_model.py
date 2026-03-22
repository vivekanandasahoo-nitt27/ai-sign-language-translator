import numpy as np
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ================= GPU CHECK =================
print("🚀 GPU:", tf.config.list_physical_devices('GPU'))

# ================= LOAD DATA =================
X = np.load("X.npy")
y = np.load("y.npy")

with open("labels.json") as f:
    label_map = json.load(f)

num_classes = len(label_map)

print("\n📦 DATA INFO")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", num_classes)

# ================= NORMALIZATION =================
X = X.astype("float32")

# ================= TRAIN / VAL SPLIT =================
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.1,
    stratify=y,
    random_state=42
)

# ================= ONE HOT =================
y_train = to_categorical(y_train, num_classes)
y_val = to_categorical(y_val, num_classes)

# ================= MODEL =================
model = Sequential([

    Dense(512, activation='relu', input_shape=(X.shape[1],)),
    BatchNormalization(),
    Dropout(0.4),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu'),

    Dense(num_classes, activation='softmax')
])

# ================= COMPILE =================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ================= CALLBACKS =================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=4,
    min_lr=1e-5,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ================= TRAIN =================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=256,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

# ================= SAVE FINAL =================
model.save("final_model.h5")

print("\n✅ TRAINING COMPLETED")