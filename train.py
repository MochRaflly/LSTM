import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam

# Konfigurasi
DATASET_DIR = 'dataset_kain/train'
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 8
EPOCHS = 20
MODEL_PATH = 'model_kain.h5'
INDICES_PATH = 'class_indices.json'

def train_model():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Folder dataset '{DATASET_DIR}' tidak ditemukan.")
        return
    
    # Cek jumlah data
    classes = ['polyester', 'denim', 'batik']
    total_images = 0
    for cls in classes:
        cls_path = os.path.join(DATASET_DIR, cls)
        if os.path.exists(cls_path):
            count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"Kelas {cls}: {count} gambar")
            total_images += count
    
    if total_images < 10:
        print("PERINGATAN: Jumlah data sangat sedikit! Hasil mungkin tidak akurat.")

    # Data Augmentation
    # PENTING: Gunakan preprocessing function bawaan MobileNetV2
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input, # Ganti rescale dengan ini
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=classes # Memaksa urutan kelas
    )

    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        classes=classes
    )
    
    # Simpan mapping class indices untuk dipastikan sama di app.py
    print("Class Indices:", train_generator.class_indices)
    with open(INDICES_PATH, 'w') as f:
        json.dump(train_generator.class_indices, f)
    print(f"Class indices disimpan ke {INDICES_PATH}")

    # Load MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_WIDTH, IMG_HEIGHT, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(3, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\nMulai training...")
    model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        verbose=1
    )

    model.save(MODEL_PATH)
    print(f"\nModel berhasil disimpan ke {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
