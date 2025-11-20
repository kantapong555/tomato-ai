from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import os

# 🔹 path dataset
dataset_path = "segmented"

# 🔹 เตรียมข้อมูลภาพ
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train = datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=32,
    class_mode="categorical",
    subset='training'
)

val = datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=32,
    class_mode="categorical",
    subset='validation'
)

# 🔹 สร้างโมเดล CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),

    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Dropout(0.3),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(train.num_classes, activation="softmax")
])

# 🔹 คอมไพล์
model.compile(optimizer='adam',
              loss="categorical_crossentropy",
              metrics=['accuracy'])

# 🔹 เทรน
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("\n🚀 Start training model...")
history = model.fit(train, validation_data=val, epochs=1, callbacks=[early_stop])
# 🔹 สร้างโฟลเดอร์สำหรับเซฟโมเดล (ถ้ายังไม่มี)
os.makedirs("model_ai", exist_ok=True)

# 🔹 เซฟโมเดล
model.save("model_ai/tomato_disease_model.h5")

print("\n✅ Model saved: model_ai/tomato_disease_model.h5")
print("\n📈ประเมิณประสิทธิภาพ Model:")
y_true = val.classes
y_pred = np.argmax(model.predict(val), axis=1)
print(classification_report(y_true, y_pred, target_names=list(val.class_indices.keys())))

# show graph accuracy and loss
plt.figure(figsize=(12,5))

# Accuracy Graph
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
plt.title('Accuracy Graph')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss Graph

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train loss', color='red')
plt.plot(history.history['val_loss'], label='Val Loss', color='green')
plt.title('Loss Graph')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()