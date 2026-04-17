#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
from tensorflow.keras.applications import (
    EfficientNetV2B0, EfficientNetV2B3, ConvNeXtTiny, DenseNet201
)
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as effnet_preprocess
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, BatchNormalization, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print('TensorFlow version:', tf.__version__)
print('GPU Available:', tf.config.list_physical_devices('GPU'))


# In[2]:


# ==============================
# 📁 DATASET PATHS (HPC)
# ==============================

train_dir = '/home/yogesh.rathia/research/data/Merge tumor Dataset/Training'
test_dir  = '/home/yogesh.rathia/research/data/Merge tumor Dataset/Testing'

import os
print('Training classes:', os.listdir(train_dir))
print('Testing classes:', os.listdir(test_dir))


# In[3]:


# ==============================
# 📊 DATA GENERATORS
# ==============================

img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    preprocessing_function=effnet_preprocess,
    validation_split=0.3
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

test_datagen = ImageDataGenerator(
    preprocessing_function=effnet_preprocess
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_data.class_indices)
print(f'\nClasses: {train_data.class_indices}')
print(f'Number of classes: {num_classes}')


# In[4]:


# ==============================
# 🧠 BUILD MODEL FUNCTION
# ==============================

def build_model(base_model, num_classes=4):
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)

    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# In[5]:


# ==============================
# 🚀 CREATE MODELS
# ==============================

effnet_small = build_model(
    EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

effnet_medium = build_model(
    EfficientNetV2B3(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

convnext = build_model(
    ConvNeXtTiny(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

dense_updated = build_model(
    DenseNet201(weights='imagenet', include_top=False, input_shape=(224,224,3))
)

models = {
    'EffNetB0': effnet_small,
    'EffNetB3': effnet_medium,
    'ConvNeXt': convnext,
    'DenseNet': dense_updated
}

print('All models created successfully!')


# In[ ]:


# ==============================
# 🏋️ TRAINING
# ==============================

history_dict = {}

for name, model in models.items():
    print(f'\n🚀 Training {name}...\n')

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=10
    )

    history_dict[name] = history
    print(f'✅ {name} done!')


# In[ ]:


# ==============================
# 📈 ACCURACY COMPARISON
# ==============================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for name, history in history_dict.items():
    plt.plot(history.history['accuracy'], label=f'{name} train')
    plt.plot(history.history['val_accuracy'], '--', label=f'{name} val')
plt.legend()
plt.title('Model Accuracy Comparison')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
for name, history in history_dict.items():
    plt.plot(history.history['loss'], label=f'{name} train')
    plt.plot(history.history['val_loss'], '--', label=f'{name} val')
plt.legend()
plt.title('Model Loss Comparison')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.tight_layout()
plt.savefig('/home/yogesh.rathia/research/accuracy_comparison.png', dpi=150)
plt.close()


# In[ ]:


# ==============================
# 📊 EVALUATION & CONFUSION MATRIX
# ==============================

class_names = list(train_data.class_indices.keys())

for name, model in models.items():
    print(f'\n📊 Evaluating {name}\n')

    preds = model.predict(test_data)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_data.classes

    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f'/home/yogesh.rathia/research/cm_{name}.png', dpi=150)
    plt.close()


# In[ ]:


# ==============================
# 📉 ROC-AUC CURVES
# ==============================

def plot_roc(model, test_data, num_classes=4, model_name='Model'):
    preds = model.predict(test_data)
    y_true = test_data.classes
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], preds[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        plt.plot(fpr[i], tpr[i], label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')

    plt.plot([0,1], [0,1], 'k--')
    plt.title(f'ROC Curve - {model_name}')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'/home/yogesh.rathia/research/roc_{model_name}.png', dpi=150)
    plt.close()

for name, model in models.items():
    print(f'\n📊 ROC-AUC for {name}')
    plot_roc(model, test_data, num_classes=num_classes, model_name=name)

