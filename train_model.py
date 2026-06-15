import os
import zipfile
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def extract_all_zips(zip_files, extract_to='dataset'):
    all_data = []
    for zip_path in zip_files:
        label = os.path.splitext(os.path.basename(zip_path))[0].upper()
        folder_path = os.path.join(extract_to, label)
        os.makedirs(folder_path, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(folder_path)
        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(('png', 'jpg', 'jpeg', 'bmp')):
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, extract_to)
                    all_data.append((rel_path, label))
    df = pd.DataFrame(all_data, columns=['image_path', 'label'])
    df.to_csv(os.path.join(extract_to, 'annotations.csv'), index=False)
    return df, extract_to

def load_images(df, base_path, target_size=(64, 64)):
    images, labels = [], []
    for _, row in df.iterrows():
        try:
            img = load_img(os.path.join(base_path, row['image_path']), target_size=target_size, color_mode='grayscale')
            img = img_to_array(img) / 255.0
            images.append(img)
            labels.append(row['label'])
        except Exception as e:
            print("Error loading:", row['image_path'], "-", e)
    return np.array(images), np.array(labels)

def train_model(X, y):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)
    X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2)

    model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(y_cat.shape[1], activation='softmax')
])


    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
    model.save("gesture_model.h5")
    np.save("labels.npy", le.classes_)
    print("✅ Model and labels saved!")

if __name__ == "__main__":
    zip_files = ["a.zip", "b.zip", "c.zip", "d.zip", "e.zip", "f.zip", "g.zip", "h.zip", "i.zip", "j.zip", "k.zip", "l.zip", "m.zip", "n.zip", "o.zip", "p.zip",
                  "q.zip", "r.zip", "s.zip", "t.zip", "u.zip", "v.zip", "w.zip", "x.zip", "y.zip", "z.zip",]  # Add more if needed
    df, folder = extract_all_zips(zip_files)
    X, y = load_images(df, folder)
    train_model(X, y)
