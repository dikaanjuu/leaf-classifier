# 🌿 Leaf Condition Classifier — Deep Learning

Klasifikasi kondisi daun tanaman (**Sehat** / **Kering**) menggunakan Deep Learning berbasis citra gambar.

Dibangun untuk tugas Deep Learning tingkat universitas menggunakan:
- **Transfer Learning** — MobileNetV2 (pretrained ImageNet)
- **DCNN From Scratch** — Custom Convolutional Neural Network

---

## 📁 Struktur Folder

```
leaf-classification/
│
├── notebooks/
│   └── Leaf_Classification_DL.py   # Kode Colab (copy ke Colab)
│
├── streamlit_app/
│   ├── app.py                       # Aplikasi Streamlit
│   ├── requirements.txt             # Dependensi Python
│   └── mobilenet_model.h5           # ← Upload setelah training
│
├── .gitignore
└── README.md
```

---

## ⚡ Cara Menjalankan di Google Colab

1. **Buka Google Colab** → [colab.research.google.com](https://colab.research.google.com)
2. Buat notebook baru
3. Salin seluruh isi `notebooks/Leaf_Classification_DL.py` ke cell-cell Colab
4. Pastikan struktur dataset di Google Drive sudah sesuai:
   ```
   /content/drive/MyDrive/Dataset Deep Learning/
   ├── Daun Sehat/     (200+ gambar)
   └── Daun Kering/    (200+ gambar)
   ```
5. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**
6. Jalankan semua cell secara berurutan

Hasil training (model `.h5`, grafik, confusion matrix) akan otomatis tersimpan ke Google Drive.

---

## 🌐 Deploy ke Streamlit Cloud

### Langkah 1 — Siapkan File Model
Setelah training selesai, download `mobilenet_model.h5` dari Google Drive.

### Langkah 2 — Upload ke GitHub
```bash
git init
git add streamlit_app/
git add README.md
git commit -m "Initial commit: leaf classifier app"
git remote add origin https://github.com/USERNAME/leaf-classifier.git
git push -u origin main
```

> ⚠️ **Catatan penting**: File `.h5` biasanya >20 MB.  
> Gunakan **Git LFS** untuk file besar:
> ```bash
> git lfs install
> git lfs track "*.h5"
> git add .gitattributes
> git add streamlit_app/mobilenet_model.h5
> git commit -m "Add model file via LFS"
> git push
> ```

### Langkah 3 — Deploy di Streamlit Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Login dengan akun GitHub
3. Klik **"New app"**
4. Isi form:
   - **Repository**: `USERNAME/leaf-classifier`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app/app.py`
5. Klik **"Deploy!"**

Streamlit akan otomatis menginstall `requirements.txt` dan menjalankan app.

---

## 🧠 Arsitektur Model

### Model 1: MobileNetV2 (Transfer Learning)
```
Input (224×224×3)
    ↓
Data Augmentation (Flip, Rotate, Zoom, Brightness)
    ↓
MobileNetV2 (pretrained ImageNet, FROZEN)
    ↓
GlobalAveragePooling2D
    ↓
Dense(128, ReLU)
    ↓
Dropout(0.3)
    ↓
Dense(2, Softmax)  ← Output: [Daun Kering, Daun Sehat]
```

### Model 2: DCNN From Scratch
```
Input (224×224×3)
    ↓
Rescaling (÷255)
    ↓
Conv2D(32) → BN → MaxPool
    ↓
Conv2D(64) → BN → MaxPool
    ↓
Conv2D(128) → BN → MaxPool
    ↓
Conv2D(256) → BN → MaxPool
    ↓
Flatten
    ↓
Dense(128, ReLU)
    ↓
Dropout(0.5)
    ↓
Dense(2, Softmax)
```

---

## 📊 Evaluasi Model

Kedua model dievaluasi menggunakan:
- ✅ Training & Validation Accuracy (grafik per epoch)
- ✅ Test Accuracy
- ✅ Confusion Matrix
- ✅ Classification Report (Precision, Recall, F1-Score)

---

## ⚙️ Requirements

| Library | Versi |
|---|---|
| TensorFlow | 2.15.0 |
| Streamlit | 1.35.0 |
| NumPy | 1.26.4 |
| Pillow | 10.3.0 |
| scikit-learn | 1.4.2 |
| Matplotlib | 3.9.0 |
| Seaborn | 0.13.2 |

---

## 👨‍💻 Teknologi

- **Framework**: TensorFlow 2.x + Keras
- **Base Model**: MobileNetV2 (ImageNet weights)
- **Training Environment**: Google Colab (GPU T4)
- **Deployment**: Streamlit Cloud
- **Dataset**: Custom dataset (non-public), ±200 gambar/kelas

---

*Project Deep Learning — Klasifikasi Kondisi Daun Tanaman*
