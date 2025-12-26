# 🚀 Setup dari Awal

Panduan lengkap untuk setup dan menjalankan repo ini dari awal.

## 📋 Prerequisites

- Python 3.8+
- pip
- Git

## ⚡ Quick Setup

### 1. Clone Repository

```bash
git clone <your-repo-url>
cd ai-frontend
```

### 2. Setup Virtual Environment

```bash
# Buat virtual environment
python3 -m venv venv_ai

# Aktifkan virtual environment
# On macOS/Linux:
source venv_ai/bin/activate

# On Windows:
venv_ai\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate Training Data (Opsional)

```bash
# Generate 50 samples untuk start
python generate_training_data.py --num_samples 50
```

### 5. Training Model (Opsional)

```bash
# Training dengan default settings
python train.py --data_dir ./data --epochs 50 --batch_size 8
```

### 6. Gunakan Model

```bash
# Generate HTML dari gambar
python main.py your_image.png
```

## 📁 Struktur File Penting

```
ai-frontend/
├── README.md                 # Dokumentasi utama
├── SETUP.md                  # File ini (setup guide)
├── requirements.txt          # Dependencies
├── config.py                # Konfigurasi
├── main.py                  # Entry point
├── train.py                 # Training script
├── generate_training_data.py # Data generator
├── src/                     # Source code
└── data/                    # Dataset (akan dibuat otomatis)
```

## 🔧 Troubleshooting

### Virtual Environment tidak aktif
```bash
source venv_ai/bin/activate  # Pastikan aktif sebelum install/run
```

### Error: Module not found
```bash
# Pastikan virtual environment aktif
source venv_ai/bin/activate
pip install -r requirements.txt
```

### Error: No data found
```bash
# Generate data training dulu
python generate_training_data.py --num_samples 50
```

## ✅ Checklist Setup

- [ ] Repository di-clone
- [ ] Virtual environment dibuat dan aktif
- [ ] Dependencies terinstall
- [ ] Data training di-generate (opsional)
- [ ] Model di-training (opsional)
- [ ] Test dengan `python main.py image.png`

## 📚 Next Steps

Setelah setup selesai, lihat `README.md` untuk:
- Detail penggunaan
- Training tips
- Programmatic usage
- Troubleshooting lengkap

---

**Setup selesai? Langsung coba dengan `python main.py your_image.png`!** 🎉

