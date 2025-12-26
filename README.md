# Vision-to-Code AI System

Sistem AI lengkap untuk mengkonversi gambar desain UI menjadi kode HTML menggunakan Tailwind CSS. **Termasuk model vision yang bisa dilatih dari awal!**

## 🎯 Fitur Utama

✅ **Model Vision yang Bisa Dilatih** - Arsitektur PyTorch dengan CNN backbone + Transformer  
✅ **Training Pipeline Lengkap** - Script training, evaluasi, dan monitoring  
✅ **Data Generator** - Generate synthetic training data otomatis  
✅ **End-to-End Pipeline** - Dari gambar langsung ke HTML  
✅ **Custom Model Integration** - Framework untuk integrasi model custom

## 📋 Alur Kerja

```
Vision → Structured Layout → Code
```

1. **Vision**: Model vision menganalisis gambar UI (dengan model yang bisa dilatih)
2. **Structured Layout**: Ekstraksi layout menjadi JSON terstruktur
3. **Code**: Generasi kode HTML + Tailwind CSS

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone repository
git clone <your-repo-url>
cd ai-frontend

# Buat virtual environment (recommended)
python3 -m venv venv_ai
source venv_ai/bin/activate  # On Windows: venv_ai\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Training Data (Opsional)

Untuk melatih model, Anda perlu data training. Gunakan script generator:

```bash
# Generate 50 samples (recommended untuk start)
python generate_training_data.py --num_samples 50

# Generate 100+ samples (untuk hasil lebih baik)
python generate_training_data.py --num_samples 100

# Generate 200+ samples (untuk production)
python generate_training_data.py --num_samples 200
```

Data akan tersimpan di:
- `data/train/images/` - Gambar UI designs
- `data/train/annotations/` - JSON annotations

### 3. Training Model

```bash
# Training dengan 50 epochs (standard)
python train.py --data_dir ./data --epochs 50 --batch_size 8

# Training dengan 100 epochs (untuk hasil lebih baik)
python train.py --data_dir ./data --epochs 100 --batch_size 8

# Training dengan batch size lebih besar (jika memory cukup)
python train.py --data_dir ./data --epochs 50 --batch_size 16
```

Model checkpoint akan tersimpan di `checkpoints/`:
- `checkpoints/final_model.pt` - Model terakhir
- `checkpoints/checkpoint_epoch_*.pt` - Checkpoint per epoch

### 4. Menggunakan Model

```bash
# Generate HTML dari gambar
python main.py your_image.png

# Output akan tersimpan di output/
# - your_image.html
# - your_image_layout.json
```

## 📁 Struktur Proyek

```
ai-frontend/
├── src/
│   ├── vision/              # Interface dan implementasi model vision
│   │   ├── base_model.py        # Abstract base class
│   │   └── custom_model.py      # Implementasi model (sudah terintegrasi)
│   ├── models/              # Arsitektur model untuk training
│   │   └── vision_model.py      # VisionToLayoutModel architecture
│   ├── dataset/             # Dataset utilities
│   │   └── ui_dataset.py        # Dataset class untuk training
│   ├── training/            # Training utilities
│   │   ├── trainer.py           # Training script
│   │   └── evaluator.py         # Evaluation utilities
│   ├── layout/              # Ekstraksi layout
│   │   ├── extractor.py
│   │   ├── simple_extractor.py
│   │   └── advanced_extractor.py
│   ├── code/                # Generasi kode
│   │   └── generator.py
│   └── pipeline.py          # Pipeline utama
├── train.py                 # Script training utama
├── generate_training_data.py # Generator data training
├── setup_training_data.py   # Utility untuk setup dataset
├── prepare_dataset.py       # Utility untuk prepare dataset
├── main.py                  # Entry point
├── config.py               # Konfigurasi
├── checkpoints/             # Model checkpoints (setelah training)
├── data/                    # Dataset directory
│   ├── train/
│   │   ├── images/
│   │   └── annotations/
│   ├── val/
│   └── test/
└── output/                  # Output HTML dan JSON
```

## 🔧 Konfigurasi

Edit `config.py` untuk mengkonfigurasi:

```python
# Path ke model yang sudah dilatih
VISION_MODEL_PATH = "./checkpoints/final_model.pt"

# Device untuk inference
DEVICE = "cpu"  # atau "cuda" jika ada GPU

# Output directory
OUTPUT_DIR = "./output"
```

## 📊 Dataset Format

Dataset harus mengikuti struktur berikut:

```
data/train/
├── images/
│   ├── ui_design_0000.png
│   ├── ui_design_0001.png
│   └── ...
└── annotations/
    ├── ui_design_0000.json
    ├── ui_design_0001.json
    └── ...
```

Format annotation JSON:

```json
{
  "viewport": {
    "width": 1920,
    "height": 1080
  },
  "sections": [
    {
      "id": "header",
      "type": "header",
      "position": {"x": 0, "y": 0, "width": 1920, "height": 200},
      "background": {"color": "#2F80ED"},
      "components": [
        {
          "id": "button",
          "type": "button",
          "content": "Login",
          "position": {"x": 50, "y": 50, "width": 100, "height": 40},
          "styles": {
            "backgroundColor": "#2F80ED",
            "color": "#FFFFFF",
            "borderRadius": "rounded"
          }
        }
      ]
    }
  ],
  "colorPalette": {
    "primary": "#2F80ED",
    "white": "#FFFFFF"
  },
  "typography": {
    "title": {"size": "text-2xl", "weight": "bold"}
  }
}
```

## 🎓 Training Tips

1. **Mulai dengan 50 samples** - Test dulu apakah training berjalan
2. **Monitor loss** - Jika loss tidak turun, mungkin perlu lebih banyak data
3. **Increment gradually** - 50 → 100 → 200 samples
4. **Epochs vs Data** - `epochs` adalah jumlah iterasi, bukan jumlah data. Dengan 200 data tetap bisa pakai `epochs 50`, atau naikkan ke `epochs 100` untuk hasil lebih baik

### Expected Results

- **50 samples**: Baseline improvement
- **100 samples**: 65-75% accuracy
- **200+ samples**: 75%+ accuracy

## 💻 Programmatic Usage

```python
from src.vision.custom_model import CustomVisionModel
from src.pipeline import VisionToCodePipeline

# Initialize model
vision_model = CustomVisionModel()
vision_model.load_model("./checkpoints/final_model.pt", device="cpu")

# Create pipeline
pipeline = VisionToCodePipeline(vision_model)

# Process image
results = pipeline.process("your_image.png", output_name="result")
print(f"HTML: {results['html']}")
print(f"Layout: {results['layout']}")
```

## 🔍 Troubleshooting

### Error: "each element in list of batch should be of equal size"
- **Fix**: Sudah diperbaiki dengan custom collate function. Pastikan menggunakan versi terbaru.

### Error: "num_samples=0"
- **Fix**: Pastikan data training ada di `data/train/images/` dan `data/train/annotations/`

### Model tidak menggunakan gambar baru
- **Fix**: Pastikan `config.py` mengarah ke checkpoint yang benar (`./checkpoints/final_model.pt`)

## 📦 Dependencies

Lihat `requirements.txt` untuk daftar lengkap dependencies.

Main dependencies:
- `torch>=2.0.0` - PyTorch untuk model
- `torchvision>=0.15.0` - Vision utilities
- `pillow>=10.0.0` - Image processing
- `transformers>=4.30.0` - Transformer models

## 📝 License

[Your License Here]

## 🤝 Contributing

[Your Contributing Guidelines Here]

## 📧 Contact

[Your Contact Info Here]
