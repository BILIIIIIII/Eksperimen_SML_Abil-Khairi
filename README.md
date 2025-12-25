# Eksperimen SML - Abil Khairi

Proyek akhir kelas **Membangun Sistem Machine Learning (MSML)** dari Dicoding. Proyek ini mencakup eksplorasi, preprocessing, dan otomasi pipeline MLOps menggunakan dataset **Diabetic Retinopathy** 5 kelas.

## Dataset

**Sumber**: [Diabetic Retinopathy Dataset - Kaggle](https://www.kaggle.com/datasets/sachinkumar413/diabetic-retinopathy-dataset)

**Kelas**:
- Healthy (No DR)
- Mild DR
- Moderate DR
- Severe DR
- Proliferative DR

## Tech Stack & Dependencies

| Library | Versi | Kegunaan |
|---------|-------|----------|
| Python | >= 3.13.2 | Runtime (direkomendasikan 3.12.7) |
| Pillow | latest | Image processing & manipulation |
| Pandas | latest | Data manipulation & analysis |
| Scikit-learn | latest | Train-test split, preprocessing |
| Matplotlib | latest | Data visualization |
| Seaborn | latest | Statistical data visualization |
| tqdm | latest | Progress bar untuk loop |
| MLflow | 2.19.0 | Experiment tracking (kriteria selanjutnya) |

### Instalasi

```bash
pip install -r requirements.txt
```

## Struktur Direktori

```
Eksperimen_SML_Abil-Khairi/
├── diabeticRetinophaty_raw/           # Dataset mentah (5 kelas)
├── preprocessing/
│   ├── Eksperimen_Abil-Khairi.ipynb   # Notebook eksplorasi & preprocessing
│   ├── automate_Abil-Khairi.py        # Script otomasi preprocessing
│   └── diabeticRetinophaty_preprocessing/  # Output hasil preprocessing
│       ├── images_train/
│       ├── images_valid/
│       ├── train_index.csv
│       ├── valid_index.csv
│       └── schema.json
├── .github/workflows/
│   └── preprocess.yml                 # GitHub Actions CI workflow
├── requirements.txt
├── .gitignore
└── README.md
```

## Menjalankan Preprocessing

### Manual via Notebook
1. Buka `preprocessing/Eksperimen_Abil-Khairi.ipynb`
2. Run All Cells

### Otomatis via Script
```bash
python preprocessing/automate_Abil-Khairi.py \
  --raw_dir diabeticRetinophaty_raw \
  --out_dir preprocessing/diabeticRetinophaty_preprocessing \
  --img_size 224 --val_ratio 0.2 --seed 42
```

> Jalankan dari root repo agar jalur relatif sesuai.

## GitHub Actions Workflow

Workflow `k1-preprocess` di `.github/workflows/preprocess.yml`:

**Trigger**:
- Push ke branch `main`
- Manual via `workflow_dispatch`

**Steps**:
1. Checkout repo & setup Python 3.12
2. Install dependencies
3. Safety step: buat dummy dataset jika folder raw kosong
4. Jalankan `automate_Abil-Khairi.py`
5. Upload artifact `processed-dataset`

## Output Preprocessing

- `images_train/` - Gambar training (80%)
- `images_valid/` - Gambar validation (20%)
- `train_index.csv` - Index file training
- `valid_index.csv` - Index file validation
- `schema.json` - Metadata preprocessing (labels, img_size, etc)
