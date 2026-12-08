"""
Script pelatihan dan evaluasi model klasifikasi pesan berbahasa Indonesia:
- 0 -> Ham (Normal)
- 1 -> Phishing (Penipuan / Fraud / Smishing)
- 2 -> Spam (Promo / Iklan massal)

Mendukung:
1. Satu file CSV lokal:
   python -m ml.train --data-path data/dataset_sms_spam_v1.csv
2. Penggabungan otomatis semua file CSV di folder data/ (untuk memperbanyak data latih):
   python -m ml.train --data-dir data/
3. Unduh otomatis dataset Kaggle Bahasa Indonesia via kagglehub:
   python -m ml.train --kagglehub
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from ml.preprocessing import clean_text

LABEL_MAP: Dict[int, str] = {
    0: "Ham",
    1: "Phishing",
    2: "Spam",
}

TEXT_COL_CANDIDATES = [
    "teks", "text", "pesan", "message", "sms", "email", "body", "content", "kalimat"
]
LABEL_COL_CANDIDATES = [
    "label", "kategori", "category", "kelas", "class", "target", "type", "spam_ham_label"
]

# Pemetaan fleksibel untuk berbagai variasi label Bahasa Indonesia & Inggris
STRING_LABEL_MAPPING: Dict[str, int] = {
    # Label Ham (Aman)
    "0": 0, "ham": 0, "normal": 0, "aman": 0, "legitimate": 0, "non-spam": 0, "bukan spam": 0,
    "forum": 0, "social_media": 0, "updates": 0, 
    
    # Label Phishing (Penipuan)
    "1": 1, "phish": 1, "phishing": 1, "smishing": 1, "penipuan": 1, "fraud": 1, "scam": 1,
    "verify_code": 1, 
    
    # Label Spam (Promo/Iklan)
    "2": 2, "spam": 2, "promo": 2, "promosi": 2, "iklan": 2,
    "promotions": 2, 
}


def download_indonesian_kagglehub() -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub belum terpasang. Jalankan: pip install kagglehub"
        ) from exc

    dataset_dir = Path(
        kagglehub.dataset_download("gevabriel/indonesian-sms-spam")
    )
    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Tidak ditemukan file .csv di folder unduhan Kaggle: {dataset_dir}"
        )
    return csv_files[0]


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    lower_cols = {c.lower().strip(): c for c in df.columns}

    text_col = next(
        (lower_cols[c] for c in TEXT_COL_CANDIDATES if c in lower_cols), None
    )
    label_col = next(
        (lower_cols[c] for c in LABEL_COL_CANDIDATES if c in lower_cols), None
    )

    if text_col and label_col:
        return text_col, label_col

    if len(df.columns) == 2:
        col_a, col_b = df.columns[0], df.columns[1]
        if pd.api.types.is_numeric_dtype(df[col_a]) and not pd.api.types.is_numeric_dtype(df[col_b]):
            return col_b, col_a
        return col_a, col_b

    raise ValueError(
        f"Gagal mendeteksi kolom teks & label secara otomatis. Kolom tersedia: {list(df.columns)}"
    )


def normalize_labels(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(int)
        invalid = set(vals.unique()) - {0, 1, 2}
        if invalid:
            raise ValueError(f"Label numerik harus 0, 1, atau 2. Ditemukan: {invalid}")
        return vals

    normalized = series.astype(str).str.lower().str.strip().map(STRING_LABEL_MAPPING)
    if normalized.isna().any():
        unknown = series[normalized.isna()].unique()[:5]
        raise ValueError(
            f"Ditemukan label tidak dikenal: {unknown}. "
            "Gunakan label: 0/ham/normal, 1/phishing/penipuan/fraud, atau 2/spam/promo."
        )
    return normalized.astype(int)


def load_single_csv(csv_path: Path) -> pd.DataFrame:
    print(f"[INFO] Membaca dataset dari: {csv_path}")
    df = pd.read_csv(csv_path)
    text_col, label_col = detect_columns(df)
    print(f"[INFO] Kolom terdeteksi -> teks: '{text_col}', label: '{label_col}'")

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = normalize_labels(df["label"])
    df = df[df["text"].str.strip().str.len() > 0]
    return df


def load_datasets(
    csv_paths: List[Path],
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    frames = [load_single_csv(p) for p in csv_paths]
    df = pd.concat(frames, ignore_index=True)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if before_dedup != len(df):
        print(f"[INFO] Menghapus {before_dedup - len(df):,} baris duplikat.")

    if sample_size and sample_size < len(df):
        print(f"[INFO] Mengambil sampel terstratifikasi sebanyak {sample_size:,} baris...")
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["label"],
            random_state=42,
        )
        df = df.reset_index(drop=True)

    print(f"[INFO] Total data siap latih/uji: {len(df):,} baris")
    dist = df["label"].value_counts().sort_index().to_dict()
    print("[INFO] Distribusi kelas:", {LABEL_MAP.get(k, str(k)): int(v) for k, v in dist.items()})

    if len(dist) < 2:
        raise ValueError("Dataset harus memiliki minimal 2 kelas berbeda untuk pelatihan.")
    return df


def build_pipeline(max_features: int = 80_000) -> Pipeline:
    """
    Menggabungkan Word N-gram (1,2) dan Char-WB N-gram (3,5) agar model tetap tangguh
    menghadapi singkatan SMS/WA Bahasa Indonesia (mis. 'dgn', 'yg', 'trf', 'rek', 'hub').
    """
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_features // 2,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.5,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_evaluate(
    csv_paths: List[Path],
    model_out: Path,
    metrics_out: Path,
    dataset_label: str,
    test_size: float = 0.2,
    sample_size: Optional[int] = None,
    max_features: int = 80_000,
) -> None:
    df = load_datasets(csv_paths, sample_size=sample_size)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        stratify=df["label"],
        random_state=42,
    )

    print(f"[INFO] Melatih model (train={len(X_train):,}, test={len(X_test):,})...")
    pipeline = build_pipeline(max_features=max_features)
    pipeline.fit(X_train, y_train)

    print("[INFO] Mengevaluasi model pada data uji...")
    y_pred = pipeline.predict(X_test)

    present_labels = sorted(df["label"].unique().tolist())
    present_names = [LABEL_MAP[i] for i in present_labels]

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
    )
    cm = confusion_matrix(y_test, y_pred, labels=present_labels).tolist()

    print("\n=== HASIL EVALUASI ===")
    print(f"Accuracy    : {acc:.4f}")
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=present_labels,
            target_names=present_names,
        )
    )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": pipeline,
        "label_map": LABEL_MAP,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, model_out, compress=3)
    print(f"[INFO] Model disimpan ke: {model_out}")

    metrics_payload = {
        "dataset": dataset_label,
        "source_files": [p.name for p in csv_paths],
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "classification_report": report,
        "confusion_matrix": {
            "labels": present_names,
            "matrix": cm,
        },
        "trained_at": artifact["trained_at"],
    }
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[INFO] Metrik evaluasi disimpan ke: {metrics_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih model klasifikasi Ham, Phishing/Penipuan, dan Spam/Promo Bahasa Indonesia."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path ke satu file CSV dataset (mis. data/dataset_sms_spam_v1.csv).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Folder berisi beberapa file CSV untuk digabungkan sekaligus (mis. data/).",
    )
    parser.add_argument(
        "--kagglehub",
        action="store_true",
        help="Unduh dataset Bahasa Indonesia dari Kaggle via kagglehub.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("models/classifier.joblib"),
        help="Lokasi penyimpanan model terlatih.",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("models/model_metrics.json"),
        help="Lokasi penyimpanan hasil metrik evaluasi.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporsi data uji (default: 0.2 = 20%%).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Opsional: batasi jumlah sampel untuk pelatihan cepat.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=80_000,
        help="Jumlah maksimum fitur TF-IDF kata (default: 80000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.kagglehub:
        csv_paths = [download_indonesian_kagglehub()]
        dataset_label = "gevabriel/indonesian-sms-spam (Bahasa Indonesia)"
    elif args.data_dir is not None:
        if not args.data_dir.exists():
            raise FileNotFoundError(f"Folder tidak ditemukan: {args.data_dir}")
        csv_paths = sorted(args.data_dir.glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"Tidak ada file .csv di folder: {args.data_dir}")
        dataset_label = f"Gabungan {len(csv_paths)} dataset CSV Bahasa Indonesia"
    else:
        target_path = args.data_path or Path("data/dataset_sms_spam_v1.csv")
        if not target_path.exists():
            raise FileNotFoundError(
                f"File dataset tidak ditemukan di '{target_path}'. "
                "Letakkan file CSV di folder data/, gunakan --data-dir data/, atau --kagglehub."
            )
        csv_paths = [target_path]
        dataset_label = target_path.name

    train_and_evaluate(
        csv_paths=csv_paths,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
        dataset_label=dataset_label,
        test_size=args.test_size,
        sample_size=args.sample_size,
        max_features=args.max_features,
    )
