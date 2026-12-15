import os
import argparse
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


# ============================================================
# FUNGSI 1: LOAD DATASET
# ============================================================
def load_data(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {filepath}")
    data = pd.read_csv(filepath)
    print(f"[1/8] Dataset dimuat dari {filepath} | Shape awal: {data.shape}")
    return data


# ============================================================
# FUNGSI 2: DROP KOLOM TIDAK RELEVAN
# ============================================================
def drop_irrelevant_columns(data: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    if columns is None:
        columns = ["customerID"]

    cols_exist = [c for c in columns if c in data.columns]
    data = data.drop(columns=cols_exist)
    print(f"[2/8] Kolom dihapus: {cols_exist} | Shape: {data.shape}")
    return data


# ============================================================
# FUNGSI 3: TANGANI MISSING VALUES
# ============================================================
def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    missing_tc = data["TotalCharges"].isnull().sum()
    data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())
    print(f"[3/8] Missing values pada TotalCharges ({missing_tc}) diimputasi dengan median.")
    return data


# ============================================================
# FUNGSI 4: HAPUS DATA DUPLIKAT
# ============================================================
def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    before = data.shape[0]
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"[4/8] Data duplikat dihapus: {before - data.shape[0]} baris | Shape: {data.shape}")
    return data


# ============================================================
# FUNGSI 5: DETEKSI & TANGANI OUTLIER (IQR Capping)
# ============================================================
def handle_outliers(data: pd.DataFrame, num_features: list = None) -> pd.DataFrame:
    if num_features is None:
        num_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    print("[5/8] Penanganan outlier (IQR Capping):")
    for col in num_features:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((data[col] < lower) | (data[col] > upper)).sum()
        data[col] = data[col].clip(lower=lower, upper=upper)
        print(f"      - {col}: {outliers} outlier di-cap")
    return data


# ============================================================
# FUNGSI 6: BINNING FITUR TENURE
# ============================================================
def apply_binning(data: pd.DataFrame) -> pd.DataFrame:
    tenure_bins = [-1, 12, 24, 48, 72]
    tenure_labels = [0, 1, 2, 3]
    data["TenureGroup"] = pd.cut(
        data["tenure"], bins=tenure_bins, labels=tenure_labels
    ).astype(int)
    print("[6/8] Binning tenure selesai -> kolom 'TenureGroup' ditambahkan.")
    return data


# ============================================================
# FUNGSI 7: ENCODING DATA KATEGORIKAL
# ============================================================
def encode_categorical(data: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    if target_col in data.columns and not pd.api.types.is_numeric_dtype(data[target_col]):
        data[target_col] = data[target_col].map({"Yes": 1, "No": 0})

    cat_cols = data.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]
    data = pd.get_dummies(data, columns=cat_cols, drop_first=True, dtype=int)
    print(f"[7/8] Encoding selesai untuk {len(cat_cols)} kolom kategorikal | Shape: {data.shape}")
    return data

# ============================================================
# FUNGSI 8: SPLIT DATA & NORMALISASI
# ============================================================
def split_and_normalize(
    data: pd.DataFrame,
    num_features: list = None,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
):
    if num_features is None:
        num_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    X = data.drop(columns=[target_col])
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = MinMaxScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_test[num_features] = scaler.transform(X_test[num_features])

    print(f"[8/8] Split & Normalisasi selesai -> X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ============================================================
# SIMPAN HASIL PREPROCESSING
# ============================================================
def save_data(X_train, X_test, y_train, y_test, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = os.path.join(output_dir, "train_clean.csv")
    test_path = os.path.join(output_dir, "test_clean.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Dataset bersih tersimpan di:\n  - {train_path}\n  - {test_path}")


# ============================================================
# FUNGSI UTAMA: run_preprocessing()
# ============================================================
def run_preprocessing(
    filepath: str,
    output_dir: str,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
):
    print("=" * 55)
    print("  AUTOMATE PREPROCESSING - Juanda Harefa")
    print("=" * 55)

    num_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    data = load_data(filepath)
    data = drop_irrelevant_columns(data)
    data = handle_missing_values(data)
    data = remove_duplicates(data)
    data = handle_outliers(data, num_features=num_features)
    data = apply_binning(data)
    data = encode_categorical(data, target_col=target_col)
    X_train, X_test, y_train, y_test = split_and_normalize(
        data,
        num_features=num_features,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
    )
    save_data(X_train, X_test, y_train, y_test, output_dir)

    print("=" * 55)
    print("  PREPROCESSING SELESAI! Data siap dilatih.")
    print("=" * 55)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(
        base_dir, "..", "telco_churn_raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )
    default_output = os.path.join(base_dir, "telco_churn_preprocessing")

    parser = argparse.ArgumentParser(description="Automated Preprocessing Telco Customer Churn")
    parser.add_argument("--input", type=str, default=default_input, help="Path dataset mentah")
    parser.add_argument("--output", type=str, default=default_output, help="Folder output dataset bersih")
    args = parser.parse_args()

    run_preprocessing(filepath=args.input, output_dir=args.output)
