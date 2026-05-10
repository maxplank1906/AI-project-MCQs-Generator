from pathlib import Path
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split


def find_file_with_prefix(directory: Path, prefix: str):
    for ext in ('.npz', '.np', '.npy', '.pkl', '.joblib', '.csv', '.json'):
        candidate = directory / f"{prefix}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_array(path: Path):
    if path.suffix in ('.npz', '.np', '.npy'):
        return np.load(str(path))
    if path.suffix in ('.pkl', '.joblib'):
        return joblib.load(str(path))
    if path.suffix == '.csv':
        return pd.read_csv(str(path))
    raise RuntimeError(f"Unsupported data file: {path}")


def load_Xy(processed_dir: Path, raw_dir: Path):
    X_test_path = find_file_with_prefix(processed_dir, 'X_test')
    y_test_path = find_file_with_prefix(processed_dir, 'y_test')
    if X_test_path and y_test_path:
        X = load_array(X_test_path)
        y = load_array(y_test_path)
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.values
        if isinstance(y, (pd.DataFrame, pd.Series)):
            y = y.values.ravel()
        return X, y

    test_path = find_file_with_prefix(processed_dir, 'test')
    if test_path and test_path.suffix == '.npz':
        data = np.load(str(test_path))
        if 'X' in data and 'y' in data:
            return data['X'], data['y']

    raw_train = raw_dir / 'train.csv'
    if raw_train.exists():
        df = pd.read_csv(str(raw_train))
        if df.shape[1] < 2:
            raise RuntimeError('train.csv has insufficient columns')
        if 'label' in df.columns:
            target_col = 'label'
        elif 'target' in df.columns:
            target_col = 'target'
        else:
            target_col = df.columns[-1]
        X = df.drop(columns=[target_col]).to_numpy()
        y = df[target_col].to_numpy()
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_test, y_test

    raise FileNotFoundError('Could not find X_test and y_test in data/processed or fallback train.csv')


def find_models(models_root: Path):
    exts = ('.joblib', '.pkl')
    for path in models_root.rglob('*'):
        if path.suffix.lower() in exts:
            yield path


def plot_confusion(cm, labels, outpath: Path, title: str = 'Confusion Matrix'):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(int(cm[i, j]), 'd'),
                     horizontalalignment='center',
                     color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(outpath), bbox_inches='tight')
    plt.close()


def sanitize_name(p: Path):
    return p.stem.replace(' ', '_').replace('.', '_')


def main():
    root = Path(__file__).resolve().parents[1]
    processed_dir = root / 'data' / 'processed'
    raw_dir = root / 'data' / 'raw'
    models_root = root / 'models'
    static_dir = root / 'static'
    report_dir = root / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)

    try:
        X_test, y_test = load_Xy(processed_dir, raw_dir)
    except Exception as exc:
        print('Error loading test data:', exc)
        return

    metrics = {}
    any_models = False
    for model_path in find_models(models_root):
        any_models = True
        try:
            model = joblib.load(str(model_path))
        except Exception as exc:
            print(f'Failed to load model {model_path}:', exc)
            continue
        name = sanitize_name(model_path)
        entry = {}

        try:
            y_pred = model.predict(X_test)
        except Exception as exc:
            print(f'{name}: prediction failed:', exc)
            continue

        is_classification = True
        try:
            acc = accuracy_score(y_test, y_pred)
        except Exception:
            is_classification = False

        if is_classification:
            entry['accuracy'] = float(accuracy_score(y_test, y_pred))
            entry['f1'] = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            entry['precision'] = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
            entry['recall'] = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
            labels = np.unique(np.concatenate([np.array(y_test).ravel(), np.array(y_pred).ravel()]))
            cm = confusion_matrix(y_test, y_pred, labels=labels)
            entry['confusion_matrix'] = cm.tolist()
            outname = f'confusion_{name}.png'
            if 'model_a' in name.lower() or 'modela' in name.lower():
                outname = 'confusion_modelA.png'
            if 'model_b' in name.lower() or 'modelb' in name.lower():
                outname = 'confusion_modelB.png'
            outpath = static_dir / outname
            plot_confusion(cm, labels.astype(str), outpath, title=f'Confusion: {name}')

        else:
            entry['accuracy'] = None
            entry['f1'] = None
            entry['precision'] = None
            entry['recall'] = None

        if hasattr(model, 'predict'):
            try:
                r2 = r2_score(y_test, y_pred)
                entry['r2'] = float(r2)
            except Exception:
                entry['r2'] = None

        try:
            from sklearn.cluster import KMeans
            if isinstance(model, KMeans):
                labels_cluster = model.predict(X_test)
                entry['silhouette'] = float(silhouette_score(X_test, labels_cluster))
        except Exception:
            pass

        metrics[name] = entry

    if not any_models:
        print('No saved models found under', models_root)

    header = f"{'Model':30} | {'Accuracy':8} | {'F1':6} | {'Precision':9} | {'Recall':6}"
    print(header)
    print('-' * len(header))
    for name, vals in metrics.items():
        acc = f"{vals.get('accuracy'):.4f}" if vals.get('accuracy') is not None else 'N/A'
        f1v = f"{vals.get('f1'):.4f}" if vals.get('f1') is not None else 'N/A'
        prec = f"{vals.get('precision'):.4f}" if vals.get('precision') is not None else 'N/A'
        rec = f"{vals.get('recall'):.4f}" if vals.get('recall') is not None else 'N/A'
        print(f"{name:30} | {acc:8} | {f1v:6} | {prec:9} | {rec:6}")

    for name, vals in metrics.items():
        if vals.get('r2') is not None:
            print(f"R2 for {name}: {vals['r2']:.4f}")
        if vals.get('silhouette') is not None:
            print(f"Silhouette for {name}: {vals['silhouette']:.4f}")

    out_metrics = report_dir / 'metrics.json'
    with open(out_metrics, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2)
    print('Saved metrics to', out_metrics)

    # Also publish dashboard-friendly metrics
    dash_dir = root / 'models' / 'dashboard'
    dash_dir.mkdir(parents=True, exist_ok=True)
    model_a_path = dash_dir / 'model_a_metrics.json'
    model_b_path = dash_dir / 'model_b_metrics.json'

    # write model_a if present
    for name, vals in metrics.items():
        lname = name.lower()
        if 'model_a' in lname or 'modela' in lname:
            try:
                with open(model_a_path, 'w', encoding='utf-8') as fh:
                    json.dump(vals, fh, indent=2)
            except Exception:
                pass
        if 'model_b' in lname or 'modelb' in lname:
            try:
                with open(model_b_path, 'w', encoding='utf-8') as fh:
                    json.dump(vals, fh, indent=2)
            except Exception:
                pass

    # If model_a confusion matrix available, save static/confusion.png for dashboard
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        cm_val = None
        for vals in metrics.values():
            if isinstance(vals.get('confusion_matrix'), list):
                cm_val = np.array(vals.get('confusion_matrix'))
                break
        if cm_val is not None:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(cm_val, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted label')
            ax.set_ylabel('True label')
            fig.tight_layout()
            out_png = static_dir / 'confusion.png'
            out_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_png, dpi=120)
            plt.close(fig)
    except Exception:
        pass


if __name__ == '__main__':
    main()
