"""YOLOv10 vs YOLO11: agricultural UAV object-detection experiment.

Place this script NEXT TO Datasets/ (Label Studio 'YOLO with Images' export):
  project/YOLO10_YOLO11_Agricultural_UAV.py
  project/Datasets/images/*.{jpg,png,tif,...}
  project/Datasets/labels/*.txt
  project/Datasets/classes.txt  (or classes; notes.json fallback)

Requires: pip install -U ultralytics torch opencv-python matplotlib pyyaml
Commands:
  python YOLO10_YOLO11_Agricultural_UAV.py --mode compare
  python YOLO10_YOLO11_Agricultural_UAV.py --mode compare --models yolov10s,yolo11s --epochs 100 --imgsz 1024
  python YOLO10_YOLO11_Agricultural_UAV.py --mode images --model YOLO_Comparison/yolo11n/weights/best.pt
  python YOLO10_YOLO11_Agricultural_UAV.py --mode live --model YOLO_Comparison/yolo11n/weights/best.pt
  python YOLO10_YOLO11_Agricultural_UAV.py --mode extract --source dataset/images --checkpoint yolov10s=PATH_TO_V10_BEST.PT --checkpoint yolo11s=PATH_TO_V11_BEST.PT
  python YOLO10_YOLO11_Agricultural_UAV.py --gui

Important: This script is for YOLO DETECTION labels with five columns:
   class_id x_center y_center width height (normalized 0..1).
Polygon segmentation / oriented bounding box exports need another pipeline.
True crop *area* (m2) cannot be calculated from detection boxes alone.
Extraction supports box area from projected GeoTIFF maps; boxes are NOT field boundaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
VALID_MODELS = {'yolov10n', 'yolov10s', 'yolov10m', 'yolov10b', 'yolov10l', 'yolov10x',
                'yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'yolo11x'}


def discover_class_names(dataset: Path) -> list[str]:
    for filename in ('classes.txt', 'classes'):
        path = dataset / filename
        if path.is_file():
            values = [line.strip().lstrip('\ufeff') for line in path.read_text(encoding='utf-8-sig').splitlines()]
            values = [v for v in values if v and not v.startswith('#')]
            if values:
                return values
    notes = dataset / 'notes.json'
    if notes.exists():
        data = json.loads(notes.read_text(encoding='utf-8-sig'))
        for key in ('categories', 'classes', 'labels'):
            items = data.get(key) if isinstance(data, dict) else None
            if isinstance(items, list) and items:
                result = [str(x.get('name', x.get('label', '')) if isinstance(x, dict) else x)
                          for x in items]
                if all(result):
                    return result
    raise FileNotFoundError(f'Class names missing: expected {dataset / "classes.txt"}, classes, or supported notes.json')


def collect_images(dataset: Path) -> list[Path]:
    image_dir = dataset / 'images'
    if not image_dir.is_dir():
        raise FileNotFoundError(f'Missing image directory: {image_dir}')
    images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f'No readable image file extensions found in {image_dir}')
    return images


def label_for(dataset: Path, image: Path) -> Path:
    relative = image.relative_to(dataset / 'images')
    return (dataset / 'labels' / relative).with_suffix('.txt')


def validate_dataset(dataset: Path) -> tuple[list[str], list[Path], dict[str, object]]:
    names = discover_class_names(dataset)
    images = collect_images(dataset)
    if not (dataset / 'labels').is_dir():
        raise FileNotFoundError(f'Missing labels folder: {dataset / "labels"}')
    counts = Counter()
    missing = []
    empty = 0
    for img in images:
        label = label_for(dataset, img)
        if not label.exists():
            missing.append(str(img.relative_to(dataset)))
            continue
        lines = label.read_text(encoding='utf-8-sig').splitlines()
        if not any(x.strip() for x in lines):
            empty += 1
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f'{label}:{i}: expected FIVE numbers for detection, got {len(parts)}. '
                                 'Polygon/OBB exports cannot be trained with this detection script.')
            try:
                numbers = [float(v) for v in parts]
            except ValueError as exc:
                raise ValueError(f'{label}:{i}: non-numeric annotation') from exc
            cls = numbers[0]
            if not math.isfinite(cls) or not cls.is_integer() or not (0 <= cls < len(names)):
                raise ValueError(f'{label}:{i}: class id {cls} outside 0..{len(names)-1}')
            x, y, w, h = numbers[1:]
            if not all(math.isfinite(v) for v in (x, y, w, h)) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f'{label}:{i}: invalid normalized detection box')
            if x-w/2 < -1e-3 or x+w/2 > 1+1e-3 or y-h/2 < -1e-3 or y+h/2 > 1+1e-3:
                raise ValueError(f'{label}:{i}: bounding box outside image')
            counts[int(cls)] += 1
    if missing:
        raise ValueError(f'{len(missing)} images have no matching label file. '
                         'Create empty label files ONLY for verified negative images. '
                         f'Examples: {missing[:5]}')
    if not counts:
        raise ValueError('No annotations found. Train only after valid object annotations are present.')
    return names, images, {'image_count': len(images), 'empty_label_images': empty,
                           'objects_by_class': {names[i]: counts[i] for i in range(len(names))}}


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_split(dataset: Path, output: Path, seed: int, train_frac: float, val_frac: float,
                  resplit: bool = False) -> tuple[Path, list[str], dict]:
    names, images, audit = validate_dataset(dataset)
    if len(images) < 7:
        raise ValueError('At least seven images required to form nonempty train/val/test partitions.')
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError('Require train fraction >0, val fraction >0, and train+val <1.')
    split_dir = output / 'dataset_split'
    manifest = split_dir / 'split_manifest.json'
    source_paths = {str(p.relative_to(dataset / 'images')): p for p in images}
    if manifest.exists() and not resplit:
        old = json.loads(manifest.read_text(encoding='utf-8'))
        if old['dataset_path'] != str(dataset.resolve()) or old['classes'] != names or set(old['assignments']) != set(source_paths):
            raise ValueError('The dataset differs from the saved split. Use --resplit deliberately to recreate it.')
        assignments = old['assignments']
        if not all((split_dir / 'images' / part / Path(rel)).exists() and
                   (split_dir / 'labels' / part / Path(rel).with_suffix('.txt')).exists()
                   for rel, part in assignments.items()):
            raise ValueError('Existing split is incomplete. Use --resplit to rebuild it.')
    else:
        if split_dir.exists():
            shutil.rmtree(split_dir)
        keys = sorted(source_paths)
        random.Random(seed).shuffle(keys)
        n = len(keys)
        ntrain = max(1, int(n * train_frac))
        nval = max(1, int(n * val_frac))
        if ntrain + nval >= n:
            ntrain, nval = n-2, 1
        assignments = {key: ('train' if i < ntrain else 'val' if i < ntrain+nval else 'test')
                       for i, key in enumerate(keys)}
        for rel, split in assignments.items():
            source_img = source_paths[rel]
            dst_img = split_dir / 'images' / split / rel
            dst_label = (split_dir / 'labels' / split / rel).with_suffix('.txt')
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_img, dst_img)
            shutil.copy2(label_for(dataset, source_img), dst_label)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({'dataset_path': str(dataset.resolve()), 'seed': seed,
                                        'classes': names, 'assignments': assignments}, indent=2), encoding='utf-8')
    yaml_path = split_dir / 'data.yaml'
    yaml_path.write_text(yaml.safe_dump({'path': str(split_dir.resolve()),
                                         'train': 'images/train', 'val': 'images/val',
                                         'test': 'images/test',
                                         'names': {i: name for i, name in enumerate(names)}},
                                        sort_keys=False, allow_unicode=True), encoding='utf-8')
    summary = {'source_audit': audit, 'split_counts': dict(Counter(assignments.values())),
               'classes': names, 'split_manifest': str(manifest)}
    (output / 'dataset_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Dataset:', summary)
    print('CAUTION: Images/tiles from the same UAV flight, plot or orthomosaic should be grouped by source '
          'before splitting for a publishable independent test. Random image splits can leak spatial information.')
    return yaml_path, names, summary


def detection_metrics(metrics, model_name: str, split: str) -> tuple[dict, list[dict]]:
    box = metrics.box
    precision, recall = float(box.mp), float(box.mr)
    row = {'model': model_name, 'split': split, 'precision': precision,
           'recall': recall, 'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.0,
           'mAP50': float(box.map50), 'mAP50_95': float(box.map)}
    class_rows = []
    class_indices = list(getattr(box, 'ap_class_index', []))
    class_p = np.asarray(getattr(box, 'p', []))
    class_r = np.asarray(getattr(box, 'r', []))
    class_ap50 = np.asarray(getattr(box, 'ap50', []))
    class_ap = np.asarray(getattr(box, 'ap', []))
    for j, class_id in enumerate(class_indices):
        p = float(class_p[j])
        r = float(class_r[j])
        class_rows.append({'model': model_name, 'split': split, 'class_id': int(class_id),
                           'class_name': metrics.names[int(class_id)], 'precision': p,
                           'recall': r, 'f1': 2*p*r/(p+r) if p+r else 0.0,
                           'mAP50': float(class_ap50[j]), 'mAP50_95': float(class_ap[j])})
    return row, class_rows


def benchmark_inference(model: YOLO, image_paths: list[Path], imgsz: int, device, warmup: int = 3) -> dict:
    # Shared image list, same hardware, same input resolution, measured end-to-end predict call.
    sample = image_paths[:min(30, len(image_paths))]
    if not sample:
        return {'latency_ms_per_image': None, 'fps': None, 'benchmark_images': 0}
    for _ in range(warmup):
        model.predict(source=str(sample[0]), imgsz=imgsz, device=device, conf=0.25, verbose=False)
    start = time.perf_counter()
    for p in sample:
        model.predict(source=str(p), imgsz=imgsz, device=device, conf=0.25, verbose=False)
    duration = time.perf_counter() - start
    return {'latency_ms_per_image': 1000*duration/len(sample),
            'fps': len(sample)/duration if duration else None, 'benchmark_images': len(sample)}


def save_comparison_chart(rows: list[dict], path: Path):
    if not rows:
        return
    fields = ['precision', 'recall', 'f1', 'mAP50', 'mAP50_95']
    x = np.arange(len(fields))
    width = 0.8/len(rows)
    fig, ax = plt.subplots(figsize=(10, 5.3))
    for i, row in enumerate(rows):
        vals = [row[k] for k in fields]
        ax.bar(x - 0.4 + width*(i+0.5), vals, width, label=row['model'],
               edgecolor='black', linewidth=0.5, hatch=['', '//', 'xx', '..'][i%4])
    ax.set_xticks(x, ['Precision', 'Recall', 'F1', 'mAP50', 'mAP50–95'])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Test-set score')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_comparison(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_yaml, classes, summary = prepare_split(Path(args.dataset).resolve(), output, args.seed,
                                                 args.train_ratio, args.val_ratio, args.resplit)
    models = [v.strip().removesuffix('.pt') for v in args.models.split(',') if v.strip()]
    if not models or any(m not in VALID_MODELS for m in models):
        raise ValueError(f'--models must be comma-separated model stems from: {sorted(VALID_MODELS)}')
    if len(set(models)) != len(models):
        raise ValueError('Model names in --models must be unique.')
    test_images = sorted(p for p in (data_yaml.parent / 'images' / 'test').rglob('*')
                         if p.suffix.lower() in IMAGE_EXTS)
    rows, per_class = [], []
    for model_name in models:
        run_dir = output / model_name
        best = run_dir / 'weights' / 'best.pt'
        if args.skip_train:
            if not best.is_file():
                raise FileNotFoundError(f'--skip-train specified but checkpoint not found: {best}')
        else:
            print(f'\nTRAINING {model_name} with {len(classes)} classes')
            model = YOLO(f'{model_name}.pt')  # COCO pretrained initialization, fine-tuned on UAV labels
            model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz,
                        batch=args.batch, device=args.device, workers=args.workers,
                        seed=args.seed, deterministic=True,
                        project=str(output), name=model_name, exist_ok=True,
                        plots=True, patience=args.patience)
            if not best.is_file():
                raise FileNotFoundError(f'Model did not produce best.pt: {best}')
        model = YOLO(str(best))
        print(f'\nTEST VALIDATION {model_name} (held-out test split)')
        metrics = model.val(data=str(data_yaml), split='test', imgsz=args.imgsz,
                            batch=args.batch, device=args.device, workers=args.workers,
                            project=str(output / 'test_evaluation'), name=model_name,
                            exist_ok=True, plots=True, verbose=False)
        row, class_rows = detection_metrics(metrics, model_name, 'test')
        row.update(benchmark_inference(model, test_images, args.imgsz, args.device))
        row['weights'] = str(best)
        rows.append(row)
        per_class.extend(class_rows)
        print('TEST:', row)
        if args.save_predictions:
            predict_images(model, test_images, output / 'test_predictions' / model_name,
                           args.conf, args.imgsz, args.device)
    summary_fields = ['model', 'split', 'precision', 'recall', 'f1', 'mAP50', 'mAP50_95',
                      'latency_ms_per_image', 'fps', 'benchmark_images', 'weights']
    class_fields = ['model', 'split', 'class_id', 'class_name', 'precision', 'recall',
                    'f1', 'mAP50', 'mAP50_95']
    write_csv(output / 'model_comparison.csv', summary_fields, rows)
    write_csv(output / 'per_class_metrics.csv', class_fields, per_class)
    save_comparison_chart(rows, output / 'model_comparison.png')
    print('\nCompleted. Test metrics: ', output / 'model_comparison.csv')
    print('Per-class metrics: ', output / 'per_class_metrics.csv')
    print('Test score figure: ', output / 'model_comparison.png')


def predict_images(model: YOLO, image_paths: list[Path], output: Path, conf: float,
                   imgsz: int, device):
    output.mkdir(parents=True, exist_ok=True)
    per_image = []
    total = Counter()
    for p in image_paths:
        result = model.predict(source=str(p), conf=conf, imgsz=imgsz,
                               device=device, verbose=False)[0]
        classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
        counts = Counter(str(result.names[int(c)]) for c in classes)
        total.update(counts)
        for class_name, count in sorted(counts.items()):
            per_image.append({'image': str(p), 'class_name': class_name, 'count': count})
        # Include image even if no objects were detected.
        if not counts:
            per_image.append({'image': str(p), 'class_name': '', 'count': 0})
        # Unique path name across folders, no accidental image overwrite.
        filename = f'{len(per_image):06d}_{p.stem}.jpg'
        cv2.imwrite(str(output / filename), result.plot())
    write_csv(output.parent / f'{output.name}_counts.csv', ['image', 'class_name', 'count'], per_image)
    write_csv(output.parent / f'{output.name}_totals.csv', ['class_name', 'count'],
              [{'class_name': k, 'count': v} for k, v in sorted(total.items())])
    print('Counts (detections per image, not unique objects across overlapping UAV images):', dict(total))


def run_images(args):
    if not args.model:
        raise ValueError('--mode images requires --model pointing to YOUR trained best.pt')
    weights = Path(args.model)
    if not weights.is_file():
        raise FileNotFoundError(f'Trained weights not found: {weights}')
    model = YOLO(str(weights))
    input_dir = Path(args.source).resolve() if args.source else Path(args.dataset).resolve() / 'images'
    images = sorted(p for p in input_dir.rglob('*') if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f'No images in {input_dir}')
    predict_images(model, images, Path(args.output).resolve() / 'inference_images',
                   args.conf, args.imgsz, args.device)


def run_live(args):
    if not args.model or not Path(args.model).is_file():
        raise ValueError('--mode live requires --model path to trained .pt weights')
    model = YOLO(str(args.model))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f'Could not open camera index {args.camera}')
    peak = Counter()
    frames = 0
    start = time.perf_counter()
    print('Press q to quit or r to reset peak counts.')
    try:
        while True:
            okay, frame = cap.read()
            if not okay:
                break
            result = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                   device=args.device, verbose=False)[0]
            classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
            current = Counter(str(result.names[int(c)]) for c in classes)
            for name, count in current.items():
                peak[name] = max(count, peak[name])
            annotated = result.plot()
            for i, (name, count) in enumerate(sorted(current.items())):
                cv2.putText(annotated, f'{name}: {count}', (12, 28 + 28*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            frames += 1
            cv2.putText(annotated, f'FPS: {frames/max(time.perf_counter()-start, 1e-9):.1f}',
                        (12, annotated.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.imshow('Agricultural UAV YOLO: webcam', annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                peak.clear()
                frames = 0
                start = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print('Peak objects simultaneously in a frame:', dict(peak))


def launch_gui(args):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    root = tk.Tk()
    root.title('Agricultural UAV: YOLOv10 vs YOLO11')
    mode = tk.StringVar(value=args.mode)
    models = tk.StringVar(value=args.models)
    dataset = tk.StringVar(value=args.dataset)
    output = tk.StringVar(value=args.output)
    weights = tk.StringVar(value=args.model or '')
    epochs = tk.StringVar(value=str(args.epochs))
    imgsz = tk.StringVar(value=str(args.imgsz))
    conf = tk.StringVar(value=str(args.conf))
    started = {'run': False}
    form = ttk.Frame(root, padding=12)
    form.grid(sticky='nsew')
    fields = [('Mode', mode, ['compare', 'images', 'live', 'extract']),
              ('Models for comparison', models, None), ('Dataset directory', dataset, None),
              ('Output directory', output, None), ('Trained .pt (images/live)', weights, None),
              ('Epochs', epochs, None), ('Image size', imgsz, None), ('Confidence', conf, None)]
    for row, (caption, variable, choices) in enumerate(fields):
        ttk.Label(form, text=caption).grid(row=row, column=0, sticky='w', pady=4)
        if choices:
            element = ttk.Combobox(form, values=choices, textvariable=variable, state='readonly', width=49)
        else:
            element = ttk.Entry(form, textvariable=variable, width=52)
        element.grid(row=row, column=1, sticky='ew', padx=8, pady=4)
    def browse_dataset():
        selected = filedialog.askdirectory(initialdir=dataset.get())
        if selected: dataset.set(selected)
    def browse_weights():
        selected = filedialog.askopenfilename(filetypes=[('PyTorch models', '*.pt')])
        if selected: weights.set(selected)
    ttk.Button(form, text='Browse dataset', command=browse_dataset).grid(row=2, column=2)
    ttk.Button(form, text='Browse weights', command=browse_weights).grid(row=4, column=2)
    def start():
        try:
            args.mode, args.models, args.dataset, args.output, args.model = (mode.get(), models.get(),
                                                                             dataset.get(), output.get(), weights.get())
            args.epochs = int(epochs.get())
            args.imgsz = int(imgsz.get())
            args.conf = float(conf.get())
        except ValueError as exc:
            messagebox.showerror('Invalid parameter', str(exc))
            return
        started['run'] = True
        root.destroy()
    ttk.Button(form, text='Run', command=start).grid(row=len(fields), column=1, pady=12)
    root.mainloop()
    return started['run']


# =========================================================
# RGB REGIONAL INFORMATION EXTRACTION (NO RETRAINING)
# =========================================================

def _safe_float(value):
    value = float(value)
    return round(value, 7) if math.isfinite(value) else None


def _raster_georeference(path: Path):
    """Read georeference from actual image only. Never infer it from GPS EXIF."""
    try:
        import rasterio
        from rasterio.crs import CRS
        from rasterio.warp import transform as transform_coords
        from rasterio.transform import xy
        with rasterio.open(path) as ds:
            if ds.crs is None or ds.transform.is_identity:
                return None
            return {'crs': ds.crs, 'transform': ds.transform,
                    'to_wgs84': transform_coords, 'xy': xy}
    except (ImportError, Exception) as exc:
        # A plain JPG without map georeferencing is expected and is not an error.
        return None


def _geolocation(geo, xcenter, ycenter, bbox_area_pixels, veg_pixels):
    out = {'crs': None, 'easting_or_x': None, 'northing_or_y': None,
           'longitude': None, 'latitude': None, 'bbox_area_m2': None,
           'bbox_area_ha': None, 'green_area_m2_est': None}
    if not geo:
        return out
    transform, crs = geo['transform'], geo['crs']
    gx, gy = transform * (xcenter, ycenter)
    out.update(crs=str(crs), easting_or_x=_safe_float(gx), northing_or_y=_safe_float(gy))
    try:
        lon, lat = geo['to_wgs84'](crs, 'EPSG:4326', [gx], [gy])
        out.update(longitude=_safe_float(lon[0]), latitude=_safe_float(lat[0]))
    except Exception:
        pass
    # Physical pixel area is valid from an affine transform in projected, metre-based coordinates.
    # Geographic degrees or feet CANNOT be treated as metres.
    try:
        factors = crs.linear_units_factor if crs.is_projected else None
        unit_to_meters = factors[1] if factors is not None else None
        if unit_to_meters and math.isfinite(unit_to_meters):
            pixel_m2 = abs(transform.a * transform.e - transform.b * transform.d) * unit_to_meters**2
            out['bbox_area_m2'] = _safe_float(bbox_area_pixels * pixel_m2)
            out['bbox_area_ha'] = _safe_float(bbox_area_pixels * pixel_m2 / 10000)
            out['green_area_m2_est'] = _safe_float(veg_pixels * pixel_m2)
    except Exception:
        pass
    return out


def _glcm_features(gray, sample_size=256, levels=16):
    """Horizontal/vertical 1-pixel GLCM averaged; compact and dependency-free."""
    if min(gray.shape[:2]) < 2:
        return {'glcm_contrast': None, 'glcm_homogeneity': None, 'glcm_energy': None,
                'gray_entropy_bits': None, 'gray_local_variance': None}
    scale = min(1.0, sample_size / max(gray.shape[:2]))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    q = np.minimum(gray.astype(np.uint16) * levels // 256, levels - 1).astype(np.int32)
    pairs = [(q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])]
    glcm = np.zeros((levels, levels), np.float64)
    for a, b in pairs:
        if not a.size:
            continue
        glcm += np.bincount((a.ravel() * levels + b.ravel()), minlength=levels**2).reshape(levels, levels)
        glcm += np.bincount((b.ravel() * levels + a.ravel()), minlength=levels**2).reshape(levels, levels)
    glcm /= max(glcm.sum(), 1)
    diff = np.subtract.outer(np.arange(levels), np.arange(levels))
    contrast = float(np.sum(glcm * diff**2))
    homogeneity = float(np.sum(glcm / (1.0 + diff**2)))
    energy = float(np.sum(glcm**2))
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    hist /= hist.sum()
    values = hist[hist > 0]
    entropy = float(-np.sum(values * np.log2(values)))
    local_mean = cv2.blur(gray.astype(np.float32), (5, 5))
    local_sqmean = cv2.blur(gray.astype(np.float32)**2, (5, 5))
    variance = np.maximum(local_sqmean - local_mean**2, 0.0)
    return {'glcm_contrast': _safe_float(contrast), 'glcm_homogeneity': _safe_float(homogeneity),
            'glcm_energy': _safe_float(energy), 'gray_entropy_bits': _safe_float(entropy),
            'gray_local_variance': _safe_float(variance.mean())}


def _region_rgb_features(crop_bgr):
    """Measured in detection rectangle. All green/soil masks are RGB proxies."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgbf = rgb.astype(np.float32)
    red, green, blue = (rgbf[:, :, k] for k in range(3))
    total = red + green + blue
    r = np.divide(red, total, out=np.zeros_like(red), where=total > 0)
    g = np.divide(green, total, out=np.zeros_like(green), where=total > 0)
    b = np.divide(blue, total, out=np.zeros_like(blue), where=total > 0)
    exg = 2*g-r-b
    denominator = green + red - blue
    vari = np.divide(green-red, denominator, out=np.full_like(red, np.nan),
                     where=np.abs(denominator) > 1.0)
    # Per-region Otsu segmentation on ExG (scaled to 8-bit) with absolute greenness guard.
    # This is a PROXY that may confuse residue, weeds, shadows, and vegetation.
    exg8 = np.clip((exg + 1.0) * 127.5, 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(exg8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((exg8 > max(threshold, 133)) & (green > red * 1.05) &
            (green > blue * 1.03) & (green > 25)).astype(np.uint8)
    h, w = mask.shape
    area = int(h*w)
    green_count = int(mask.sum())
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    texture = _glcm_features(gray)
    exg_std = float(np.std(exg))
    # Mask contours are NOT plot boundaries. Only describe visible green patches.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    green_perimeter = sum(float(cv2.arcLength(c, closed=True)) for c in contours)
    biggest = max((float(cv2.contourArea(c)) for c in contours), default=0.0)
    green_compactness = 4*math.pi*biggest/(green_perimeter**2) if green_perimeter else None
    result = {
        'mean_R_0_255': _safe_float(red.mean()), 'mean_G_0_255': _safe_float(green.mean()),
        'mean_B_0_255': _safe_float(blue.mean()),
        'mean_ExG': _safe_float(exg.mean()), 'std_ExG': _safe_float(exg_std),
        'mean_VARI': _safe_float(np.nanmean(vari)) if np.isfinite(vari).any() else None,
        'green_fraction_pct_proxy': _safe_float(100.0 * green_count / area),
        'non_green_fraction_pct_proxy': _safe_float(100.0 * (area-green_count) / area),
        'green_pixel_count_proxy': green_count,
        'green_patch_count_proxy': len(contours),
        'green_patch_perimeter_px_proxy': _safe_float(green_perimeter),
        'largest_green_patch_compactness_proxy': _safe_float(green_compactness) if green_compactness else None,
        'green_index_cv': _safe_float(exg_std / abs(float(exg.mean()))) if abs(float(exg.mean())) > 1e-6 else None,
        'mean_gray': _safe_float(gray.mean()),
        'gray_std': _safe_float(gray.std()),
        **texture
    }
    return result, mask


def _load_rgb_bgr(image: Path):
    # rasterio handles 3-band TIFFs; OpenCV handles JPG/PNG and normal TIFF.
    if image.suffix.lower() in ('.tif', '.tiff'):
        try:
            import rasterio
            with rasterio.open(image) as ds:
                if ds.count >= 3:
                    bands = ds.read([1, 2, 3])
                    if bands.dtype == np.uint8:
                        return cv2.cvtColor(np.moveaxis(bands, 0, 2), cv2.COLOR_RGB2BGR)
                    raise ValueError(f'Image {image}: 3-band TIFF is {bands.dtype}; '
                                     'convert/calibrate to 8-bit RGB for this extractor; '
                                     'automatic min-max scaling would distort indices.')
        except ImportError:
            pass
    image_bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f'Cannot decode image: {image}')
    return image_bgr


EXTRACT_COLUMNS = [
    'model', 'image', 'detection_id', 'class_id', 'class_name', 'confidence',
    'image_width_px', 'image_height_px', 'bbox_x1_px', 'bbox_y1_px',
    'bbox_x2_px', 'bbox_y2_px', 'center_x_px', 'center_y_px',
    'bbox_width_px', 'bbox_height_px', 'bbox_area_px2', 'bbox_perimeter_px',
    'bbox_compactness', 'mean_R_0_255', 'mean_G_0_255', 'mean_B_0_255',
    'mean_ExG', 'std_ExG', 'mean_VARI', 'green_fraction_pct_proxy',
    'non_green_fraction_pct_proxy', 'green_pixel_count_proxy',
    'green_patch_count_proxy', 'green_patch_perimeter_px_proxy',
    'largest_green_patch_compactness_proxy', 'green_index_cv',
    'mean_gray', 'gray_std', 'glcm_contrast', 'glcm_homogeneity',
    'glcm_energy', 'gray_entropy_bits', 'gray_local_variance',
    'plant_count', 'row_count', 'crop_true_area_m2', 'bare_soil_fraction_pct',
    'crs', 'easting_or_x', 'northing_or_y', 'longitude', 'latitude',
    'bbox_area_m2', 'bbox_area_ha', 'green_area_m2_est',
    'region_image', 'green_mask_image', 'measurement_basis'
]


def run_extract(args):
    """Run feature extraction with saved weights; never initiate training."""
    output = Path(args.output).resolve() / 'information_extraction'
    output.mkdir(parents=True, exist_ok=True)
    if args.source:
        image_root = Path(args.source).resolve()
    elif args.extract_split != 'all':
        image_root = Path(args.output).resolve() / 'dataset_split' / 'images' / args.extract_split
    else:
        image_root = Path(args.dataset).resolve() / 'images'
    images = sorted(p for p in image_root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f'No images in {image_root}. Specify --source or a valid --extract-split.')
    # Explicit --checkpoint MODEL=PATH can be repeated for multiple trained models.
    # --models alone only names model architectures; it cannot locate moved checkpoints.
    # --model PATH remains supported for a single checkpoint.
    if args.checkpoint:
        if args.model:
            raise ValueError('Use either --checkpoint (repeatable) or --model, not both.')
        checkpoints = []
        seen = set()
        for entry in args.checkpoint:
            if '=' not in entry:
                raise ValueError('--checkpoint needs MODEL=PATH, e.g. --checkpoint yolov10s="C:\\runs\\best.pt"')
            name, raw_path = entry.split('=', 1)
            name = name.strip()
            raw_path = raw_path.strip().strip('"')
            if not name or not raw_path or name in seen:
                raise ValueError(f'Invalid or repeated checkpoint entry: {entry}')
            seen.add(name)
            checkpoints.append((name, Path(raw_path).expanduser().resolve()))
    elif args.model:
        path = Path(args.model).expanduser().resolve()
        name = path.parent.parent.name if path.parent.name.lower() == 'weights' else path.stem
        checkpoints = [(name, path)]
    else:
        names = [v.strip().removesuffix('.pt') for v in args.models.split(',') if v.strip()]
        checkpoints = [(name, Path(args.output).resolve() / name / 'weights' / 'best.pt') for name in names]
    for name, checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f'Trained checkpoint missing for {name}: {checkpoint}\n'
                'Use --checkpoint model_name="FULL_PATH_TO_TRAINED_best.pt"; '
                'a generic yolo11n.pt is NOT a trained agricultural checkpoint.')
    print(f'Information extraction from {len(images)} RGB images; trained checkpoints: {len(checkpoints)}')
    print('NOTE: Detection boxes are NOT crop segmentation boundaries. Non-green fraction is NOT verified bare soil.')
    print('NOTE: Plant/row counts and true crop area require separate models/masks; exported as empty fields.')
    all_rows = []
    for model_name, checkpoint in checkpoints:
        print(f'Loading {model_name} from {checkpoint}')
        model = YOLO(str(checkpoint))
        if model.task != 'detect':
            raise ValueError(f'{checkpoint} is a {model.task!r} model, not a detection model.')
        trained_classes = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        print(f'  Checkpoint classes: {trained_classes}')
        if len(trained_classes) != 4 or set(trained_classes) != {'Bean', 'Corn', 'GCP', 'Harvested'}:
            print('  WARNING: These weights do NOT have the expected Bean/Corn/GCP/Harvested class names. '
                  'Verify that the checkpoint belongs to the agricultural 4-class experiment.')
        model_dir = output / model_name
        crops_dir = model_dir / 'regions'
        masks_dir = model_dir / 'green_masks'
        previews_dir = model_dir / 'annotated'
        for d in (crops_dir, masks_dir, previews_dir):
            d.mkdir(parents=True, exist_ok=True)
        model_rows, image_rows = [], []
        for image_index, image_path in enumerate(images, 1):
            image_bgr = _load_rgb_bgr(image_path)
            height, width = image_bgr.shape[:2]
            result = model.predict(source=image_bgr, conf=args.conf, imgsz=args.imgsz,
                                   device=args.device, verbose=False)[0]
            geo = _raster_georeference(image_path)
            boxes = result.boxes
            detection_count = 0
            if boxes is not None:
                coords = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()
                for j, (xyxy, cls_id, score) in enumerate(zip(coords, cls_ids, confidences), 1):
                    x1 = max(0, min(width - 1, int(math.floor(xyxy[0]))))
                    y1 = max(0, min(height - 1, int(math.floor(xyxy[1]))))
                    x2 = max(x1+1, min(width, int(math.ceil(xyxy[2]))))
                    y2 = max(y1+1, min(height, int(math.ceil(xyxy[3]))))
                    crop = image_bgr[y1:y2, x1:x2]
                    if not crop.size:
                        continue
                    detection_count += 1
                    features, mask = _region_rgb_features(crop)
                    area = (x2-x1) * (y2-y1)
                    perimeter = 2*((x2-x1)+(y2-y1))
                    center_x, center_y = (x1+x2)/2, (y1+y2)/2
                    geo_features = _geolocation(geo, center_x, center_y, area, features['green_pixel_count_proxy'])
                    prefix = f'{image_index:05d}_{image_path.stem[:65]}_{j:04d}'
                    crop_path = crops_dir / (prefix + '.png')
                    mask_path = masks_dir / (prefix + '.png')
                    if not cv2.imwrite(str(crop_path), crop):
                        raise OSError(f'Unable to save {crop_path}')
                    if not cv2.imwrite(str(mask_path), mask * 255):
                        raise OSError(f'Unable to save {mask_path}')
                    record = {key: None for key in EXTRACT_COLUMNS}
                    record.update({
                        'model': model_name, 'image': str(image_path), 'detection_id': j,
                        'class_id': int(cls_id), 'class_name': str(result.names[int(cls_id)]),
                        'confidence': _safe_float(score), 'image_width_px': width, 'image_height_px': height,
                        'bbox_x1_px': x1, 'bbox_y1_px': y1, 'bbox_x2_px': x2, 'bbox_y2_px': y2,
                        'center_x_px': center_x, 'center_y_px': center_y,
                        'bbox_width_px': x2-x1, 'bbox_height_px': y2-y1,
                        'bbox_area_px2': area, 'bbox_perimeter_px': perimeter,
                        'bbox_compactness': _safe_float(4*math.pi*area/perimeter**2),
                        'region_image': str(crop_path), 'green_mask_image': str(mask_path),
                        'measurement_basis': 'YOLO detection bounding rectangle; RGB green proxy, not plot mask',
                        **features, **geo_features
                    })
                    model_rows.append(record)
                    all_rows.append(record)
            annotated = result.plot()
            preview = previews_dir / f'{image_index:05d}_{image_path.stem[:65]}.jpg'
            cv2.imwrite(str(preview), annotated)
            image_rows.append({'model': model_name, 'image': str(image_path),
                               'detections': detection_count, 'georeferenced': bool(geo)})
            print(f'[{model_name}] {image_index}/{len(images)} {image_path.name}: {detection_count} regions')
        write_csv(model_dir / 'region_features.csv', EXTRACT_COLUMNS, model_rows)
        write_csv(model_dir / 'image_summary.csv', ['model', 'image', 'detections', 'georeferenced'], image_rows)
        summary = []
        for cname in sorted(set(row['class_name'] for row in model_rows)):
            values = [r for r in model_rows if r['class_name'] == cname]
            summary.append({'model': model_name, 'class_name': cname,
                            'detections': len(values),
                            'mean_confidence': _safe_float(np.mean([r['confidence'] for r in values])),
                            'mean_exg': _safe_float(np.mean([r['mean_ExG'] for r in values])),
                            'mean_green_fraction_pct_proxy': _safe_float(np.mean([r['green_fraction_pct_proxy'] for r in values]))})
        write_csv(model_dir / 'class_summary.csv',
                  ['model', 'class_name', 'detections', 'mean_confidence', 'mean_exg', 'mean_green_fraction_pct_proxy'], summary)
        print('Saved regional feature measurements to:', model_dir / 'region_features.csv')
    write_csv(output / 'all_models_region_features.csv', EXTRACT_COLUMNS, all_rows)
    metadata = {
        'source_directory': str(image_root), 'models': [{'name': name, 'checkpoint': str(path)} for name, path in checkpoints],
        'conf_threshold': args.conf, 'imgsz': args.imgsz,
        'warnings': [
            'Every measurement is within a rectangular detection box, not a crop/field segmentation polygon.',
            'Green fraction uses a heuristic ExG+RGB color mask. It is not ground-truth vegetation cover.',
            'Non-green fraction includes bare soil, residue, dead material and shadows; it is NOT a bare-soil estimate.',
            'Areas in square metres only when raster CRS is projected and has known linear units.',
            'GCP center is the box midpoint, NOT the surveyed target center.',
            'Plant count, row count, true crop area and bare-soil fraction are intentionally unavailable.',
            'Repeated overlapping UAV photos can count the same real-world object more than once.'
        ]
    }
    (output / 'README_measurements.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Combined feature table:', output / 'all_models_region_features.csv')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['compare', 'images', 'live', 'extract'], default='compare')
    p.add_argument('--gui', action='store_true', help='Optional Tkinter configuration window')
    p.add_argument('--dataset', default=str(ROOT / 'Datasets'))
    p.add_argument('--output', default=str(ROOT / 'YOLO_Comparison'))
    p.add_argument('--models', default='yolov10n,yolo11n', help='Matched scale models (e.g. yolov10s,yolo11s)')
    p.add_argument('--model', default=None, help='Single trained .pt for images/live/extract; no COCO fallback')
    p.add_argument('--checkpoint', action='append', default=[], metavar='MODEL=PATH',
                   help='For extraction: explicit trained checkpoint, repeat for multiple models; overrides --models')
    p.add_argument('--source', default=None, help='Inference image directory; default Datasets/images')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default=None, help='e.g. 0 for NVIDIA GPU, cpu for CPU; default auto')
    p.add_argument('--workers', type=int, default=0, help='Windows-friendly default')
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-ratio', type=float, default=0.70)
    p.add_argument('--val-ratio', type=float, default=0.15)
    p.add_argument('--resplit', action='store_true', help='Replace existing saved dataset split')
    p.add_argument('--skip-train', action='store_true', help='Evaluate existing best.pt checkpoints')
    p.add_argument('--save-predictions', action='store_true', help='Save test images with bounding boxes')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--extract-split', choices=['all', 'train', 'val', 'test'], default='all',
                   help='For extraction, choose original images or existing saved split')
    p.add_argument('--camera', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    settings = parse_args()
    try:
        if not settings.gui or launch_gui(settings):
            if settings.mode == 'compare':
                run_comparison(settings)
            elif settings.mode == 'images':
                run_images(settings)
            elif settings.mode == 'extract':
                run_extract(settings)
            else:
                run_live(settings)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise
