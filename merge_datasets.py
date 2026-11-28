"""Consolidate historical dataset folders and exported training ZIP archives into one ready-to-train package.

Usage:
    python merge_datasets.py --output ./merged_dataset --zip ./merged_dataset.zip --overwrite
    python train.py --package ./merged_dataset --output-dir ./run_v3 --run-id v3_merged
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image

from config import Config
from dataset import _IMAGE_EXTENSIONS, _list_image_files, split_train_validation

_BTIH_PATTERN = re.compile(r'btih:([0-9a-fA-F]{40}|[a-zA-Z2-7]{32})', re.IGNORECASE)


@dataclass
class ImageRef:
    """Reference to an image either on local disk or inside a ZIP archive."""

    suffix: str
    disk_path: Path | None = None
    zip_path: Path | None = None
    zip_member: str | None = None


def _normalise_title(value) -> str:
    if value is None or pd.isna(value):
        return ''
    return re.sub(r'\s+', '', str(value).strip().lower())


def _canonical_group_id(download_link: str, title: str, fallback_id: str) -> str:
    dl = (download_link or '').strip()
    if dl.lower() == 'nan':
        dl = ''
    if dl:
        match = _BTIH_PATTERN.search(dl)
        if match:
            return f'btih:{match.group(1).lower()}'
        return f'link:{dl}'
    norm_title = _normalise_title(title)
    if norm_title:
        return f'title:{norm_title}'
    return f'id:{fallback_id}'


def _parse_binary_label(raw) -> int | None:
    if raw is None or pd.isna(raw):
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if val in (0.0, 1.0):
        return int(val)
    return None


def _validate_image_bytes(payload: bytes) -> bool:
    if not payload:
        return False
    try:
        with Image.open(io.BytesIO(payload)) as img:
            img.verify()
        with Image.open(io.BytesIO(payload)) as img:
            img.convert('RGB')
        return True
    except Exception:
        return False


def _read_and_validate_image(ref: ImageRef, zip_handles: dict[Path, zipfile.ZipFile]) -> bytes | None:
    try:
        if ref.disk_path is not None:
            if not ref.disk_path.is_file() or ref.disk_path.stat().st_size <= 0:
                return None
            payload = ref.disk_path.read_bytes()
        elif ref.zip_path is not None and ref.zip_member is not None:
            zf = zip_handles.get(ref.zip_path)
            if zf is None:
                zf = zipfile.ZipFile(ref.zip_path)
                zip_handles[ref.zip_path] = zf
            payload = zf.read(ref.zip_member)
        else:
            return None
    except Exception:
        return None
    return payload if _validate_image_bytes(payload) else None


def _collect_legacy_folder(folder: Path, *, is_external: bool) -> list[dict]:
    csv_path = folder / 'index.csv'
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    records: list[dict] = []
    source_name = folder.name
    role = 'external_test' if is_external else 'historical'
    priority = 0 if is_external else 1

    for row_idx, row in df.iterrows():
        label = _parse_binary_label(row.get('label'))
        if label is None:
            continue
        vid = '' if pd.isna(row.get('video_id')) else str(row.get('video_id')).strip()
        if not vid:
            continue
        vdir = folder / vid
        if not vdir.is_dir():
            continue
        img_paths = _list_image_files(str(vdir))
        if not img_paths:
            continue
        title = '' if pd.isna(row.get('title')) else str(row.get('title')).strip()
        dl = '' if pd.isna(row.get('download_link')) else str(row.get('download_link')).strip()
        cid = f'legacy_{source_name}_{vid}'
        gid = _canonical_group_id(dl, title, f'{source_name}:{vid}:{row_idx}')
        records.append({
            'source': source_name,
            'source_kind': 'legacy_folder',
            'priority': priority,
            'dataset_role': role,
            'raw_id': cid,
            'content_group_id': gid,
            'title': title,
            'label': label,
            'download_link': dl,
            'source_url': f'legacy://{source_name}/{vid}',
            'images': [ImageRef(suffix=Path(p).suffix.lower() or '.jpg', disk_path=Path(p)) for p in img_paths],
        })
    return records


def _collect_package_dir(pkg_dir: Path, priority: int) -> list[dict]:
    manifest_path = pkg_dir / 'manifest.csv'
    if not manifest_path.is_file():
        return []
    df = pd.read_csv(manifest_path, encoding='utf-8-sig')
    records: list[dict] = []
    source_name = pkg_dir.name

    for row_idx, row in df.iterrows():
        label = _parse_binary_label(row.get('label'))
        if label is None:
            continue
        cid = '' if pd.isna(row.get('content_id')) else str(row.get('content_id')).strip()
        if not cid:
            cid = f'pkg_{source_name}_{row_idx}'
        img_field = '' if pd.isna(row.get('image_paths')) else str(row.get('image_paths'))
        rel_paths = [part.strip() for part in img_field.split(';') if part.strip()]
        img_refs: list[ImageRef] = []
        for rel in rel_paths:
            p = (pkg_dir / rel).resolve()
            if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in _IMAGE_EXTENSIONS:
                img_refs.append(ImageRef(suffix=p.suffix.lower() or '.jpg', disk_path=p))
        if not img_refs:
            fallback_dir = pkg_dir / 'images' / cid
            if fallback_dir.is_dir():
                for p in _list_image_files(str(fallback_dir)):
                    img_refs.append(ImageRef(suffix=Path(p).suffix.lower() or '.jpg', disk_path=Path(p)))
        if not img_refs:
            continue
        title = '' if pd.isna(row.get('title')) else str(row.get('title')).strip()
        dl = '' if pd.isna(row.get('download_link')) else str(row.get('download_link')).strip()
        source_url = '' if pd.isna(row.get('source_url')) else str(row.get('source_url')).strip()
        role = 'production' if pd.isna(row.get('dataset_role')) else str(row.get('dataset_role')).strip() or 'production'
        gid = _canonical_group_id(dl, title, cid)
        records.append({
            'source': source_name,
            'source_kind': 'package_dir',
            'priority': priority,
            'dataset_role': role,
            'raw_id': cid,
            'content_group_id': gid,
            'title': title,
            'label': label,
            'download_link': dl,
            'source_url': source_url,
            'images': img_refs,
        })
    return records


def _inspect_zip_manifest(zip_path: Path) -> tuple[int, float, pd.DataFrame] | None:
    if not zip_path.is_file() or not zipfile.is_zipfile(zip_path):
        return None
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            if 'manifest.csv' not in names:
                return None
            with zf.open('manifest.csv') as handle:
                df = pd.read_csv(handle, encoding='utf-8-sig')
        return (len(df), zip_path.stat().st_mtime, df)
    except Exception:
        return None


def _collect_package_zip(zip_path: Path, df: pd.DataFrame, priority: int) -> list[dict]:
    records: list[dict] = []
    source_name = zip_path.name
    with zipfile.ZipFile(zip_path) as zf:
        valid_members = {
            name for name in zf.namelist()
            if not name.endswith('/') and not Path(name).name.startswith('.')
        }

    for row_idx, row in df.iterrows():
        label = _parse_binary_label(row.get('label'))
        if label is None:
            continue
        cid = '' if pd.isna(row.get('content_id')) else str(row.get('content_id')).strip()
        if not cid:
            cid = f'zip_{source_name}_{row_idx}'
        img_field = '' if pd.isna(row.get('image_paths')) else str(row.get('image_paths'))
        rel_paths = [part.strip().replace('\\', '/') for part in img_field.split(';') if part.strip()]
        img_refs: list[ImageRef] = []
        for rel in rel_paths:
            if rel in valid_members and Path(rel).suffix.lower() in _IMAGE_EXTENSIONS:
                img_refs.append(ImageRef(suffix=Path(rel).suffix.lower() or '.jpg', zip_path=zip_path, zip_member=rel))
        if not img_refs:
            prefix = f'images/{cid}/'
            fallback = sorted(
                m for m in valid_members
                if m.startswith(prefix) and Path(m).suffix.lower() in _IMAGE_EXTENSIONS
            )
            for member in fallback:
                img_refs.append(ImageRef(suffix=Path(member).suffix.lower() or '.jpg', zip_path=zip_path, zip_member=member))
        if not img_refs:
            continue
        title = '' if pd.isna(row.get('title')) else str(row.get('title')).strip()
        dl = '' if pd.isna(row.get('download_link')) else str(row.get('download_link')).strip()
        source_url = '' if pd.isna(row.get('source_url')) else str(row.get('source_url')).strip()
        role = 'production' if pd.isna(row.get('dataset_role')) else str(row.get('dataset_role')).strip() or 'production'
        gid = _canonical_group_id(dl, title, cid)
        records.append({
            'source': source_name,
            'source_kind': 'package_zip',
            'priority': priority,
            'dataset_role': role,
            'raw_id': cid,
            'content_group_id': gid,
            'title': title,
            'label': label,
            'download_link': dl,
            'source_url': source_url,
            'images': img_refs,
        })
    return records


def discover_and_collect_records(
    *,
    root_dir: Path,
    legacy_folders: Iterable[str],
    external_folders: Iterable[str],
    extra_source_dirs: Iterable[Path],
) -> tuple[list[dict], list[dict]]:
    """Scan legacy folders and extra source directories (ZIPs, .crdownload valid ZIPs, subdirs)."""
    external_set = set(external_folders)
    all_records: list[dict] = []
    source_stats: list[dict] = []

    for folder_name in legacy_folders:
        folder_path = root_dir / folder_name
        if not folder_path.is_dir() or not (folder_path / 'index.csv').is_file():
            continue
        recs = _collect_legacy_folder(folder_path, is_external=(folder_name in external_set))
        all_records.extend(recs)
        source_stats.append({
            'source': str(folder_path),
            'kind': 'legacy_folder',
            'role': 'external_test' if folder_name in external_set else 'historical',
            'loaded_records': len(recs),
        })

    # Discover archives and extracted sub-datasets in extra_source_dirs (e.g. 数据集/).
    zip_candidates: list[tuple[int, float, Path, pd.DataFrame]] = []
    dir_candidates: list[Path] = []
    for extra_dir in extra_source_dirs:
        if not extra_dir.exists():
            continue
        if extra_dir.is_file():
            inspected = _inspect_zip_manifest(extra_dir)
            if inspected is not None:
                zip_candidates.append((inspected[0], inspected[1], extra_dir, inspected[2]))
            continue
        for entry in sorted(extra_dir.iterdir()):
            if entry.is_file():
                inspected = _inspect_zip_manifest(entry)
                if inspected is not None:
                    zip_candidates.append((inspected[0], inspected[1], entry, inspected[2]))
            elif entry.is_dir():
                if (entry / 'manifest.csv').is_file() or (entry / 'index.csv').is_file():
                    dir_candidates.append(entry)

    # Order snapshots by row count ascending, then mtime ascending -> larger/newer snapshot gets higher priority.
    zip_candidates.sort(key=lambda item: (item[0], item[1], item[2].name))
    next_priority = 10
    for nrows, _mtime, zip_path, df in zip_candidates:
        recs = _collect_package_zip(zip_path, df, priority=next_priority)
        all_records.extend(recs)
        source_stats.append({
            'source': str(zip_path),
            'kind': 'package_zip',
            'priority': next_priority,
            'manifest_rows': nrows,
            'loaded_records': len(recs),
        })
        next_priority += 1

    for sub_dir in dir_candidates:
        if (sub_dir / 'manifest.csv').is_file():
            recs = _collect_package_dir(sub_dir, priority=next_priority)
            kind = 'package_dir'
            next_priority += 1
        else:
            recs = _collect_legacy_folder(sub_dir, is_external=(sub_dir.name in external_set))
            kind = 'legacy_subdir'
        all_records.extend(recs)
        source_stats.append({
            'source': str(sub_dir),
            'kind': kind,
            'loaded_records': len(recs),
        })

    return all_records, source_stats


def resolve_and_deduplicate(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Deduplicate by content_group_id, drop ambiguous/dirty conflicts, keep latest snapshot updates."""
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec['content_group_id'], []).append(rec)

    resolved: list[dict] = []
    conflicts: list[dict] = []
    excluded_conflict_groups = 0
    cross_snapshot_updates = 0
    dedup_removed = 0

    for gid, grp in grouped.items():
        labels = {r['label'] for r in grp}
        max_prio = max(r['priority'] for r in grp)
        latest = [r for r in grp if r['priority'] == max_prio]

        # 1. Conflict within the latest priority tier -> dirty, exclude whole group.
        if len({r['label'] for r in latest}) > 1:
            excluded_conflict_groups += 1
            for r in grp:
                conflicts.append({
                    'content_group_id': gid,
                    'reason': 'same_tier_conflict',
                    'source': r['source'],
                    'priority': r['priority'],
                    'dataset_role': r['dataset_role'],
                    'label': r['label'],
                    'title': r['title'],
                })
            continue

        # 2. All historical (priority <= 1) and conflicting labels across 数据集1/2/3 -> exclude whole group.
        if all(r['priority'] <= 1 for r in grp) and len(labels) > 1:
            excluded_conflict_groups += 1
            for r in grp:
                conflicts.append({
                    'content_group_id': gid,
                    'reason': 'historical_cross_folder_conflict',
                    'source': r['source'],
                    'priority': r['priority'],
                    'dataset_role': r['dataset_role'],
                    'label': r['label'],
                    'title': r['title'],
                })
            continue

        # 3. Clean cross-snapshot update (newer snapshot changed label from older snapshot).
        if len(labels) > 1:
            cross_snapshot_updates += 1

        # Pick canonical record from highest priority tier (preferring most images).
        latest.sort(key=lambda r: (-len(r['images']), r['raw_id']))
        chosen = dict(latest[0])

        # Preserve external_test lock if this consistent group belongs to external_test.
        if any(r['dataset_role'] == 'external_test' for r in grp):
            chosen['dataset_role'] = 'external_test'

        dedup_removed += len(grp) - 1
        resolved.append(chosen)

    stats = {
        'raw_records': len(records),
        'unique_groups': len(grouped),
        'excluded_conflict_groups': excluded_conflict_groups,
        'excluded_conflict_rows': len(conflicts),
        'cross_snapshot_label_updates': cross_snapshot_updates,
        'dedup_removed': dedup_removed,
        'kept_after_dedup': len(resolved),
    }
    return resolved, conflicts, stats


def build_merged_dataset(
    *,
    root_dir: Path,
    output_dir: Path,
    legacy_folders: Iterable[str],
    external_folders: Iterable[str],
    extra_source_dirs: Iterable[Path],
    validation_fraction: float = 0.2,
    max_images_per_video: int = 5,
    random_seed: int = 42,
    zip_output: Path | None = None,
    overwrite: bool = False,
) -> dict:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f'输出目录已存在: {output_dir}（传入 --overwrite 以覆盖重建）')
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_root = output_dir / 'images'
    images_root.mkdir(parents=True, exist_ok=True)

    records, source_stats = discover_and_collect_records(
        root_dir=root_dir,
        legacy_folders=legacy_folders,
        external_folders=external_folders,
        extra_source_dirs=extra_source_dirs,
    )
    if not records:
        raise RuntimeError('未找到任何带有效标签的数据样本')

    resolved, conflicts, dedup_stats = resolve_and_deduplicate(records)

    # Materialize validated images and build clean DataFrame.
    zip_handles: dict[Path, zipfile.ZipFile] = {}
    materialized: list[dict] = []
    corrupt_images_skipped = 0
    dropped_no_valid_images = 0
    total_written_images = 0
    total_written_bytes = 0

    try:
        for idx, rec in enumerate(resolved, start=1):
            content_id = f'sample_{idx:05d}'
            sample_img_dir = images_root / content_id
            written_rel_paths: list[str] = []

            for img_ref in rec['images']:
                if len(written_rel_paths) >= max_images_per_video:
                    break
                payload = _read_and_validate_image(img_ref, zip_handles)
                if payload is None:
                    corrupt_images_skipped += 1
                    continue
                sample_img_dir.mkdir(parents=True, exist_ok=True)
                ordinal = len(written_rel_paths) + 1
                filename = f'image_{ordinal:02d}{img_ref.suffix}'
                dest_path = sample_img_dir / filename
                dest_path.write_bytes(payload)
                written_rel_paths.append(f'images/{content_id}/{filename}')
                total_written_images += 1
                total_written_bytes += len(payload)

            if not written_rel_paths:
                dropped_no_valid_images += 1
                if sample_img_dir.exists():
                    shutil.rmtree(sample_img_dir, ignore_errors=True)
                continue

            materialized.append({
                'content_id': content_id,
                'content_group_id': rec['content_group_id'],
                '_group_id': rec['content_group_id'],
                'title': rec['title'],
                'label': int(rec['label']),
                'dataset_role': rec['dataset_role'],
                'source': rec['source'],
                'download_link': rec['download_link'],
                'source_url': rec['source_url'],
                'image_paths': ';'.join(written_rel_paths),
            })
    finally:
        for handle in zip_handles.values():
            handle.close()

    if not materialized:
        raise RuntimeError('所有样本均缺少可读图片，无法生成数据集')

    full_df = pd.DataFrame(materialized)
    external_df = full_df[full_df['dataset_role'] == 'external_test'].copy().reset_index(drop=True)
    dev_df = full_df[full_df['dataset_role'] != 'external_test'].copy().reset_index(drop=True)

    train_df, val_df = split_train_validation(
        dev_df,
        validation_fraction=float(validation_fraction),
        random_state=int(random_seed),
    )

    parts = [
        train_df.assign(split='train'),
        val_df.assign(split='validation'),
    ]
    if len(external_df) > 0:
        parts.append(external_df.assign(split='external_test'))
    final_df = pd.concat(parts, ignore_index=True)

    manifest_cols = [
        'content_id', 'content_group_id', 'title', 'label', 'split',
        'dataset_role', 'download_link', 'source_url', 'image_paths',
    ]
    manifest_df = final_df[manifest_cols]
    manifest_path = output_dir / 'manifest.csv'
    manifest_df.to_csv(manifest_path, index=False, encoding='utf-8-sig')

    split_cols = ['content_id', 'content_group_id', 'split', 'label']
    split_manifest_path = output_dir / 'split_manifest.csv'
    final_df[split_cols].to_csv(split_manifest_path, index=False, encoding='utf-8-sig')

    conflicts_path = output_dir / 'merge_conflicts.csv'
    pd.DataFrame(
        conflicts,
        columns=['content_group_id', 'reason', 'source', 'priority', 'dataset_role', 'label', 'title'],
    ).to_csv(conflicts_path, index=False, encoding='utf-8-sig')

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    split_summary = {}
    for split_name in ('train', 'validation', 'external_test'):
        sub = final_df[final_df['split'] == split_name]
        pos = int((sub['label'] == 1).sum())
        neg = int((sub['label'] == 0).sum())
        split_summary[split_name] = {
            'total': int(len(sub)),
            'positive': pos,
            'negative': neg,
            'positive_rate': round(pos / len(sub), 4) if len(sub) else 0.0,
        }

    config_payload = {
        'manifest_hash': manifest_hash,
        'split_summary': {k: v['total'] for k, v in split_summary.items()},
        'image_root': 'images',
    }
    (output_dir / 'config.json').write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    report = {
        'output_dir': str(output_dir),
        'zip_output': str(zip_output.resolve()) if zip_output else None,
        'manifest_hash': manifest_hash,
        'sources': source_stats,
        'dedup_stats': dedup_stats,
        'image_hygiene': {
            'total_written_images': total_written_images,
            'total_written_mb': round(total_written_bytes / 1024 / 1024, 2),
            'corrupt_images_skipped': corrupt_images_skipped,
            'dropped_samples_no_valid_images': dropped_no_valid_images,
        },
        'final_total_samples': int(len(final_df)),
        'final_positive': int((final_df['label'] == 1).sum()),
        'final_negative': int((final_df['label'] == 0).sum()),
        'final_positive_rate': round(float(final_df['label'].mean()), 4),
        'splits': split_summary,
        'by_role': {
            role: {
                'total': int(len(sub)),
                'positive': int((sub['label'] == 1).sum()),
                'negative': int((sub['label'] == 0).sum()),
            }
            for role, sub in final_df.groupby('dataset_role')
        },
    }
    (output_dir / 'merge_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    if zip_output is not None:
        zip_output = zip_output.resolve()
        zip_output.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = zip_output.with_name(zip_output.name + '.tmp')
        try:
            # Images are already compressed (JPEG/PNG/GIF/WebP), so ZIP_STORED is fast & compact.
            with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED) as archive:
                for path in sorted(output_dir.rglob('*')):
                    if path.is_file():
                        arcname = path.relative_to(output_dir).as_posix()
                        archive.write(path, arcname)
            os.replace(tmp_zip, zip_output)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
        report['zip_size_mb'] = round(zip_output.stat().st_size / 1024 / 1024, 2)
        (output_dir / 'merge_report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

    return report


def parse_args(argv: list[str] | None = None):
    cfg = Config()
    parser = argparse.ArgumentParser(description='整合历史数据集目录与前端导出训练 ZIP 为可直接训练的数据包')
    parser.add_argument('--root', type=Path, default=Path(cfg.DATA_DIR), help='项目根目录')
    parser.add_argument(
        '--legacy-folders',
        nargs='*',
        default=list(cfg.DATASET_FOLDERS),
        help='历史数据集目录名（相对 root）',
    )
    parser.add_argument(
        '--external-folders',
        nargs='*',
        default=list(cfg.EXTERNAL_TEST_FOLDERS),
        help='锁定作为外部测试集的历史目录名',
    )
    parser.add_argument(
        '--extra-dirs',
        nargs='*',
        type=Path,
        default=[Path('数据集')],
        help='包含前端导出 ZIP/目录的附加目录（相对 root 或绝对路径）',
    )
    parser.add_argument('--output', type=Path, default=Path('merged_dataset'), help='整合后训练目录输出路径')
    parser.add_argument('--zip', dest='zip_output', type=Path, default=None, help='可选：同时打包单个可上传 GPU 的训练 ZIP')
    parser.add_argument('--val-fraction', type=float, default=cfg.VALIDATION_FRACTION, help='验证集比例')
    parser.add_argument('--max-images', type=int, default=cfg.MAX_IMAGES_PER_VIDEO, help='每样本最多保留有效图片数')
    parser.add_argument('--seed', type=int, default=cfg.RANDOM_SEED, help='随机种子')
    parser.add_argument('--overwrite', action='store_true', help='覆盖已存在的输出目录')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    extra_dirs = [p if p.is_absolute() else (root / p) for p in args.extra_dirs]
    output_dir = args.output if args.output.is_absolute() else (root / args.output)
    zip_out = None
    if args.zip_output is not None:
        zip_out = args.zip_output if args.zip_output.is_absolute() else (root / args.zip_output)

    report = build_merged_dataset(
        root_dir=root,
        output_dir=output_dir,
        legacy_folders=args.legacy_folders,
        external_folders=args.external_folders,
        extra_source_dirs=extra_dirs,
        validation_fraction=args.val_fraction,
        max_images_per_video=args.max_images,
        random_seed=args.seed,
        zip_output=zip_out,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
