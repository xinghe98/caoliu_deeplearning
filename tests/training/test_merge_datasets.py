"""Unit tests for merge_datasets.py consolidation pipeline."""

import zipfile
from pathlib import Path

import pandas as pd

from dataset import load_training_package
from merge_datasets import build_merged_dataset
from tests.conftest import make_image


def _make_snapshot_zip(zip_path: Path, rows: list[dict], image_colors: dict[str, tuple[int, int, int]]) -> None:
    tmp_root = zip_path.parent / (zip_path.stem + '_staging')
    tmp_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'w') as zf:
        df = pd.DataFrame(rows)
        zf.writestr('manifest.csv', df.to_csv(index=False).encode('utf-8-sig'))
        for rel_path, color in image_colors.items():
            img_file = tmp_root / rel_path
            make_image(img_file, color=color)
            zf.write(img_file, rel_path)


def test_build_merged_dataset_combines_legacy_and_zips_with_dedup_and_conflict_removal(tmp_path):
    # Legacy folder 数据集1 (historical) + 数据集3 (external_test) with 1 conflict across them.
    ds1 = tmp_path / '数据集1'
    ds3 = tmp_path / '数据集3'
    for i in range(6):
        make_image(ds1 / f'v{i}' / 'image_01.jpg', color=(100, i * 20, 50))
    (ds1 / 'v0' / '._hidden.jpg').write_bytes(b'appledouble')
    (ds1 / 'v0' / 'broken.jpg').write_bytes(b'corrupt')

    pd.DataFrame([
        {'video_id': 'v0', 'title': '历史正样本0', 'label': 1, 'download_link': 'magnet:?xt=urn:btih:' + 'a' * 40},
        {'video_id': 'v1', 'title': '历史负样本1', 'label': 0, 'download_link': 'magnet:?xt=urn:btih:' + 'b' * 40},
        {'video_id': 'v2', 'title': '历史负样本2', 'label': 0, 'download_link': 'magnet:?xt=urn:btih:' + 'c' * 40},
        {'video_id': 'v3', 'title': '历史正样本3', 'label': 1, 'download_link': 'magnet:?xt=urn:btih:' + 'd' * 40},
        {'video_id': 'v4', 'title': '历史负样本4', 'label': 0, 'download_link': 'magnet:?xt=urn:btih:' + 'e' * 40},
        {'video_id': 'v5', 'title': '冲突样本5', 'label': 0, 'download_link': 'magnet:?xt=urn:btih:' + 'f' * 40},
    ]).to_csv(ds1 / 'index.csv', index=False, encoding='utf-8-sig')

    for i in range(3):
        make_image(ds3 / f'e{i}' / 'image_01.jpg', color=(50, 100, i * 30))
    pd.DataFrame([
        {'video_id': 'e0', 'title': '外部正样本', 'label': 1, 'download_link': 'magnet:?xt=urn:btih:' + '1' * 40},
        {'video_id': 'e1', 'title': '外部负样本', 'label': 0, 'download_link': 'magnet:?xt=urn:btih:' + '2' * 40},
        {'video_id': 'e2', 'title': '冲突样本5', 'label': 1, 'download_link': 'magnet:?xt=urn:btih:' + 'f' * 40},
    ]).to_csv(ds3 / 'index.csv', index=False, encoding='utf-8-sig')

    # Two exported ZIP snapshots (including .crdownload valid ZIP name): newer updates 1 label and adds new items.
    extra = tmp_path / '数据集'
    extra.mkdir()
    _make_snapshot_zip(
        extra / 'older.crdownload',
        rows=[
            {'content_id': 'p0', 'content_group_id': 'gp0', 'title': '线上样本0', 'label': 1, 'split': 'train',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '3' * 40, 'source_url': '',
             'image_paths': 'images/p0/image_01.jpg'},
            {'content_id': 'p_old_only', 'content_group_id': 'gp_old', 'title': '仅旧包样本', 'label': 0, 'split': 'train',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '4' * 40, 'source_url': '',
             'image_paths': 'images/p_old_only/image_01.jpg'},
        ],
        image_colors={
            'images/p0/image_01.jpg': (10, 20, 30),
            'images/p_old_only/image_01.jpg': (40, 50, 60),
        },
    )
    _make_snapshot_zip(
        extra / 'newer.zip',
        rows=[
            {'content_id': 'p0', 'content_group_id': 'gp0', 'title': '线上样本0', 'label': 0, 'split': 'train',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '3' * 40, 'source_url': '',
             'image_paths': 'images/p0/image_01.jpg'},
            {'content_id': 'p1', 'content_group_id': 'gp1', 'title': '线上正样本1', 'label': 1, 'split': 'train',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '5' * 40, 'source_url': '',
             'image_paths': 'images/p1/image_01.jpg'},
            {'content_id': 'p2', 'content_group_id': 'gp2', 'title': '线上负样本2', 'label': 0, 'split': 'validation',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '6' * 40, 'source_url': '',
             'image_paths': 'images/p2/image_01.jpg'},
            {'content_id': 'p3', 'content_group_id': 'gp3', 'title': '线上正样本3', 'label': 1, 'split': 'train',
             'dataset_role': 'production', 'download_link': 'magnet:?xt=urn:btih:' + '7' * 40, 'source_url': '',
             'image_paths': 'images/p3/image_01.jpg'},
        ],
        image_colors={
            'images/p0/image_01.jpg': (10, 20, 30),
            'images/p1/image_01.jpg': (70, 80, 90),
            'images/p2/image_01.jpg': (110, 120, 130),
            'images/p3/image_01.jpg': (140, 150, 160),
        },
    )

    out_dir = tmp_path / 'merged_dataset'
    out_zip = tmp_path / 'merged_dataset.zip'
    report = build_merged_dataset(
        root_dir=tmp_path,
        output_dir=out_dir,
        legacy_folders=['数据集1', '数据集3'],
        external_folders=['数据集3'],
        extra_source_dirs=[extra],
        validation_fraction=0.2,
        max_images_per_video=5,
        random_seed=42,
        zip_output=out_zip,
        overwrite=True,
    )

    # Expected: 5 clean from ds1 + 2 clean from ds3 + 5 unique from zips = 12 (conflict group 'f'*40 dropped!)
    assert report['final_total_samples'] == 12
    assert report['dedup_stats']['excluded_conflict_groups'] == 1
    assert report['dedup_stats']['cross_snapshot_label_updates'] == 1
    assert report['image_hygiene']['corrupt_images_skipped'] == 1
    assert report['splits']['external_test']['total'] == 2

    # Verify newer snapshot label (0) won for p0 ('3'*40)
    manifest = pd.read_csv(out_dir / 'manifest.csv', encoding='utf-8-sig')
    p0_row = manifest[manifest['content_group_id'] == 'btih:' + '3' * 40]
    assert len(p0_row) == 1
    assert int(p0_row.iloc[0]['label']) == 0

    # Verify BOTH unpacked directory and ZIP package load directly via dataset.load_training_package!
    with load_training_package(out_dir) as pkg_dir:
        assert len(pkg_dir.dataframe) == 12
        assert set(pkg_dir.dataframe['split']) == {'train', 'validation', 'external_test'}
    with load_training_package(out_zip) as pkg_zip:
        assert len(pkg_zip.dataframe) == 12
        assert set(pkg_zip.dataframe['split']) == {'train', 'validation', 'external_test'}
