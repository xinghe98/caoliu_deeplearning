"""
========================================
数据集模块
========================================

包含数据加载和预处理相关的类和函数
"""

import os
import random
import re
import shutil
import stat
import tempfile
import zipfile
import weakref
from contextlib import AbstractContextManager
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold


_IMAGE_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.png', '.gif', '.webp'})


def _list_image_files(folder_path) -> list[str]:
    """List non-hidden image files in a directory as sorted full paths."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    paths = []
    with os.scandir(folder_path) as entries:
        for entry in entries:
            if entry.name.startswith('.'):
                continue
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            _, ext = os.path.splitext(entry.name)
            if ext.lower() in _IMAGE_EXTENSIONS:
                paths.append(entry.path)
    paths.sort()
    return paths


def _is_valid_image(img_path) -> bool:
    """Return True iff img_path points to a non-empty, readable image file."""
    if not img_path or not os.path.isfile(img_path):
        return False
    try:
        if os.path.getsize(img_path) <= 0:
            return False
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            img.convert('RGB')
        return True
    except Exception:
        return False


def _normalise_title(value):
    """Create a conservative duplicate key without changing the model text."""
    if pd.isna(value):
        return ""
    return re.sub(r'\s+', '', str(value).strip().lower())


def _add_group_ids(dataframe):
    """Group exact duplicate links/titles so leakage cannot cross a split."""
    df = dataframe.copy()
    links = df.get('download_link', pd.Series('', index=df.index)).fillna('').astype(str).str.strip()
    titles = df.get('title', pd.Series('', index=df.index)).map(_normalise_title)
    df['_group_id'] = [f'link:{link}' if link else f'title:{title}' for link, title in zip(links, titles)]
    # Rows without either identifier remain isolated rather than being grouped together.
    empty = df['_group_id'].isin(['link:', 'title:'])
    df.loc[empty, '_group_id'] = [f'row:{index}' for index in df.index[empty]]
    return df


def split_train_validation(dataframe, validation_fraction=0.2, random_state=42):
    """Deterministic stratified group split that keeps duplicate content together."""
    if '_group_id' not in dataframe:
        raise ValueError('Dataframe must contain _group_id')
    group_labels = dataframe.drop_duplicates('_group_id').groupby('label').size()
    group_count = dataframe['_group_id'].nunique()
    n_splits = min(5, group_count, int(group_labels.min()))
    if n_splits < 2:
        raise ValueError('至少需要两个不同内容组才能切分训练集和验证集')
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    target = validation_fraction
    best = None
    for train_indices, val_indices in splitter.split(dataframe, dataframe['label'], dataframe['_group_id']):
        ratio_distance = abs(len(val_indices) / len(dataframe) - target)
        class_distance = abs(dataframe.iloc[val_indices]['label'].mean() - dataframe['label'].mean())
        score = ratio_distance + class_distance
        if best is None or score < best[0]:
            best = (score, train_indices, val_indices)
    _, train_indices, val_indices = best
    return (dataframe.iloc[train_indices].reset_index(drop=True),
            dataframe.iloc[val_indices].reset_index(drop=True))


def load_dataset(config):
    """
    加载所有数据集的CSV文件并合并
    
    Args:
        config: 配置对象
        
    Returns:
        合并后的DataFrame，包含所有视频的信息
    """
    all_data = []
    
    for folder in config.DATASET_FOLDERS:
        csv_path = os.path.join(config.DATA_DIR, folder, "index.csv")
        if os.path.exists(csv_path):
            # 读取CSV文件
            df = pd.read_csv(csv_path, encoding='utf-8-sig')
            # 添加数据集来源列，方便后续定位图片
            df['dataset_folder'] = folder
            all_data.append(df)
            print(f"✓ 从 {folder} 加载了 {len(df)} 条数据")
    
    # 合并所有数据
    combined_df = pd.concat(all_data, ignore_index=True)

    # 数据清洗：严格校验标签为整数 0 或 1
    numeric_labels = pd.to_numeric(combined_df['label'], errors='coerce')
    valid_label_mask = numeric_labels.notna() & numeric_labels.isin([0, 1])
    invalid_label_count = int((~valid_label_mask).sum())
    if invalid_label_count > 0:
        print(f"⚠ 移除 {invalid_label_count} 条无效标签记录（缺失或非 0/1）")
    combined_df = combined_df.loc[valid_label_mask].copy()
    combined_df['label'] = numeric_labels.loc[valid_label_mask].astype(int)

    # 过滤掉对应图片文件夹不存在或无可读取图片的记录
    verify_images = getattr(config, 'VERIFY_IMAGES_ON_LOAD', True)
    valid_indices = []
    valid_image_paths_list = []
    skipped_corrupt_images = 0
    for idx, row in combined_df.iterrows():
        video_id = '' if pd.isna(row.get('video_id')) else str(row['video_id'])
        folder_path = os.path.join(
            config.DATA_DIR,
            str(row['dataset_folder']),
            video_id,
        )
        images = _list_image_files(folder_path)
        if verify_images and images:
            readable_images = [p for p in images if _is_valid_image(p)]
            skipped_corrupt_images += len(images) - len(readable_images)
            images = readable_images
        if images:
            valid_indices.append(idx)
            valid_image_paths_list.append(images)

    if skipped_corrupt_images > 0:
        print(f"⚠ 跳过 {skipped_corrupt_images} 张损坏或不可读图片")

    combined_df = combined_df.loc[valid_indices].reset_index(drop=True)
    combined_df['_valid_image_paths'] = valid_image_paths_list
    combined_df = _add_group_ids(combined_df)

    # 同一内容组出现相反标签时无法得到可靠监督信号；明确排除而非偏向正类。
    group_label_counts = combined_df.groupby('_group_id')['label'].nunique()
    conflicting_groups = group_label_counts[group_label_counts > 1].index
    if len(conflicting_groups):
        conflicting_rows = combined_df[combined_df['_group_id'].isin(conflicting_groups)]
        print(f"⚠ 排除 {len(conflicting_rows)} 条标签冲突记录（{len(conflicting_groups)} 个内容组），请人工复核")
        combined_df = combined_df[~combined_df['_group_id'].isin(conflicting_groups)]

    # 保留每个内容组的一条记录，避免重复样本在训练中被放大。
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=['_group_id'], keep='first').reset_index(drop=True)
    if before_dedup != len(combined_df):
        print(f"✓ 移除 {before_dedup - len(combined_df)} 条重复内容记录")

    positive_ratio = (combined_df['label'] == 1).sum() / len(combined_df) * 100 if len(combined_df) > 0 else 0.0
    print(f"\n{'='*50}")
    print(f"数据集统计信息:")
    print(f"{'='*50}")
    print(f"总样本数: {len(combined_df)}")
    print(f"正样本数 (好看=1): {(combined_df['label'] == 1).sum()}")
    print(f"负样本数 (不好看=0): {(combined_df['label'] == 0).sum()}")
    print(f"正负样本比例: {positive_ratio:.2f}%")
    print(f"{'='*50}\n")

    return combined_df


TRAINING_PACKAGE_MAX_FILES = 100_000
TRAINING_PACKAGE_MAX_UNCOMPRESSED_BYTES = 10 * 1024 * 1024 * 1024
_ALLOWED_PACKAGE_SPLITS = frozenset({'train', 'validation', 'production_shadow_test', 'external_test'})


class TrainingPackage(AbstractContextManager):
    """A loaded training package whose temporary extraction is explicitly owned."""

    def __init__(self, dataframe, root: str, temp_dir: str | None):
        self.dataframe = dataframe
        self.root = root
        self._temp_dir = temp_dir
        self._finalizer = weakref.finalize(self, shutil.rmtree, temp_dir, ignore_errors=True) if temp_dir else None

    def close(self) -> None:
        if self._temp_dir:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None
        if self._finalizer:
            self._finalizer.detach()

    def __getitem__(self, key):
        return self.dataframe[key]

    def __getattr__(self, name):
        return getattr(self.dataframe, name)

    def __exit__(self, *_exc) -> None:
        self.close()


def _safe_extract_training_package(archive: zipfile.ZipFile, target: Path) -> None:
    members = archive.infolist()
    if len(members) > TRAINING_PACKAGE_MAX_FILES:
        raise ValueError('训练包文件数量超过限制')
    if len({member.filename for member in members}) != len(members):
        raise ValueError('训练包包含重复文件名')
    total = 0
    for member in members:
        name = member.filename
        destination = (target / name).resolve()
        if not name or Path(name).is_absolute() or not destination.is_relative_to(target.resolve()):
            raise ValueError('训练包包含非法路径')
        if stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError('训练包不能包含符号链接')
        total += member.file_size
        if total > TRAINING_PACKAGE_MAX_UNCOMPRESSED_BYTES:
            raise ValueError('训练包解压后体积超过限制')
    archive.extractall(target)


def _validate_split_manifest(df, split_df):
    required = {'content_id', 'label', 'image_paths'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"训练包 manifest.csv 缺少列: {', '.join(sorted(missing))}")
    if df['content_id'].isna().any() or df['content_id'].astype(str).str.strip().eq('').any() or df['content_id'].duplicated().any():
        raise ValueError('训练包 content_id 必须非空且唯一')
    if split_df is not None:
        if not {'content_id', 'split'}.issubset(split_df.columns):
            raise ValueError('split_manifest.csv 必须包含 content_id 与 split 列')
        if split_df['content_id'].isna().any() or split_df['content_id'].duplicated().any():
            raise ValueError('split_manifest.csv 的 content_id 必须非空且唯一')
        split_map = split_df.set_index('content_id')['split']
        missing_ids = set(df['content_id']) - set(split_map.index)
        extra_ids = set(split_map.index) - set(df['content_id'])
        if missing_ids or extra_ids:
            raise ValueError('split_manifest.csv 必须与 manifest.csv 的 content_id 完全一致')
        df = df.drop(columns=['split'], errors='ignore').copy()
        df['split'] = df['content_id'].map(split_map)
    if 'split' not in df.columns:
        raise ValueError('训练包缺少 split 列，且没有 split_manifest.csv')
    if df['split'].isna().any() or not set(df['split'].astype(str)).issubset(_ALLOWED_PACKAGE_SPLITS):
        raise ValueError('训练包包含缺失或不支持的 split')
    labels = pd.to_numeric(df['label'], errors='coerce')
    if labels.isna().any() or not set(labels.astype(int)).issubset({0, 1}) or not (labels == labels.astype(int)).all():
        raise ValueError('训练包 label 必须为 0 或 1')
    df = df.copy()
    df['label'] = labels.astype(int)
    return df


def load_training_package(package_path, split_manifest=None) -> TrainingPackage:
    """Load a training ZIP/directory; use it as a context manager to clean ZIP extraction."""
    package_path = os.path.abspath(package_path)
    temp_dir = None
    if os.path.isfile(package_path) and package_path.lower().endswith('.zip'):
        temp_dir = tempfile.mkdtemp(prefix='training_package_')
        try:
            with zipfile.ZipFile(package_path) as archive:
                _safe_extract_training_package(archive, Path(temp_dir))
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        root = temp_dir
    else:
        root = package_path

    manifest_path = os.path.join(root, 'manifest.csv')
    if not os.path.isfile(manifest_path):
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise FileNotFoundError(f'训练包缺少 manifest.csv: {manifest_path}')
    try:
        df = pd.read_csv(manifest_path, encoding='utf-8-sig')
        split_path = split_manifest or os.path.join(root, 'split_manifest.csv')
        split_df = pd.read_csv(split_path, encoding='utf-8-sig') if os.path.isfile(split_path) else None
        df = _validate_split_manifest(df, split_df)
    except Exception:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    records = []
    for _, row in df.iterrows():
        split = str(row['split'])
        if split in {'external_test'}:
            # Allowed for evaluation loaders only.
            pass
        raw_image_field = row.get('image_paths')
        image_field = '' if pd.isna(raw_image_field) else str(raw_image_field)
        rel_paths = [part.strip() for part in image_field.split(';') if part.strip()]
        abs_paths = []
        for rel_path in rel_paths:
            path = (Path(root) / rel_path).resolve()
            if Path(rel_path).is_absolute() or not path.is_relative_to(Path(root).resolve()):
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                raise ValueError(f'训练包图片路径非法: {rel_path}')
            if not path.is_file():
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                raise ValueError(f'训练包引用的图片不存在: {rel_path}')
            abs_paths.append(str(path))
        if not abs_paths:
            # Fall back to content image directory.
            folder = os.path.join(root, 'images', str(row.get('content_id', '')))
            abs_paths = _list_image_files(folder)
        if not abs_paths:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise ValueError(f"训练包样本缺少图片: {row['content_id']}")
        raw_group_id = row.get('content_group_id')
        if raw_group_id is None or pd.isna(raw_group_id) or str(raw_group_id).strip() == '':
            group_id = str(row.get('content_id') or row.get('video_id'))
        else:
            group_id = str(raw_group_id).strip()
        records.append({
            'dataset_folder': 'package',
            'video_id': str(row.get('content_id') or row.get('video_id')),
            'title': row.get('title', ''),
            'label': int(row['label']),
            'download_link': row.get('download_link', ''),
            'split': split,
            'image_paths': abs_paths,
            '_group_id': group_id,
            '_package_root': root,
            '_package_temp': temp_dir,
        })
    if not records:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError('训练包没有可用样本')

    package_df = pd.DataFrame(records)
    train_mask = package_df['split'] == 'train'
    if train_mask.any():
        train_df = package_df.loc[train_mask].copy()
        other_df = package_df.loc[~train_mask].copy()

        group_label_counts = train_df.groupby('_group_id')['label'].nunique()
        conflicting_groups = group_label_counts[group_label_counts > 1].index
        if len(conflicting_groups):
            conflicting_rows = train_df[train_df['_group_id'].isin(conflicting_groups)]
            print(
                f"⚠ 训练包 train 切分中排除 {len(conflicting_rows)} 条标签冲突记录"
                f"（{len(conflicting_groups)} 个内容组），请人工复核"
            )
            train_df = train_df[~train_df['_group_id'].isin(conflicting_groups)]

        before_dedup = len(train_df)
        train_df = train_df.drop_duplicates(subset=['_group_id'], keep='first')
        if before_dedup != len(train_df):
            print(f"✓ 训练包 train 切分中移除 {before_dedup - len(train_df)} 条重复内容组记录")

        kept_indices = sorted(train_df.index.tolist() + other_df.index.tolist())
        package_df = package_df.loc[kept_indices].reset_index(drop=True)

    if package_df.empty:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError('训练包没有可用样本')
    return TrainingPackage(package_df, root, temp_dir)


class VideoDataset(Dataset):
    """
    视频数据集类，用于加载图像缩略图和标题文本
    
    继承自PyTorch的Dataset类，实现__len__和__getitem__方法
    """
    
    def __init__(self, dataframe, config, tokenizer, transform=None, is_training=True, package_mode=False):
        """
        初始化数据集
        
        Args:
            dataframe: 包含视频信息的DataFrame
            config: 配置对象
            tokenizer: BERT分词器
            transform: 图像变换操作
            is_training: 是否为训练模式
            package_mode: 是否从训练包显式路径加载图片
        """
        self.df = dataframe.reset_index(drop=True)
        self.config = config
        self.tokenizer = tokenizer
        self.is_training = is_training
        self.package_mode = package_mode or ('image_paths' in self.df.columns)
        
        # 定义图像变换
        if transform is None:
            if is_training:
                # 训练时使用更强的数据增强，抑制小样本过拟合
                self.transform = transforms.Compose([
                    transforms.RandomResizedCrop(
                        config.IMAGE_SIZE,
                        scale=(0.75, 1.0),
                        ratio=(0.85, 1.15),
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(10),
                    transforms.RandomApply(
                        [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05)],
                        p=0.8,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],  # ImageNet均值
                        std=[0.229, 0.224, 0.225]    # ImageNet标准差
                    ),
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
                ])
            else:
                # 验证/测试时不使用数据增强
                self.transform = transforms.Compose([
                    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])
        else:
            self.transform = transform
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.df)
    
    def _subsample_image_paths(self, image_paths):
        """训练时随机对多图样本做子采样，打破图片数量的虚假相关性。"""
        paths = list(image_paths)
        if (
            self.is_training
            and getattr(self.config, 'USE_ADVERSARIAL_AUGMENT', False)
            and len(paths) > 1
        ):
            prob = float(
                getattr(
                    self.config,
                    'IMAGE_SUBSAMPLE_PROB',
                    getattr(self.config, 'SINGLE_IMAGE_DROP_PROB', 0.35),
                )
            )
            if random.random() < prob:
                k = random.randint(1, len(paths) - 1)
                return random.sample(paths, k)
        return paths

    def _load_images(self, folder_path):
        """
        加载视频缩略图

        Args:
            folder_path: 图片文件夹路径

        Returns:
            图像张量列表和有效图片数量
        """
        image_paths = _list_image_files(folder_path)
        return self._load_images_from_path_list(image_paths)
    
    
    def _encode_text(self, title):
        """
        使用BERT分词器编码标题文本

        Args:
            title: 视频标题字符串

        Returns:
            input_ids, attention_mask 张量
        """
        # 处理空标题
        if pd.isna(title) or str(title).strip() == "":
            title = "[PAD]"
        else:
            title = str(title)

        # BERT分词
        encoding = self.tokenizer(
            title,
            padding='max_length',
            truncation=True,
            max_length=self.config.MAX_TEXT_LENGTH,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)

        # 文本 token dropout：抑制小样本下的标题死记硬背
        drop_prob = float(getattr(self.config, 'TEXT_TOKEN_DROP_PROB', 0.0))
        if self.is_training and drop_prob > 0.0:
            special_ids = set()
            for attr in ('cls_token_id', 'sep_token_id', 'pad_token_id'):
                token_id = getattr(self.tokenizer, attr, None)
                if token_id is not None:
                    special_ids.add(int(token_id))
            content_positions = [
                pos for pos in range(attention_mask.size(0))
                if int(attention_mask[pos].item()) == 1
                and int(input_ids[pos].item()) not in special_ids
            ]
            if len(content_positions) >= 3:
                attention_mask = attention_mask.clone()
                drop_candidates = [pos for pos in content_positions if random.random() < drop_prob]
                max_drops = len(content_positions) - 2
                if len(drop_candidates) > max_drops:
                    drop_candidates = random.sample(drop_candidates, max_drops)
                for pos in drop_candidates:
                    attention_mask[pos] = 0

        return input_ids, attention_mask
    
    def _load_images_from_path_list(self, image_paths):
        paths = list(image_paths) if isinstance(image_paths, (list, tuple)) else []
        selected_paths = self._subsample_image_paths(paths)
        target_count = min(len(selected_paths), self.config.MAX_IMAGES_PER_VIDEO)
        if len(selected_paths) < len(paths):
            selected_set = set(selected_paths)
            remaining_paths = [p for p in paths if p not in selected_set]
            candidate_paths = selected_paths + remaining_paths
        else:
            candidate_paths = selected_paths

        images = []
        for img_path in candidate_paths:
            if len(images) >= target_count:
                break
            try:
                with Image.open(img_path) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    images.append(self.transform(img))
            except Exception as exc:
                print(f'警告: 无法加载图片 {img_path}: {exc}')
                continue

        num_images = len(images)
        while len(images) < self.config.MAX_IMAGES_PER_VIDEO:
            images.append(torch.zeros(3, self.config.IMAGE_SIZE, self.config.IMAGE_SIZE))
        return torch.stack(images), num_images

    def __getitem__(self, idx):
        """
        获取单个样本
        
        Args:
            idx: 样本索引
            
        Returns:
            包含图像、文本和标签的字典
        """
        row = self.df.iloc[idx]

        if self.package_mode and 'image_paths' in row and isinstance(row['image_paths'], (list, tuple)):
            images, num_images = self._load_images_from_path_list(row['image_paths'])
        elif '_valid_image_paths' in row and isinstance(row['_valid_image_paths'], (list, tuple)):
            images, num_images = self._load_images_from_path_list(row['_valid_image_paths'])
        else:
            folder_path = os.path.join(
                self.config.DATA_DIR,
                str(row['dataset_folder']),
                str(row['video_id']),
            )
            images, num_images = self._load_images(folder_path)
        
        # 编码文本
        input_ids, attention_mask = self._encode_text(row['title'])
        
        # 获取标签
        label = row['label']
        
        sample_idx = (
            int(row['_sample_idx'])
            if '_sample_idx' in row and pd.notna(row['_sample_idx'])
            else int(idx)
        )
        sample_weight = (
            float(row['_sample_weight'])
            if '_sample_weight' in row and pd.notna(row['_sample_weight'])
            else 1.0
        )

        return {
            'images': images,                        # [MAX_IMAGES, 3, H, W]
            'num_images': num_images,                # 实际图片数量
            'input_ids': input_ids,                  # [MAX_TEXT_LENGTH]
            'attention_mask': attention_mask,        # [MAX_TEXT_LENGTH]
            'label': torch.tensor(label, dtype=torch.float32),
            'video_id': row['video_id'],
            'title': str(row['title']),
            'dataset_folder': row['dataset_folder'],
            'sample_idx': sample_idx,
            'sample_weight': torch.tensor(sample_weight, dtype=torch.float32),
        }
