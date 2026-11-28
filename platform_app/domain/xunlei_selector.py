from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
from typing import Any, Literal

CategoryType = Literal['main_video', 'promo_or_small_video', 'junk']

VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    'mp4', 'mkv', 'avi', 'mov', 'wmv', 'ts', 'm2ts', 'mts', 'tp', 'trp',
    'flv', 'f4v', 'webm', 'rmvb', 'rm', 'm4v', 'mpg', 'mpeg', 'm2v',
    'vob', 'asf', '3gp', '3g2', 'ogv', 'divx', 'mxf', 'iso',
})

INCOMPLETE_EXTENSIONS: frozenset[str] = frozenset({
    'xltd', 'td', 'part', 'aria2', 'tmp', 'downloading',
})

NON_VIDEO_AUX_EXTENSIONS: frozenset[str] = frozenset({
    'txt', 'url', 'htm', 'html', 'mht', 'nfo', 'lnk',
    'jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp',
    'apk', 'exe', 'bat', 'cmd', 'zip', 'rar', '7z',
    'srt', 'ass', 'ssa', 'vtt', 'sub', 'idx', 'torrent',
})

AD_KEYWORDS: tuple[str, ...] = (
    '宣传',
    '预告',
    '论坛',
    '最新地址',
    '地址发布',
    '裸聊',
    '赌场',
    '澳门',
    '荷官',
    '棋牌',
    '直播app',
    '扫码',
    '福利群',
    '社区最新',
)

_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\r\n\t\x00-\x1f]')
_WHITESPACE_RE = re.compile(r'\s+')
_RANGE_TOKEN_RE = re.compile(r'^(\d+)(?:-(\d+))?$')

PROMO_MAX_BYTES = 200 * 1024 * 1024
SHORT_VIDEO_MIN_BYTES = 5 * 1024 * 1024

_CATEGORY_ORDER: dict[CategoryType, int] = {
    'main_video': 0,
    'promo_or_small_video': 1,
    'junk': 2,
}


def _clean_segment(raw: str, max_length: int) -> str:
    replaced = _UNSAFE_FILENAME_RE.sub(' ', raw or '')
    collapsed = _WHITESPACE_RE.sub(' ', replaced)
    cleaned = collapsed.strip(' .')
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(' .')
    return cleaned


def sanitize_archive_name(title: str, fallback: str = 'download', max_length: int = 120) -> str:
    limit = max(1, int(max_length))
    cleaned = _clean_segment(title, limit)
    if cleaned:
        return cleaned
    fallback_cleaned = _clean_segment(fallback, limit)
    if fallback_cleaned:
        return fallback_cleaned
    return 'download'[:limit]


def strip_video_extension(name: str) -> str:
    suffix = Path(name).suffix.lower().lstrip('.')
    if suffix in VIDEO_EXTENSIONS:
        stem = name[: len(name) - len(suffix) - 1].rstrip(' .')
        if stem:
            return stem
    return name


def inspect_xunlei_root(resources: list[dict[str, Any]] | None) -> tuple[str, bool]:
    if not resources:
        return '', False
    first = resources[0] if isinstance(resources[0], dict) else {}
    root_name = str(first.get('name') or '').strip()
    if len(resources) == 1:
        nested = (first.get('dir') or {}).get('resources') if isinstance(first.get('dir'), dict) else None
        is_dir = bool(first.get('is_dir')) or isinstance(nested, list)
        return root_name, is_dir
    return root_name, True


def _is_dir_node(node: dict[str, Any]) -> bool:
    if bool(node.get('is_dir')):
        return True
    dir_obj = node.get('dir')
    return isinstance(dir_obj, dict) and isinstance(dir_obj.get('resources'), list)


def _safe_non_negative_int(value: Any, default: int = 0) -> int:
    if value is None or value == '':
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _extract_ext(filename: str) -> str:
    if filename.lower().startswith('_____padding_file_'):
        return ''
    return Path(filename).suffix.lower().lstrip('.')


def is_video_resource(filename: str, mime_type: str = '') -> bool:
    ext = _extract_ext(filename)
    if not ext or ext in INCOMPLETE_EXTENSIONS:
        return False
    if ext in VIDEO_EXTENSIONS:
        return True
    clean_mime = (mime_type or '').strip().lower()
    if clean_mime.startswith('video/') and ext not in NON_VIDEO_AUX_EXTENSIONS:
        return True
    return False


def _has_ad_keyword(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in AD_KEYWORDS)


def flatten_xunlei_resources(
    resources: list[dict[str, Any]] | None,
    min_video_mb: int = 50,
) -> list[dict[str, Any]]:
    if not resources:
        return []

    min_video_bytes = max(0, int(min_video_mb)) * 1024 * 1024
    raw_leaves: list[dict[str, Any]] = []
    zero_claimed = False

    def _walk(nodes: list[dict[str, Any]], prefix_parts: list[str]) -> None:
        nonlocal zero_claimed
        for node in nodes:
            if not isinstance(node, dict):
                continue
            name = str(node.get('name') or '').strip()
            if _is_dir_node(node):
                dir_obj = node.get('dir')
                children = dir_obj.get('resources') if isinstance(dir_obj, dict) else None
                if isinstance(children, list) and children:
                    next_prefix = [*prefix_parts, name] if name else list(prefix_parts)
                    _walk(children, next_prefix)
                continue

            display_name = name or 'unnamed'
            rel_path = '/'.join([*prefix_parts, display_name]) if prefix_parts else display_name

            raw_idx = node.get('file_index')
            parsed_idx: int | None = None
            if raw_idx is not None and raw_idx != '':
                try:
                    idx_val = int(raw_idx)
                    if idx_val >= 0:
                        parsed_idx = idx_val
                        if idx_val == 0:
                            zero_claimed = True
                except (TypeError, ValueError):
                    parsed_idx = None
            elif str(node.get('id') or '').endswith('.0') and not zero_claimed:
                parsed_idx = 0
                zero_claimed = True

            meta_obj = node.get('meta') if isinstance(node.get('meta'), dict) else {}
            mime_type = str(meta_obj.get('mime_type') or node.get('mime_type') or '').strip().lower()

            raw_leaves.append({
                'file_index': parsed_idx,
                'name': display_name,
                'relative_path': rel_path,
                'file_size': _safe_non_negative_int(node.get('file_size'), default=0),
                'ext': _extract_ext(display_name),
                'mime_type': mime_type,
            })

    # Strip single top-level directory root so relative_path stays concise.
    if len(resources) == 1 and isinstance(resources[0], dict) and _is_dir_node(resources[0]):
        top_dir = resources[0].get('dir')
        top_children = top_dir.get('resources') if isinstance(top_dir, dict) else None
        if isinstance(top_children, list):
            _walk(top_children, [])
    else:
        _walk(resources, [])

    if not raw_leaves:
        return []

    # Proto3 zero-value omission recovery: file_index=0 is omitted in JSON when default.
    used_indices = {leaf['file_index'] for leaf in raw_leaves if leaf['file_index'] is not None}
    next_candidate = 0
    for leaf in raw_leaves:
        if leaf['file_index'] is None:
            while next_candidate in used_indices:
                next_candidate += 1
            leaf['file_index'] = next_candidate
            used_indices.add(next_candidate)
            next_candidate += 1

    classified: list[dict[str, Any]] = []
    for leaf in raw_leaves:
        ext = leaf['ext']
        size = leaf['file_size']
        name = leaf['name']
        mime_type = leaf.get('mime_type') or ''
        is_video = is_video_resource(name, mime_type)
        ad_hit = _has_ad_keyword(name)

        if not is_video:
            category: CategoryType = 'junk'
            recommended = False
            reason = '非视频杂项文件'
        elif ad_hit and size < PROMO_MAX_BYTES:
            category = 'promo_or_small_video'
            recommended = False
            reason = '疑似推广或片头片段'
        elif size < min_video_bytes:
            category = 'promo_or_small_video'
            recommended = False
            reason = f'小于 {min_video_mb}MB 阈值'
        else:
            category = 'main_video'
            recommended = True
            reason = '主视频文件'

        classified.append({
            'file_index': int(leaf['file_index']),
            'name': name,
            'relative_path': leaf['relative_path'],
            'file_size': size,
            'ext': ext,
            'category': category,
            'recommended': recommended,
            'reason': reason,
            '_ad_hit': ad_hit,
            '_is_video': is_video,
        })

    # Short-video fallback: if no main_video exists, promote non-ad videos >= 5MB.
    if not any(item['category'] == 'main_video' for item in classified):
        for item in classified:
            if (
                item['_is_video']
                and not item['_ad_hit']
                and item['file_size'] >= SHORT_VIDEO_MIN_BYTES
            ):
                item['category'] = 'main_video'
                item['recommended'] = True
                item['reason'] = '包内主要视频'

    for item in classified:
        item.pop('_ad_hit', None)
        item.pop('_is_video', None)

    classified.sort(
        key=lambda item: (
            _CATEGORY_ORDER[item['category']],
            item['file_index'],
            -item['file_size'],
            item['relative_path'],
        )
    )
    return classified


def compress_sub_file_indices(indices: Iterable[int]) -> str:
    cleaned = sorted({int(value) for value in indices if int(value) >= 0})
    if not cleaned:
        return ''

    ranges: list[str] = []
    start = cleaned[0]
    end = cleaned[0]
    for current in cleaned[1:]:
        if current == end + 1:
            end = current
        else:
            ranges.append(f'{start}-{end}' if end > start else f'{start}')
            start = end = current
    ranges.append(f'{start}-{end}' if end > start else f'{start}')
    return ','.join(ranges)


def parse_sub_file_indices(spec: str) -> list[int]:
    if not spec or not spec.strip():
        return []
    result: set[int] = set()
    for raw_part in spec.split(','):
        part = raw_part.strip()
        if not part:
            continue
        match = _RANGE_TOKEN_RE.match(part)
        if not match:
            continue
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if end < start:
            continue
        result.update(range(start, end + 1))
    return sorted(result)


def _dedupe_filename(stem: str, ext: str, used_lower: set[str]) -> str:
    clean_ext = ext.lower().lstrip('.')
    candidate = f'{stem}.{clean_ext}' if clean_ext else stem
    if candidate.lower() not in used_lower:
        used_lower.add(candidate.lower())
        return candidate

    counter = 2
    while True:
        alt_stem = sanitize_archive_name(stem, fallback='video', max_length=104)
        candidate = f'{alt_stem} ({counter}).{clean_ext}' if clean_ext else f'{alt_stem} ({counter})'
        if candidate.lower() not in used_lower:
            used_lower.add(candidate.lower())
            return candidate
        counter += 1


def _strip_any_known_video_or_trailing_ext(raw_name: str, real_ext: str) -> str:
    stripped = strip_video_extension(raw_name)
    if stripped != raw_name:
        return stripped
    if real_ext:
        suffix = Path(raw_name).suffix.lower().lstrip('.')
        if suffix and suffix == real_ext.lower().lstrip('.'):
            stem = raw_name[: len(raw_name) - len(suffix) - 1].rstrip(' .')
            if stem:
                return stem
    return raw_name


def build_target_video_names(
    archive_name: str,
    files: list[dict[str, Any]],
    custom_file_names: dict[int, str] | None = None,
    *,
    allow_explicit_selected_ext: bool = False,
) -> dict[int, str]:
    """Generate final video filenames keyed by file_index while preserving each file's real extension."""
    if not files:
        return {}

    stem_base = sanitize_archive_name(
        strip_video_extension(archive_name),
        fallback='video',
        max_length=110,
    )
    custom_map: dict[int, str] = {}
    if custom_file_names:
        for key, val in custom_file_names.items():
            if val is None:
                continue
            try:
                custom_map[int(key)] = str(val)
            except (TypeError, ValueError):
                continue

    ordered_files = sorted(
        files,
        key=lambda item: int(item.get('file_index', 0)),
    )

    video_entries: list[tuple[int, str]] = []
    for item in ordered_files:
        f_idx = int(item.get('file_index', 0))
        raw_name = str(item.get('name') or '')
        ext = (str(item.get('ext') or '') or _extract_ext(raw_name)).lower().lstrip('.')
        mime_type = str(item.get('mime_type') or '').strip().lower()
        if ext in INCOMPLETE_EXTENSIONS:
            continue
        if (
            is_video_resource(raw_name or f'video.{ext}', mime_type)
            or (allow_explicit_selected_ext and bool(ext) and ext not in NON_VIDEO_AUX_EXTENSIONS)
            or (not ext and raw_name == f'file_{f_idx}')
        ):
            video_entries.append((f_idx, ext))

    if not video_entries:
        return {}

    total = len(video_entries)
    width = max(2, len(str(total)))
    used_lower: set[str] = set()
    targets: dict[int, str] = {}

    for seq, (f_idx, ext) in enumerate(video_entries, start=1):
        raw_custom = (custom_map.get(f_idx) or '').strip()
        if raw_custom:
            desired_stem = sanitize_archive_name(
                _strip_any_known_video_or_trailing_ext(raw_custom, ext),
                fallback=stem_base,
                max_length=110,
            )
        elif total == 1:
            desired_stem = stem_base
        else:
            desired_stem = f'{stem_base} - {seq:0{width}d}'

        targets[f_idx] = _dedupe_filename(desired_stem, ext, used_lower)

    return targets


def build_leaf_video_names(
    archive_name: str,
    leaf_files: list[dict[str, Any]],
    custom_file_names: dict[int, str] | None = None,
) -> list[tuple[dict[str, Any], str]]:
    """Generate final video filenames directly for VFS leaf video files (e.g. cold magnet or external task)."""
    valid_leaves: list[dict[str, Any]] = []
    for leaf in leaf_files:
        name = str(leaf.get('name') or '').strip()
        if not name:
            continue
        ext = (str(leaf.get('ext') or '') or _extract_ext(name)).lower().lstrip('.')
        if not ext or ext in INCOMPLETE_EXTENSIONS:
            continue
        mime_type = str(leaf.get('mime_type') or '').strip().lower()
        if is_video_resource(name, mime_type):
            valid_leaves.append({**leaf, 'ext': ext, 'mime_type': mime_type})

    if not valid_leaves:
        return []

    synthetic_specs = [
        {
            'file_index': idx,
            'name': leaf['name'],
            'ext': leaf['ext'],
            'mime_type': leaf.get('mime_type', ''),
        }
        for idx, leaf in enumerate(valid_leaves)
    ]
    by_idx = build_target_video_names(archive_name, synthetic_specs, custom_file_names)
    return [(leaf, by_idx[idx]) for idx, leaf in enumerate(valid_leaves) if idx in by_idx]
