from platform_app.domain.xunlei_selector import (
    build_leaf_video_names,
    build_target_video_names,
    compress_sub_file_indices,
    flatten_xunlei_resources,
    inspect_xunlei_root,
    parse_sub_file_indices,
    sanitize_archive_name,
)

MB = 1024 * 1024


def test_sanitize_archive_name_handles_smb_unsafe_chars_dots_and_fallback():
    assert sanitize_archive_name('  [HD] 标题: 第一话 / 01 * ? " < > | \r\n\t...  ') == '[HD] 标题 第一话 01'
    assert sanitize_archive_name('...   ...', fallback='btih:abcdef1234') == 'btih abcdef1234'
    assert sanitize_archive_name('', fallback='...') == 'download'

    long_title = 'A' * 80 + '.' + 'B' * 80
    truncated = sanitize_archive_name(long_title, max_length=81)
    assert len(truncated) <= 81
    assert not truncated.endswith('.')
    assert not truncated.endswith(' ')


def test_compress_and_parse_sub_file_indices_roundtrip():
    assert compress_sub_file_indices([]) == ''
    assert compress_sub_file_indices([0]) == '0'
    assert compress_sub_file_indices([0, 2, 3, 4, 7]) == '0,2-4,7'
    assert compress_sub_file_indices([7, 3, 2, 2, 0, -1, 4, 8]) == '0,2-4,7-8'

    assert parse_sub_file_indices('') == []
    assert parse_sub_file_indices('0, 2-4, 7') == [0, 2, 3, 4, 7]
    assert parse_sub_file_indices('5-5,1-3,2,invalid,9-4') == [1, 2, 3, 5]


def test_flatten_xunlei_resources_recovers_proto3_omitted_zero_index_and_filters_ads():
    resources = [
        {
            'id': 'root_hash',
            'name': '[某社区] 合集大礼包',
            'is_dir': True,
            'dir': {
                'resources': [
                    # Proto3 omits file_index=0; id ends with .0
                    {
                        'id': 'root_hash.0',
                        'name': '澳门皇冠赌场裸聊荷官在线.mp4',
                        'file_size': str(45 * MB),
                    },
                    {
                        'id': 'root_hash.1',
                        'name': '最新地址发布页.html',
                        'file_index': 1,
                        'file_size': 2048,
                    },
                    {
                        'id': 'root_hash.2',
                        'name': '_____padding_file_0_bitcomet',
                        'file_index': 2,
                        'file_size': 512000,
                    },
                    {
                        'id': 'sub_cd1',
                        'name': 'CD1',
                        'is_dir': True,
                        'dir': {
                            'resources': [
                                {
                                    'id': 'root_hash.3',
                                    'name': 'Part_A.MKV',
                                    'file_index': 3,
                                    'file_size': str(1200 * MB),
                                },
                                {
                                    'id': 'root_hash.4',
                                    'name': '片头短片.mp4',
                                    'file_index': 4,
                                    'file_size': 12 * MB,
                                },
                            ],
                        },
                    },
                    {
                        'id': 'root_hash.5',
                        'name': 'Part_B.mp4',
                        'file_index': 5,
                        'file_size': 950 * MB,
                    },
                ],
            },
        }
    ]

    root_name, is_dir = inspect_xunlei_root(resources)
    assert root_name == '[某社区] 合集大礼包'
    assert is_dir is True

    items = flatten_xunlei_resources(resources, min_video_mb=50)
    assert len(items) == 6

    # Sorted order: main_video first, then promo_or_small_video, then junk
    categories = [item['category'] for item in items]
    assert categories == [
        'main_video',
        'main_video',
        'promo_or_small_video',
        'promo_or_small_video',
        'junk',
        'junk',
    ]

    main_items = [item for item in items if item['category'] == 'main_video']
    assert [item['file_index'] for item in main_items] == [3, 5]
    assert main_items[0]['relative_path'] == 'CD1/Part_A.MKV'
    assert main_items[0]['ext'] == 'mkv'
    assert main_items[0]['recommended'] is True
    assert main_items[1]['relative_path'] == 'Part_B.mp4'

    ad_item = next(item for item in items if item['file_index'] == 0)
    assert ad_item['category'] == 'promo_or_small_video'
    assert ad_item['recommended'] is False
    assert '推广' in ad_item['reason']

    small_item = next(item for item in items if item['file_index'] == 4)
    assert small_item['category'] == 'promo_or_small_video'
    assert small_item['recommended'] is False
    assert '50MB' in small_item['reason']


def test_flatten_xunlei_resources_single_file_without_index_and_short_video_fallback():
    # Single-file magnet where file_index is omitted and video is 18MB (< 50MB threshold, >= 5MB)
    resources = [
        {
            'id': 'single_leaf_without_dot_zero',
            'name': '精彩短片实拍.mp4',
            'file_size': 18 * MB,
        }
    ]
    root_name, is_dir = inspect_xunlei_root(resources)
    assert root_name == '精彩短片实拍.mp4'
    assert is_dir is False

    items = flatten_xunlei_resources(resources, min_video_mb=50)
    assert len(items) == 1
    assert items[0]['file_index'] == 0
    assert items[0]['category'] == 'main_video'
    assert items[0]['recommended'] is True
    assert items[0]['reason'] == '包内主要视频'


def test_flatten_xunlei_resources_does_not_promote_ad_videos_in_short_video_fallback():
    resources = [
        {
            'id': 'pack',
            'name': 'pack',
            'is_dir': True,
            'dir': {
                'resources': [
                    {
                        'id': 'pack.0',
                        'name': '福利群扫码进群宣传.mp4',
                        'file_size': 25 * MB,
                    },
                    {
                        'id': 'pack.1',
                        'name': 'readme.txt',
                        'file_index': 1,
                        'file_size': 1024,
                    },
                ]
            },
        }
    ]
    items = flatten_xunlei_resources(resources, min_video_mb=50)
    assert [item['recommended'] for item in items] == [False, False]
    assert items[0]['category'] == 'promo_or_small_video'
    assert items[1]['category'] == 'junk'


def test_build_target_video_names_single_multi_custom_and_extension_iron_law():
    # 1) Single video -> {stem}.{ext} with lowercase real extension
    single = build_target_video_names(
        '[高清] 番号: 特别篇...mp4',
        [{'file_index': 2, 'name': 'STREAM_RAW.MKV'}],
    )
    assert single == {2: '[高清] 番号 特别篇.mkv'}

    # 2) Multi-video -> sorted by file_index with zero-padded sequence numbers
    multi = build_target_video_names(
        '经典合集',
        [
            {'file_index': 5, 'name': 'B.MKV'},
            {'file_index': 1, 'name': 'A.MP4'},
            {'file_index': 2, 'name': 'cover.jpg'},
        ],
    )
    assert multi == {
        1: '经典合集 - 01.mp4',
        5: '经典合集 - 02.mkv',
    }

    # 3) Custom file names: strips wrong suffix, preserves real suffix, and deduplicates collisions
    custom = build_target_video_names(
        '合集',
        [
            {'file_index': 0, 'name': 'raw1.MKV'},
            {'file_index': 3, 'name': 'raw2.MKV'},
            {'file_index': 4, 'name': 'raw3.mp4'},
        ],
        custom_file_names={
            0: '自定义标题.mp4',
            3: '自定义标题.avi',
            4: '   ',
        },
    )
    assert custom == {
        0: '自定义标题.mkv',
        3: '自定义标题 (2).mkv',
        4: '合集 - 03.mp4',
    }

    # 4) Leaf video naming skips incomplete temp extensions (.xltd/.td/.part/.aria2) and non-video files
    leaves = [
        {'id': 'f1', 'name': 'downloading.mp4.xltd', 'ext': 'xltd'},
        {'id': 'f1b', 'name': 'partial.mkv.part', 'ext': 'part'},
        {'id': 'f2', 'name': 'DISC1.MP4'},
        {'id': 'f3', 'name': 'readme.txt'},
    ]
    leaf_pairs = build_leaf_video_names('冷门整包作品', leaves)
    assert len(leaf_pairs) == 1
    assert leaf_pairs[0][0]['id'] == 'f2'
    assert leaf_pairs[0][1] == '冷门整包作品.mp4'


def test_multi_format_containers_and_mime_type_video_detection():
    # Mixed video container pack (.mkv, .avi, .wmv, .ts, .rmvb, .vob, .mts + rare .dav with video/* mime_type)
    resources = [
        {
            'id': 'mixed_root',
            'name': '全格式测试包',
            'is_dir': True,
            'dir': {
                'resources': [
                    {'id': 'm.0', 'name': 'clip_a.MKV', 'file_index': 0, 'file_size': 120 * MB},
                    {'id': 'm.1', 'name': 'clip_b.AVI', 'file_index': 1, 'file_size': 110 * MB},
                    {'id': 'm.2', 'name': 'clip_c.WMV', 'file_index': 2, 'file_size': 105 * MB},
                    {'id': 'm.3', 'name': 'clip_d.TS', 'file_index': 3, 'file_size': 130 * MB},
                    {'id': 'm.4', 'name': 'clip_e.RMVB', 'file_index': 4, 'file_size': 95 * MB},
                    {
                        'id': 'm.5',
                        'name': 'cam_raw.dav',
                        'file_index': 5,
                        'file_size': 80 * MB,
                        'meta': {'mime_type': 'video/x-dav'},
                    },
                    {
                        'id': 'm.6',
                        'name': 'unfinished.mkv.td',
                        'file_index': 6,
                        'file_size': 80 * MB,
                        'meta': {'mime_type': 'video/x-matroska'},
                    },
                ]
            },
        }
    ]
    flattened = flatten_xunlei_resources(resources, min_video_mb=50)
    recommended = [item for item in flattened if item['recommended']]
    assert [item['file_index'] for item in recommended] == [0, 1, 2, 3, 4, 5]
    assert [item['ext'] for item in recommended] == ['mkv', 'avi', 'wmv', 'ts', 'rmvb', 'dav']

    # .td temp file is never recommended even if mime_type says video/*
    td_item = next(item for item in flattened if item['file_index'] == 6)
    assert td_item['category'] == 'junk'
    assert td_item['recommended'] is False

    targets = build_target_video_names(
        '多格式典藏合集',
        [
            {**item, 'mime_type': 'video/x-dav' if item['ext'] == 'dav' else ''}
            for item in recommended
        ],
    )
    assert targets == {
        0: '多格式典藏合集 - 01.mkv',
        1: '多格式典藏合集 - 02.avi',
        2: '多格式典藏合集 - 03.wmv',
        3: '多格式典藏合集 - 04.ts',
        4: '多格式典藏合集 - 05.rmvb',
        5: '多格式典藏合集 - 06.dav',
    }
