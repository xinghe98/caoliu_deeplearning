# Design System

## Direction

暗房胶片目录（Darkroom Index）：暖墨色深色底、暖纸白文字与朱柿信号色，内容图像占据注意力中心。适用于局域网内夜间沙发/床头单手手机浏览与桌面键盘高效打标的双重场景。放弃紫色玻璃拟态、装饰性光晕、渐变按钮与胶囊堆砌。

## Color & Semantic Roles

所有颜色使用 OKLCH，中性色带微弱暖棕色调（chroma 0.008–0.018），不使用纯黑 `#000` 或纯白 `#fff`。

- 表面层级：`canvas`（页面底色）、`surface`（一级面板）、`elevated` / `overlay`（按钮与交互抬升面）、`matte`（画廊暗房衬底）。
- 发丝分隔线：`line`（常规分隔）、`line-strong`（按钮边框）、`field-line`（输入框边界）。
- 文字：`ink`（主文字，对 `surface` 对比度约 15:1）、`muted`（次级文字，约 7:1）、`subtle`（辅助说明，在 `surface` / `elevated` 上均 ≥4.5:1）。
- 品牌与交互强调色 `accent`（朱柿 Vermilion）：仅用于当前导航、选中筛选、主操作按钮（`.ui-btn-primary`）、焦点环与键盘可达高亮。实色填充上使用深墨文字 `accent-ink`（对比度 >5.5:1），不在朱柿底上使用白字。
- 语义色彩角色（人工标签、状态与模型建议严格分离）：
  - 人工喜欢：`accent` 实色按钮 / `like` 暖珊瑚文字标签，文案明确为「人工喜欢」。
  - 人工不喜欢：中性 `elevated` 或反白 `ink` 实色（选中态），文案「人工不喜欢」。
  - 已看过 / 已完成 / 在线健康：`jade` 翡翠绿；实色 `bg-jade` 配 `accent-ink` 文字。
  - 模型建议 / 模型预测分 / 模型推理运行：专属冰川青 `model`，配「模型预测」「模型建议」「模型偏好」明确文案，与人工标签永不混色。
  - 排队 / 警告 / 候选待发：`warn` 琥珀色。
  - 异常 / 失败 / 拒绝：`danger` 信号红（按钮统一用 `.ui-btn-danger`）。

## Typography

- 字体族：系统无衬线（`system-ui` / `PingFang SC` / `Microsoft YaHei`）；编号、哈希、URL、进度百分比、指标数值使用等宽 `font-mono` 并配合 `tabular-nums`。
- 标题：固定 rem 字号阶梯（移动 `text-lg`~`text-xl`，桌面 `sm:text-2xl`），`font-semibold`、`tracking-tight`，不使用超大展示字号或流体 `clamp` 标题。
- 输入框在移动端保持 `16px` 字号（`.ui-input` 默认），避免 iOS Safari 聚焦自动放大视口导致布局错位。

## Layout & Surfaces

- 不使用玻璃模糊卡片、发光阴影、渐变文字、侧边色条（>1px border-left/right）、SaaS 指标大卡或嵌套卡片。
- 单层 `.ui-panel` 承载功能分区，内部以 `border-t border-line` 或 `divide-y divide-line` 发丝线分区；指标与参数用「弱化标签 + 等宽数值」内联读数或发丝线 `<dl>` 行，不包成胶囊堆。
- 动效仅表达状态（颜色过渡 150–200ms、加载旋转、骨架脉冲、合成器层 `scaleX` 进度条），指数缓出 `cubic-bezier(0.16, 1, 0.3, 1)`；不制作布局属性（`width`/`top`/`margin`）动画，遵循 `prefers-reduced-motion`。

## Components

共享基础类定义在 `frontend/src/index.css` 的 `@layer components`（Tailwind 工具类可正常覆盖，无需 `!important`）：

- 按钮：`.ui-btn-primary`、`.ui-btn-secondary`、`.ui-btn-ghost`、`.ui-btn-danger`，统一 12px 圆角、最小高度 44px、明确的 hover/focus-visible/disabled 状态，不用 `rounded-full` 胶囊按钮。
- 输入框与下拉框：`.ui-input`（44px 最小高度、`bg-canvas`、移动端 16px 字号）。
- 面板与标签：`.ui-panel`、`.ui-badge`（6px 小圆角状态标签）、`.ui-kbd`（快捷键键帽）、`.scrollbar-none`（横向滑动筛选条隐藏滚动条）。
- 进度条：`.ui-progress` + `.ui-progress-fill`，子元素仅设置 `transform: scaleX(...)`，避免重排。

## Navigation & Responsive Behavior

- 桌面（`lg+`）：左侧固定 240px 侧边栏承载全部 7 个路由、品牌与账户退出；主内容区左移 `lg:pl-60`。
- 手机与平板（`< lg`）：顶部 56px 吸顶栏（品牌 + 当前页名/菜单按钮，预留 `safe-area-inset-top`），点击弹出底部导航抽屉（2 列大触控网格列出全部 7 个页面 + 底部账户与退出登录），支持 Escape、焦点圈定与路由切换自动关闭。
- 待筛选页与内容详情页在手机/平板端将屏幕底部留给拇指可达的标注坞（喜欢 / 不喜欢 / 跳过 / 已看，图标在上文字在下，高度 ≥52px，适配 `safe-area-inset-bottom`），避免与全局底部导航争夺底部空间。全局 Toast 在移动端置顶显示，不遮挡底部标注按钮或弹窗底部确认按钮。

## Xunlei Download Progress Rules (Mobile-Safe)

为解决「推送到迅雷后，下载进度导致手机端显示异常」的问题，进度展示与动作按钮严格解耦：

1. 动作按钮文案保持固定字数（3–4 个汉字）：无记录「推送迅雷」、下载中/排队/暂停「查看进度」、已完成「已下载」、异常/缺失「重新推送」。按钮文字内绝不拼接百分比或动态数值，从根本上消除列宽跳动与相邻按钮挤压。
2. 下载状态独立成块（整块可点击打开管理弹窗，最小高度 44px）：
   - 第一行：固定短文案状态徽标（如「下载中」）+ `min-w-0 truncate` 归档名 + 右侧固定宽度百分比槽（数字部分固定 `w-[3ch]` 等宽右对齐，`8%` 到 `100%` 宽度完全不变）或右箭头。
   - 进度条仅在排队/下载中/暂停时出现，使用 `scaleX` 变换更新，不触发 layout reflow。
   - 底部辅助行单独显示下载速度（`speed_bytes`）或改名后文件名/错误信息，`truncate` 单行截断，宽度变化不外溢。
3. 磁力动作按钮在手机端固定为 `grid-cols-2`（每列 `minmax(0, 1fr)`），`sm:` 才切 3/4 列；所有按钮 `min-w-0 overflow-hidden` 且内部文字 `truncate`，任何 320px 窄屏都不溢出、不重叠。
4. 内容库封面上的下载指示条为底部通栏单行条（`inset-x-2 bottom-2`、`whitespace-nowrap`），短状态文案在左、固定 `w-[3ch]` 百分比在右，永不换行或超出封面边界。

## Accessibility

- 所有交互控件支持键盘可达与 `:focus-visible` 朱柿描边；触控目标在手机上 ≥44px（标注坞按钮 ≥52px）。
- 错误提示使用 `role="alert"`，异步通知使用 `role="status"` + `aria-live="polite"`；弹窗与导航抽屉具备 `role="dialog"`、`aria-modal="true"`、Escape 关闭与打开时锁定背景滚动。
