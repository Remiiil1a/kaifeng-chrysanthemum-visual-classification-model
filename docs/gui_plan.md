# 开封菊花识别 GUI · 执行计划

目标：给现有 YOLO26n 分类模型增加本地桌面界面。选择一张图片或含图片的文件夹后，逐张展示 Top1–Top5 的中文分组名、类别键名和置信度，并能在批次清单中切换图片。

## 边界

- 新增与测试产物只写入工作区；工作区外只读。输入图片不重命名、不修改、不导出。
- 使用现有 `.venv` 的 Python、PyTorch、Ultralytics、Pillow 和标准库 Tkinter/ttk，不新增第三方依赖。
- 沿用 `results/runs/chrys_yolo26n/weights/best.pt`、`model.names` 的 10 个类别键和 README 第 2.2 节的中文类别名；不训练、不改权重。
- 置信度是模型打分，不是准确率。界面不联网，不把文件夹名当真实标签，不计算准确率。
- 审查后修订：推理核心设置 `YOLO_OFFLINE=1` 阻断 Ultralytics 的在线探测；单图重试失败只影响该图；输入只读与任务取消列入验收。

## 已核实基线

- `.venv\Scripts\python.exe` 为 Python 3.14.7；tkinter/ttk 可用，微软雅黑 UI、等宽字体可用；屏幕 1920×1080。
- torch 2.14.1+cu130、CUDA 可用、Ultralytics 8.4.210；`best.pt` 存在（3,208,386 字节），`test/` 有 60 张真实图片。
- 用实际权重加载两张测试图：`model.names` 有 10 类；`probs.data` 形状 `(10,)` 且和为 1；`probs.top5` 与 `probs.top5conf` 按分数降序。加载约 4 秒，首次两张一批约 7 秒。
- `docs/模型问题记录.md` 表明外部网图泛化有限。界面只展示模型候选与打分，并提示低置信度需人工复核。

## 编号计划

1. **核实模型契约与 GUI 技术栈。**
   - 验收：读取现有预测脚本及类别说明，探测真实权重输出并记录；探测命令退出码为 0。
   - 状态：已完成，见上节。

2. **实现只读推理核心、中文映射和核心测试。**
   - 新增 `code/gui_labels.py`、`code/gui_engine.py`、`tests/test_gui_engine.py`：递归枚举支持的图片，按 EXIF 方向转 RGB，用真实权重推理；单图失败不影响其他图片；未知键诚实回退。
   - 验收：`.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_gui_engine.py" -v` 通过。真实图片返回降序 Top5、中文名与键名；损坏图只标自身失败；空目录与不支持的文件有明确错误。
   - 状态：已完成。14 项测试全部通过（含极小概率百分数的科学计数法格式与取消任务用例）；另确认 Ultralytics 会检查缺失的可选扩展并安装，应用层改用其 `ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS` 开关避免再次触发。首次触发时环境曾自动安装 `pi-heif`，不是 GUI 所需。

3. **实现 Tkinter/ttk 主界面。**
   - 新增 `code/gui.py`：顶部“选择图片”“选择文件夹”“重新识别”；左侧预览；右侧 Top1–Top5 表（中文分组名、类别键名、置信度）；底部批次清单与进度、状态。
   - 验收：在 Windows 桌面打开真实窗口；窗口不超出可用屏幕；`py_compile` 通过；截图检查无裁字、遮挡或不可读的主要控件。
   - 状态：已完成。真实窗口在 1920×1080 屏幕上为 1182×882（含标题栏），`py_compile` 通过；实测截图见 `docs/gui_desktop_probe.png`，预览、Top1–Top5 表、批次清单、进度条和底部状态均完整可见。

4. **接通后台推理、逐张回填与异常状态。**
   - 推理在后台线程执行，主线程轮询事件；逐张更新清单行和进度；默认选中首张成功图片；点击其他行切换预览和 Top5。空目录、损坏图片、缺权重显示中文提示，不弹阻塞式错误框。选择新来源时取消旧任务。
   - 验收：新增 `tests/test_gui_window.py`，用真实 Tk root、真实权重和工作区真实图片（单张、含多类图片与损坏图片的临时文件夹）驱动界面。断言行数、Top5 内容、中文名加键名、置信度、选中切换及无效来源状态；测试通过。

   - 状态：已完成。窗口测试 8 项通过，覆盖单张、混合批次与损坏图、无效来源、重新识别、模型加载中取消、推理中取消、首张推理失败后的预览同步和缺权重提示；取消旧任务后只保留新来源的结果。

5. **补充启动入口与说明。**
   - 新增 ASCII 内容的 `启动识别.cmd`（调用 `.venv\Scripts\pythonw.exe`）；在 `README.md` 末尾加简短使用说明和截图。
   - 验收：批处理存在且启动可实测；README 说明开始方式、字段含义、输入只读与“置信度不是准确率”；`git diff --check` 通过。

   - 状态：已完成。`启动识别.cmd` 已实测可启动；README 已补充启动方式、字段含义、输入只读、置信度说明与截图；`git diff --check` 通过。

6. **端到端实测与独立审查。**
   - 用真实窗口操作单张图片与多类别文件夹，确认进度、Top1–Top5、中文分组、键名、批次切换；截图存 `docs/` 并在 README 引用；运行全部相关测试，审查改动并修复发现。
   - 验收：`.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v` 通过；截图显示真实预测结果；`git status --short` 只含预期改动，用户已有修改保持原样。

   - 状态：已完成。全量 22 项测试通过；真实窗口截图显示 60 张测试图的 Top1–Top5 与第 7 张切换结果；`git status --short` 仅含预期改动，用户已有的 `项目演示.pptx` 修改保持原样。

## 预计新增/改动

`docs/gui_plan.md`、`code/gui_labels.py`、`code/gui_engine.py`、`code/gui.py`、`code/gui_candidates.py`、`code/gui_status.py`、`code/gui_texts.py`、`code/gui_widgets.py`、`tests/test_gui_engine.py`、`tests/test_gui_window.py`、`启动识别.cmd`、`README.md` 第七节说明，以及验收截图。
