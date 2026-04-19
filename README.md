# 慧眼双眸演示系统

## 项目定位

本仓库用于承载“慧眼双眸”双模态车辆检测作品的本地演示系统。演示系统负责加载已经训练完成的双模态 OBB 模型，展示静态图片对与伪视频素材上的检测效果，并为答辩录屏与文档截图提供统一入口。

## 稳定架构事实

- 推理核心继续复用外部训练仓库中的改造版 Ultralytics 8.2.103。
- 模型权重默认使用外部训练仓库中的双模态 OBB 权重。
- 输入为 6 通道双模态张量，顺序固定为 `RGB(前 3 通道) + IR(后 3 通道)`。
- 检测任务为 OBB 旋转框检测，界面展示时统一使用四点多边形绘制。
- 动态演示素材采用“方案 A”：对一对静态 RGB/IR 图做完全一致的几何变换，离线生成同步伪视频帧序列与可选 MP4。
- 界面技术栈采用 `PySide6 + Python`，不引入前后端分离架构。

## 目录骨架

```text
4Cdemo/
├── AGENTS.md
├── CLAUDE.md
├── README.md
├── docs/
│   └── DESIGN.md
├── scripts/
├── src/
│   └── huiyan_demo/
└── 慧眼双眸_演示系统开发规范.md
```

## 运行环境

- 推荐直接复用外部训练仓库已经安装好 `torch / ultralytics / PySide6` 的 Python 环境。
- Python 版本目标：`3.12`
- 主要依赖：`PySide6`、`opencv-python`、`numpy`、`torch`

## 开发命令

```powershell
python -m compileall src scripts
python scripts/build_pseudo_video.py --help
python scripts/prepare_demo_assets.py --help
python scripts/run_demo.py
```

## 文档入口

- 方案与界面设计：[docs/DESIGN.md](docs/DESIGN.md)
- 协作规则：[AGENTS.md](AGENTS.md)
- 当前进度与任务看板：[CLAUDE.md](CLAUDE.md)
- 原始需求规格：[慧眼双眸_演示系统开发规范.md](慧眼双眸_演示系统开发规范.md)

## 路径配置

所有默认硬编码路径都统一收敛到：

- [src/huiyan_demo/path_defaults.py](src/huiyan_demo/path_defaults.py)

如果你把仓库迁移到另一台机器，或外部训练仓库位置发生变化，只需要修改这一份文件。

其中最关键的几个默认值包括：

- 外部训练仓库根目录
- 默认模型权重路径
- 默认素材根目录 `assets/samples_curated/`
- 默认输入尺寸、阈值与窗口标题

## Quick Start

先根据你的机器实际情况，修改 [src/huiyan_demo/path_defaults.py](src/huiyan_demo/path_defaults.py) 中的默认路径。

然后在已经装好依赖的 Python 环境中执行：

```powershell
python scripts\run_demo.py
```

若要先生成一个同步伪视频素材包，可执行：

```powershell
python scripts\build_pseudo_video.py `
  --rgb "<你的 RGB 原图路径>" `
  --ir "<你的 IR 原图路径>" `
  --output-dir "assets\samples_curated\case01" `
  --export-mp4
```

生成完成后重新打开演示系统，即可在左侧“本地示例”中看到该素材包。

若要一次性准备本地静态图库与伪视频样例，可执行：

```powershell
python scripts\prepare_demo_assets.py
```

默认会在 `assets/samples_curated/` 下生成：

- 30 个从训练集随机抽取的静态案例
- 4 个用于动态展示的伪视频案例

其中动态案例固定使用 `00026`、`00076`、`00111` 与 `00044-00051` 中随机 1 张原图，且不会与静态案例重复。界面中也可以通过“选择素材目录”直接指定一个素材根目录，或直接选择某个单独案例目录运行可视化。
