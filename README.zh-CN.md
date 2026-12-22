# SARR

[English](README.md)

论文 *SARR: Spike-Aware Reversible Representation for Fast Lossless Compression of Spike Camera Streams* 的实现。SARR 对每个像素的相邻脉冲间隔做差，用两位 R4F 标签编码常见残差，再按空间块排列相邻像素的数据。可逆变换和重建可在 CUDA 或 CPU 上运行。CPU 工作线程并行执行各超帧的 Zstandard 压缩和解压。

[项目结构](#项目结构) · [性能结果](#性能结果) · [安装](#安装) · [快速开始](#快速开始) · [编解码](#编解码) · [数据集](#数据集) · [评测](#评测) · [引用与许可证](#引用与许可证)

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [`cli/`](cli/) | 命令入口和共享参数 |
| [`codec/`](codec/) | 编解码调度及 CPU Zstandard 处理 |
| [`container/`](container/) | SARR v1 容器和 R4F 载荷头 |
| [`gpu/`](gpu/) | GPU 变换及工作区 |
| [`dataio/`](dataio/) | packed 输入、数据转换与校验 |
| [`benchmarks/`](benchmarks/) | 单文件和批量评测 |
| [`docs/figures/`](docs/figures/) | PKU 与 Spike-SR 压缩比与吞吐图 |

## 性能结果

压缩比按完整文件计算，吞吐采用端到端测量。各方法使用各自的实现和工作线程配置。

### PKU-High-Speed（9 条序列）

| 编码 | 解码 |
| :---: | :---: |
| <a href="docs/figures/pku-encoding-pareto.png"><img src="docs/figures/pku-encoding-pareto.png" width="450" alt="PKU 编码帕累托图。SARR 在九种方法中压缩比和编码吞吐均最高。"></a> | <a href="docs/figures/pku-decoding-pareto.png"><img src="docs/figures/pku-decoding-pareto.png" width="450" alt="PKU 解码帕累托图。SARR 在九种方法中压缩比和解码吞吐均最高。"></a> |

### Spike-SR（7 条室内序列）

| 编码 | 解码 |
| :---: | :---: |
| <a href="docs/figures/spiksr-encoding-pareto.png"><img src="docs/figures/spiksr-encoding-pareto.png" width="450" alt="Spike-SR 编码帕累托图。SARR 的压缩比为 5.3587×，编码吞吐为 756.26 MiB/s。"></a> | <a href="docs/figures/spiksr-decoding-pareto.png"><img src="docs/figures/spiksr-decoding-pareto.png" width="450" alt="Spike-SR 解码帕累托图。SARR 的压缩比为 5.3587×，解码吞吐为 867.29 MiB/s。"></a> |

## 安装

使用 Windows x64 和 Python 3.11 或 3.12。默认 GPU 后端需要 NVIDIA GPU，以及显卡和驱动支持的 CUDA Toolkit。CuPy 会在首次运行时通过 Toolkit 中的 NVRTC 编译内核。请在仓库根目录运行以下 PowerShell 命令。

### 纯 CPU

在仓库根目录运行以下 PowerShell 命令。CPU 后端使用 NumPy 和 Numba，无需 NVIDIA GPU、CUDA Toolkit 或 CuPy。CPU 和 GPU 后端读写同一种 SARR v1 格式，可以交叉编解码。

```powershell
python -m venv .venv-cpu
$python = '.\.venv-cpu\Scripts\python.exe'
& $python -m pip install -r requirements-cpu.txt
& $python -m cli encode data/scene.packed output/scene.sarr --backend cpu
& $python -m cli decode output/scene.sarr output/scene.restored.packed --backend cpu
& $python -m cli verify data/scene.packed output/scene.restored.packed
& $python -m benchmarks data/scene.packed --output-dir output/cpu --backend cpu
```

首次使用 CPU 编码和解码时，Numba 编译变换内核可能增加耗时。评测在正式测量前预热一轮，并在摘要中记录所用后端。

### CUDA 12.x

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m cli --help
```

### CUDA 11.x

驱动最高支持 CUDA 11.x 时，请使用 [CUDA Toolkit 11.2–11.8](https://developer.nvidia.com/cuda-toolkit-archive) 和与显卡匹配的驱动。例如，CUDA 11.8 随附的 Windows 驱动版本为 522.06。请在独立虚拟环境里安装 CUDA 11 版 CuPy。如果机器装有多个 CUDA Toolkit，可在当前 PowerShell 会话中把 `CUDA_PATH` 指向 CUDA 11 的安装目录。

```powershell
python -m venv .venv-cuda11
$python = '.\.venv-cuda11\Scripts\python.exe'
& $python -m pip install -r requirements-cuda11.txt
& $python -c "import cupy; from cupy.cuda import nvrtc; print(cupy.cuda.runtime.getDeviceCount(), nvrtc.getVersion())"
```

检查命令会显示可见 GPU 数量和 NVRTC 版本。接着运行下面的压缩、解压和校验命令，确认当前显卡可以编译内核并无损恢复数据。

## 快速开始

在仓库根目录运行以下 PowerShell 命令。随仓库提供的 [`example/spikes.dat`](example/spikes.dat) 是用模拟移动亮条生成的无头脉冲 DAT，包含 4,800 帧 400 × 250 位打包数据，共 60,000,000 字节。

### 使用 CPU

先完成[纯 CPU 安装](#纯-cpu)。

```powershell
$python = '.\.venv-cpu\Scripts\python.exe' # 指定 CPU 环境的 Python
$sample = 'example/spikes.dat' # 指定输入样本
$run = "output/quickstart-cpu-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')" # 设置本次输出路径
& $python -m cli encode $sample "$run/spikes.sarr" --backend cpu # 压缩样本
& $python -m cli decode "$run/spikes.sarr" "$run/restored.dat" --backend cpu # 解码恢复数据
& $python -m cli verify $sample "$run/restored.dat" # 逐字节校验
& $python -m benchmarks $sample --output-dir "$run/benchmark" --backend cpu --rounds 1 # 运行 CPU 评测
```

### 使用 CUDA GPU

先完成 [CUDA 12.x](#cuda-12x) 或 [CUDA 11.x](#cuda-11x) 安装。使用 CUDA 11.x 时，将第一行的 `$python` 设为 `'.\.venv-cuda11\Scripts\python.exe'`。

如果虚拟环境路径包含非 ASCII 字符，且 NVRTC 报错找不到 `cupy/complex.cuh`，请在纯 ASCII 路径下创建 CUDA 虚拟环境并安装相同依赖，再将下方的 `$python` 设为该环境中 `Scripts\python.exe` 的绝对路径。

```powershell
$python = '.\.venv\Scripts\python.exe' # 指定 CUDA 环境的 Python
$sample = 'example/spikes.dat' # 指定输入样本
$run = "output/quickstart-gpu-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')" # 设置本次输出路径
& $python -m cli encode $sample "$run/spikes.sarr" --backend gpu # 使用 GPU 压缩
& $python -m cli decode "$run/spikes.sarr" "$run/restored.dat" --backend gpu # 使用 GPU 解码
& $python -m cli verify $sample "$run/restored.dat" # 逐字节校验
& $python -m benchmarks $sample --output-dir "$run/benchmark" --backend gpu --rounds 1 # 运行 GPU 评测
```

每次评测执行一轮预热和一轮正式测量。结果保存在 `$run/benchmark/summary.json` 和 `$run/benchmark/repeats.csv`。

## 编解码

规范 packed 输入包含若干完整的 400 × 250 二值帧，按时间顺序存储。每帧占 12,500 字节，保留源文件的像素行序，字节内从最低位开始打包。布局符合约定的无头 DAT 可以直接编码，支持的带头 DAT 可以先转换。每次运行请使用新的输出路径。

```powershell
& $python -m cli prepare data/capture.dat data/scene.packed --input-format header # 可选，去掉采集头。
& $python -m cli info data/scene.packed # 查看输入帧信息。
& $python -m cli encode data/scene.packed output/scene.sarr # 压缩输入文件。
& $python -m cli info output/scene.sarr # 查看 SARR 容器信息。
& $python -m cli decode output/scene.sarr output/scene.restored.packed # 恢复原始打包帧。
& $python -m cli verify data/scene.packed output/scene.restored.packed # 逐字节比较原始文件和恢复文件。
```

`prepare --input-format raw` 复制无头规范输入并生成元数据文件。`verify` 逐字节比较原始文件与恢复文件，并报告 SHA-256。

### 参数

| 参数 | 默认值 | 适用命令 |
| --- | ---: | --- |
| `--sf-frames` | 1,000 | 编码、评测。每个超帧的帧数，范围 1–10,000。 |
| `--checkpoint-period` | 2 | 编码、评测。以超帧为单位，范围 1–65,535。 |
| `--tile-size` | 25 | 编码、评测。方形空间块边长，可选 1、2、5、10、25、50。 |
| `--zstd-level` | 1 | 编码、评测。范围 1–22。 |
| `--window-log` | 16 | 编码、评测。以 2 为底的窗口大小指数，范围 10–30。 |
| `--workers` | 4 | 编码、解码、评测。CPU Zstandard 工作线程数，范围 1–32。 |
| `--backend` | `gpu` | 编码、解码、评测。可选 `gpu` 或 `cpu`。 |
| `--gpu-slots` | 5 | GPU 后端的编码、解码和评测。工作槽数，范围 1–32。 |
| `--host-buffers` | 2 | GPU 后端的解码和评测。主机锁页输出缓冲数，范围 1–32。 |
| `--max-events` | 100,000,000 | 编码、评测。每个超帧的事件容量。 |
| `--max-escape-bytes` | 300,000,000 | 编码、评测。每个超帧的转义数据容量，单位为字节。 |

两个容量选项用于控制内存用量。处理稀疏数据时可以降低容量，输入超过容量时编码报错。码流中记录的每个脉冲间隔须在 1–65,535 帧内。

### 容器

SARR v1 的扩展名是 `.sarr`，文件标识为四字节 `SARR`，版本号为 `1`。容器包含超帧索引。每个超帧的 R4F 载荷对应一个 Zstandard 帧，并记录压缩数据和解压载荷的 SHA-256。解码器从容器读取超帧长度、检查点周期和 tile 大小。容器也记录编码使用的 Zstandard 等级和请求的窗口。解码器只接收 SARR v1 文件。

## 数据集

| 数据集 | 获取方式 | 相关论文 |
| --- | --- | --- |
| PKU-Spike-High-Speed | 从[北大数据集页面](https://pkuml.org/resources/pku-spike-high-speed.html)下载协议，按页面说明邮件申请学术使用。 | [A Retina-Inspired Sampling Method for Visual Texture Reconstruction, ICME 2019](https://doi.org/10.1109/ICME.2019.00248) |
| Spik-SR（作者页面称 Spike-SR） | 论文使用[室内数据](https://pan.baidu.com/s/1kAeinluYdaROb3829HQWYQ?pwd=2333)，百度网盘提取码为 `2333`。[作者项目页](https://github.com/XIJIE-XIANG/Spike-SR-Reconstruction#readme)也提供室外数据入口。 | [Learning Super-Resolution Reconstruction for High Temporal Resolution Spike Stream, TCSVT 2023](https://doi.org/10.1109/TCSVT.2021.3130147) |
| PKU-Spike-Recon | 从[北大数据集页面](https://pkuml.org/resources/pku-spike-recon-dataset.html)下载协议，按页面说明邮件申请学术使用。 | [Retina-Like Visual Image Reconstruction via Spiking Neural Model, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhu_Retina-Like_Visual_Image_Reconstruction_via_Spiking_Neural_Model_CVPR_2020_paper.pdf) · [ICME 2019 采样方法论文](https://doi.org/10.1109/ICME.2019.00248) |
| momVidarReal2021 | 在 [SpikeCV 的 OpenI 数据集页](https://openi.pcl.ac.cn/Cordium/SpikeCV/datasets)下载 `momVidarReal2021.zip`。 | [SpikeCV: Open a Continuous Computer Vision Era, Science China Information Sciences 2026](https://doi.org/10.1007/s11432-023-4565-6) |

## 评测

```powershell
& $python -m benchmarks data/scene.packed --output-dir output/single
& $python -m benchmarks data/scene.packed data/other.packed --output-dir output/batch --rounds 5
```

默认预热一次，测量五轮。`repeats.csv` 记录每个文件在各轮的编解码耗时、完整容器字节数、BPP 和校验哈希。`summary.json` 记录各测量轮次的合并指标及其中位数。合并 BPP 是总压缩比特数除以总像素帧数，合并吞吐是总输入字节数除以各文件耗时之和。计时包含文件读写和编解码，不计初始化、独立校验和清理。每次往返验证后删除临时编解码文件。

## 引用与许可证

如在研究中使用本代码，请引用论文 *SARR: Spike-Aware Reversible Representation for Fast Lossless Compression of Spike Camera Streams*。代码采用 [MIT 许可证](LICENSE)。
