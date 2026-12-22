# SARR

[简体中文](README.zh-CN.md)

Implementation of *SARR: Spike-Aware Reversible Representation for Fast Lossless Compression of Spike Camera Streams*. SARR differences successive firing intervals at each pixel, encodes common residuals with two-bit R4F tags, and groups nearby pixel streams in tiles. The reversible transform and reconstruction run on either CUDA or CPU. CPU workers compress and decompress the superframes with Zstandard.

[Repository structure](#repository-structure) · [Performance results](#performance-results) · [Install](#install) · [Quick start](#quick-start) · [Encode and decode](#encode-and-decode) · [Datasets](#datasets) · [Benchmark](#benchmark) · [Citation and license](#citation-and-license)

## Repository structure

| Path | Role |
| --- | --- |
| [`cli/`](cli/) | CLI and shared argument handling |
| [`codec/`](codec/) | Encoder and decoder scheduling, host Zstandard processing |
| [`container/`](container/) | SARR v1 container and R4F payload headers |
| [`gpu/`](gpu/) | GPU transforms and workspaces |
| [`dataio/`](dataio/) | Packed input, dataset conversion, and integrity checks |
| [`benchmarks/`](benchmarks/) | Single-file and batch evaluation |
| [`docs/figures/`](docs/figures/) | PKU and Spike-SR compression ratio and throughput plots |

## Performance results

Compression ratios use complete files. Throughput is measured end to end. Each method uses its own implementation and worker configuration.

### PKU-High-Speed (9 sequences)

| Encoding | Decoding |
| :---: | :---: |
| <a href="docs/figures/pku-encoding-pareto.png"><img src="docs/figures/pku-encoding-pareto.png" width="450" alt="PKU encoding Pareto plot. SARR has the highest compression ratio and encoding throughput among the nine methods."></a> | <a href="docs/figures/pku-decoding-pareto.png"><img src="docs/figures/pku-decoding-pareto.png" width="450" alt="PKU decoding Pareto plot. SARR has the highest compression ratio and decoding throughput among the nine methods."></a> |

### Spike-SR (7 indoor sequences)

| Encoding | Decoding |
| :---: | :---: |
| <a href="docs/figures/spiksr-encoding-pareto.png"><img src="docs/figures/spiksr-encoding-pareto.png" width="450" alt="Spike-SR encoding Pareto plot. SARR reaches a 5.3587× compression ratio and 756.26 MiB/s encoding throughput."></a> | <a href="docs/figures/spiksr-decoding-pareto.png"><img src="docs/figures/spiksr-decoding-pareto.png" width="450" alt="Spike-SR decoding Pareto plot. SARR reaches a 5.3587× compression ratio and 867.29 MiB/s decoding throughput."></a> |

## Install

Use Windows x64 with Python 3.11 or 3.12. For the default GPU backend, use an NVIDIA GPU and a CUDA Toolkit supported by your GPU and driver. CuPy uses the toolkit's NVRTC to compile kernels on first use. Run these PowerShell commands from the repository root.

### CPU only

Run these commands from the repository root in PowerShell. The CPU backend uses NumPy and Numba and runs without an NVIDIA GPU, CUDA Toolkit, or CuPy. It reads and writes the same SARR v1 format as the GPU backend.

```powershell
python -m venv .venv-cpu
$python = '.\.venv-cpu\Scripts\python.exe'
& $python -m pip install -r requirements-cpu.txt
& $python -m cli encode data/scene.packed output/scene.sarr --backend cpu
& $python -m cli decode output/scene.sarr output/scene.restored.packed --backend cpu
& $python -m cli verify data/scene.packed output/scene.restored.packed
& $python -m benchmarks data/scene.packed --output-dir output/cpu --backend cpu
```

The first CPU encode and decode may take longer while Numba compiles the transforms. The benchmark runs one warmup before measuring and records the backend in its summary.

### CUDA 12.x

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m cli --help
```

### CUDA 11.x

For drivers limited to CUDA 11.x, use [CUDA Toolkit 11.2–11.8](https://developer.nvidia.com/cuda-toolkit-archive) and the matching driver for your GPU. For example, CUDA 11.8 shipped with Windows driver 522.06. Use a fresh environment for the CUDA 11 build of CuPy. If multiple toolkits are installed, set `CUDA_PATH` to the CUDA 11 toolkit in the current PowerShell session.

```powershell
python -m venv .venv-cuda11
$python = '.\.venv-cuda11\Scripts\python.exe'
& $python -m pip install -r requirements-cuda11.txt
& $python -c "import cupy; from cupy.cuda import nvrtc; print(cupy.cuda.runtime.getDeviceCount(), nvrtc.getVersion())"
```

The check prints the GPU count and NVRTC version. Run the encode, decode and verify commands below to check kernel compilation and round-trip recovery on your GPU.

## Quick start

Run the following PowerShell commands from the repository root. The included [`example/spikes.dat`](example/spikes.dat) is a headerless DAT with 4,800 packed 400 × 250 frames (60,000,000 bytes). A simulated moving bright bar drives the spike pattern.

### Run on CPU

Complete the [CPU installation](#cpu-only) first.

```powershell
$python = '.\.venv-cpu\Scripts\python.exe' # Select the CPU environment.
$sample = 'example/spikes.dat' # Set the input sample.
$run = "output/quickstart-cpu-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')" # Set a new output path.
& $python -m cli encode $sample "$run/spikes.sarr" --backend cpu # Compress the sample.
& $python -m cli decode "$run/spikes.sarr" "$run/restored.dat" --backend cpu # Restore the frames.
& $python -m cli verify $sample "$run/restored.dat" # Compare bytes.
& $python -m benchmarks $sample --output-dir "$run/benchmark" --backend cpu --rounds 1 # Benchmark on CPU.
```

### Run on CUDA GPU

Complete the [CUDA 12.x](#cuda-12x) or [CUDA 11.x](#cuda-11x) installation first. For CUDA 11.x, set `$python` to `'.\.venv-cuda11\Scripts\python.exe'` in the first line.

If NVRTC reports that it cannot open `cupy/complex.cuh` and the virtual environment path contains non-ASCII characters, create the CUDA virtual environment at an ASCII-only path and install the same requirements there. Set `$python` below to the absolute path of that environment's `Scripts\python.exe`.

```powershell
$python = '.\.venv\Scripts\python.exe' # Select the CUDA environment.
$sample = 'example/spikes.dat' # Set the input sample.
$run = "output/quickstart-gpu-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')" # Set a new output path.
& $python -m cli encode $sample "$run/spikes.sarr" --backend gpu # Compress on GPU.
& $python -m cli decode "$run/spikes.sarr" "$run/restored.dat" --backend gpu # Decode on GPU.
& $python -m cli verify $sample "$run/restored.dat" # Compare bytes.
& $python -m benchmarks $sample --output-dir "$run/benchmark" --backend gpu --rounds 1 # Benchmark on GPU.
```

Each benchmark runs one warmup and one measured round. Find the results in `$run/benchmark/summary.json` and `$run/benchmark/repeats.csv`.

## Encode and decode

A canonical packed input contains complete 400 × 250 binary frames in time order. Each frame is 12,500 bytes, with source row order and least-significant-bit-first packing within each byte. Use a compatible, headerless DAT directly or convert a supported capture DAT first. Use fresh output paths.

```powershell
& $python -m cli prepare data/capture.dat data/scene.packed --input-format header # Optional: strip capture headers.
& $python -m cli info data/scene.packed # Inspect the input frames.
& $python -m cli encode data/scene.packed output/scene.sarr # Compress the input.
& $python -m cli info output/scene.sarr # Inspect the SARR container.
& $python -m cli decode output/scene.sarr output/scene.restored.packed # Restore the packed frames.
& $python -m cli verify data/scene.packed output/scene.restored.packed # Compare the original and restored bytes.
```

`prepare --input-format raw` copies canonical headerless input and writes a metadata sidecar. `verify` compares the restored bytes directly and reports their SHA-256.

### Parameters

| Option | Default | Applies to |
| --- | ---: | --- |
| `--sf-frames` | 1,000 | Encode, benchmark. Range 1–10,000. |
| `--checkpoint-period` | 2 | Encode, benchmark. In superframes, range 1–65,535. |
| `--tile-size` | 25 | Encode, benchmark. Square tile edges 1, 2, 5, 10, 25, 50. |
| `--zstd-level` | 1 | Encode, benchmark. Range 1–22. |
| `--window-log` | 16 | Encode, benchmark. Base-2 window size, range 10–30. |
| `--workers` | 4 | Encode, decode, benchmark. CPU Zstandard workers, range 1–32. |
| `--backend` | `gpu` | Encode, decode, benchmark. Select `gpu` or `cpu`. |
| `--gpu-slots` | 5 | Encode, decode, benchmark with the GPU backend. Workspace slots, range 1–32. |
| `--host-buffers` | 2 | Decode and benchmark with the GPU backend. Pinned decoded output buffers, range 1–32. |
| `--max-events` | 100,000,000 | Encode, benchmark. Per-superframe event capacity. |
| `--max-escape-bytes` | 300,000,000 | Encode, benchmark. Per-superframe escape capacity in bytes. |

The two capacity options set memory limits. Lower values reduce memory use for sparse inputs. An input that exceeds either capacity fails without leaving a complete container. Each encoded firing interval must fit in 1–65,535 frames.

### Container

SARR v1 uses the `.sarr` extension, the four-byte `SARR` magic, and version `1`. It stores indexed superframes, one Zstandard frame containing an R4F payload per superframe, and SHA-256 digests of compressed and uncompressed payloads. Decoding reads the superframe length, checkpoint period, and tile size from the container. The container also records the Zstandard level and requested window. The decoder accepts SARR v1 files.

## Datasets

| Dataset | Access | Related papers |
| --- | --- | --- |
| PKU-Spike-High-Speed | Request academic access by email using the agreement on the [PKU dataset page](https://pkuml.org/resources/pku-spike-high-speed.html). | [A Retina-Inspired Sampling Method for Visual Texture Reconstruction, ICME 2019](https://doi.org/10.1109/ICME.2019.00248) |
| Spik-SR (Spike-SR on the authors' page) | SARR uses the indoor sequences. Download the [indoor data](https://pan.baidu.com/s/1kAeinluYdaROb3829HQWYQ?pwd=2333) with Baidu Netdisk code `2333`. The [authors' project page](https://github.com/XIJIE-XIANG/Spike-SR-Reconstruction#readme) also lists the outdoor data. | [Learning Super-Resolution Reconstruction for High Temporal Resolution Spike Stream, TCSVT 2023](https://doi.org/10.1109/TCSVT.2021.3130147) |
| PKU-Spike-Recon | Request academic access by email using the agreement on the [PKU dataset page](https://pkuml.org/resources/pku-spike-recon-dataset.html). | [Retina-Like Visual Image Reconstruction via Spiking Neural Model, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhu_Retina-Like_Visual_Image_Reconstruction_via_Spiking_Neural_Model_CVPR_2020_paper.pdf) · [Retina-inspired sampling paper, ICME 2019](https://doi.org/10.1109/ICME.2019.00248) |
| momVidarReal2021 | Download `momVidarReal2021.zip` from the [SpikeCV dataset page on OpenI](https://openi.pcl.ac.cn/Cordium/SpikeCV/datasets). | [SpikeCV: Open a Continuous Computer Vision Era, Science China Information Sciences 2026](https://doi.org/10.1007/s11432-023-4565-6) |

## Benchmark

```powershell
& $python -m benchmarks data/scene.packed --output-dir output/single
& $python -m benchmarks data/scene.packed data/other.packed --output-dir output/batch --rounds 5
```

The benchmark runs one warmup and five measured rounds by default. It records per-file timings, complete container bytes, bits per pixel per frame (BPP), and verification hashes in `repeats.csv`. `summary.json` contains pooled results by measured round and their medians. Pooled BPP is total compressed bits divided by total pixel-frame samples. Pooled throughput is total input bytes divided by the sum of per-file wall times. Timed runs cover file I/O and codec work. Setup, bytewise verification, and cleanup are outside those intervals. Temporary codec files are removed after each round trip.

## Citation and license

Please cite the accompanying manuscript, *SARR: Spike-Aware Reversible Representation for Fast Lossless Compression of Spike Camera Streams*, when using this code in research. The source is provided under the [MIT License](LICENSE).
