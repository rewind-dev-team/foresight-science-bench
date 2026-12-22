# Foresight Science

[English](README.md) · 1.0.0 · Python 3.11 及以上

Foresight Science 包含 50 道科学编程题。每道题只向模型提供一次题面，
模型生成的同一个程序需要分别在 A、B 两组数据上运行。两组都在各自的
限时内通过数值校验，该题才算通过。

题面另有[输出约束](docs/METRICS.md#feasibility-checks)时，结果还需在规定的数值余量内满足这些约束。

## 本地使用

在代码目录检查命令行和运行离线测试。

```sh
python -m foresight_science --help
python -m unittest discover -s tests -v
```

按[快速入门](docs/QUICKSTART.md)安装命令行并构建 Linux 容器。
将配套 HF 数据集解压到 `../huggingface`，保留里面的评测 ZIP 原样。
该 ZIP 含测试输入和真值，请只向模型提供题面。

```sh
foresight download --source ../huggingface
foresight verify
foresight grade --task fs-09 --submission examples/zeros.py
```

安装 CLI 并解压 HF 数据后，运行 `python tests/acceptance.py --source ../huggingface`
即可完成[公开自检](docs/ACCEPTANCE.md)，无需 Docker、API 密钥或参考解。

上面的判分示例故意提交错误答案，预期退出码为 1。实际评测前请查看
[模型配置](docs/EVALUATION.md)，确认服务商和 API 费用。

## 校验范围

`foresight verify` 校验缓存中的评测 ZIP 及其内部文件。加上
`--data ../huggingface` 可直接校验数据目录里的评测 ZIP。
若要同时校验题面、Parquet、元数据、判分配置、两组目标的容差区间和文件哈希，
请在源码根目录执行以下命令。校验会检查全部八个必需文件，允许已知的 Git 和 HF 下载辅助文件。
发布前在命令末尾加上 `--strict` 可拒绝额外的下载文件。

```sh
python -m pip install -r tools/hf/requirements.txt
python tools/hf/catalog.py verify --output ../huggingface
```

## 使用文档

- [题目结构](docs/DATA_CONSTRUCTION.md)与[数据安装](docs/DATASET.md)
- [评测流程](docs/METHODOLOGY.md)、[评分指标](docs/METRICS.md)与[适用范围](docs/LIMITATIONS.md)
- [集成测试](docs/ACCEPTANCE.md)与[打包检查](docs/RELEASE.md)
- [贡献指南](CONTRIBUTING.md)、[安全反馈](SECURITY.md)与[引用方式](CITATION.cff)

授权和再分发条款待确定，详见 [LICENSE](LICENSE)。
