<p align="center">
  <img src="docs/banner.svg" width="100%" alt="PaperDetective · 论文实验审计。Figure 4(b) 中 ORPO 的粗线与三条细线均值在第 16 步相差约 1.463 个百分点。">
</p>

<h1 align="center">PaperDetective · 论文实验审计</h1>

<p align="center">
  <b>从一句论文结论，追到一格数字、一条曲线和一份运行记录。</b><br>
  给 Codex 一篇 PDF 或公开链接，取回带原页定位、数值复算、误差界和复现命令的审计报告。
</p>

<p align="center">
  <a href="#install">安装</a> ·
  <a href="#examples">四种用法</a> ·
  <a href="docs/rules.md">33 条规则</a> ·
  <a href="#case">真实案例</a> ·
  <a href="#replay">复核证据</a> ·
  <a href="#license">MIT License</a>
</p>

---

**把基线成绩换回原论文中的数值，第一名会变吗？图中的粗线真是三条细线的平均吗？**

PaperDetective 会先对齐版本、指标、单位和实验条件，再做计算。Python 提取数据、拟合、留出验证并绘制证据图。Codex 回看原页、查找公开原论文与勘误，核查可能的合理解释。每个发现都应能被另一位读者独立复查。

> [!NOTE]
> 支持本地 PDF、arXiv、OpenReview，以及对照论文、LaTeX、绘图数据、代码、日志和补充媒体。使用宿主 Codex 的检索能力，无需额外 API Key、数据库或常驻服务。私有稿件和日志默认在本地处理。

<a id="install"></a>
## 安装

准备 Python 3.10+，使用有权读取本仓库的 GitHub 账号。

```bash
git clone https://github.com/ShanyueWang/PaperDetective.git
cd PaperDetective
python3 install.py
```

安装器优先使用 `uv`，也支持标准库 `venv` 和 `pip`。首次安装需要能获取[运行依赖](requirements.txt)，或已有相应缓存。默认位置如下。

| 目录 | 内容 |
|---|---|
| `~/.codex/skills/paper-detective/` | Skill 入口、七个命令、三个共享模块、方法指南和报告模板 |
| `~/.codex/venvs/paper-detective/` | 独立 Python 环境，包含 PyMuPDF、NumPy、SciPy、Pillow、Matplotlib |

若设置了 `CODEX_HOME`，两个目录均跟随该路径。运行 `python3 install.py --home /path/to/codex-home` 可指定其他位置。安装器按文件核对 SHA-256，在临时目录逐一运行七个 `--help`。发现已有的不同版本会保留现场，供手动比对。可选的 Tesseract 仅用于扫描页，缺少时会记录限制。

新开一个 Codex 对话，输入 `$paper-detective` 并附上论文即可。默认报告为英文。指定中文或其他语言时，Codex 会保留原文中的方法名、指标、图表编号及必要短引文。

<a id="examples"></a>
## 四种用法

| 场景 | 直接告诉 Codex |
|---|---|
| 单篇审计 | 用 `$paper-detective` 审计这篇 PDF，优先复核会改变主结论的问题。用中文写报告。 |
| 比较论文 | 用 `$paper-detective` 比较两篇论文的表格和曲线，检查同一结果是否被用来支持不同的贡献声明。 |
| 只检查一幅图 | 用 `$paper-detective` 只检查物理第 9 页 Figure 4(b)。验算粗线和三条细线的均值，并测试能否重建随机序列。 |
| 投稿前自查 | 用 `$paper-detective` 对照草稿、绘图代码、CSV 和原始日志，找出无法由日志复算的结果，优先检查失败运行和筛选条件。 |

单篇公开论文会按线索追查直接相关的强基线、历史版本、相似工作、官方评测协议与作者澄清。检索范围、实际打开的版本和无法获取的材料逐项记录。用户指定局部范围时只审计该范围。无需自行提表或编写审计配置。

<a id="case"></a>
## 真实案例 · 从 Figure 4(b) 复算一个点

封面图根据 [Agent-Reflex，arXiv v1](https://arxiv.org/pdf/2610.17953v1) 第 9 页的矢量坐标重新绘制。横轴截取 ORPO 的第 0–32 步。橙线对应原图粗线，绿色线是同色三条细线的算术均值。

| 第 16 步 | 原图粗线（%） | 细线均值（%） | 绝对差 | 组合提取误差界 |
|---|---:|---:|---:|---:|
| ORPO | 68.632199 | 70.095216 | **1.463017** | 约 0.000425 |

差值和误差界均以百分点计。两条线的差异超过提取误差。但图注没有明确说粗线代表这三条细线的均值，因此只能排除这一种读法。判断原图能否支持训练稳定性的结论，还需要逐次运行记录和绘图代码。

[查看六组结果、留出验证和未能复现的部分 →](docs/regression.md)

> [!IMPORTANT]
> 能重建数据并不能单独确定数据来源。默认只用前 75% 的点选择模型和拟合参数，尾段留作验证。报告列出纯趋势、候选序列和错误种子对照。如果重建需要输入已观测的粗线，结论只覆盖**相对粗线的差值**。

## 五个模块

| 模块 | 可复查的证据 | 方法 |
|---|---|---|
| **T1–T7** 表格 | 舍入区间、加权统计、固定偏移、仿射拟合、最优对手和恢复原值后的排名 | [表格取证](paper-detective/references/table_forensics.md) |
| **F1–F9** 图形 | 原始路径、坐标标定、分组、均值和误差带、随机流、残差、点集、媒体分层比对 | [实验图取证](paper-detective/references/figure_forensics.md) |
| **C1–C6** 跨论文 | 结果归属、方法改名、消融归因、连续词段、TF-IDF、双向引用和时间线 | [跨论文取证](paper-detective/references/cross_paper.md) |
| **E1–E6** 实验一致性 | 可达整数、分母、重复单位、声明反例、划分交集和预算差异 | [评测协议](paper-detective/references/experiment_consistency.md) |
| **D1–D5** 数据溯源 | 代码路径、手工数组来源、日志复算、CSV 与图形的逐点比对、筛选效果和遗漏运行 | [数据来源](paper-detective/references/data_provenance.md) |

给出 CSV 和论文图时，Codex 会先确认原始列与图例、采样步骤和单位的对应关系。D3 逐点核算原始值、等权或加权均值，D4 比较 EWMA、滑动均值或裁剪前后的误差。缺失步骤保持缺失。

例如，89 道题各做一次、二元评分、等权汇总时，75.28% 可以由 67 道正确得到，75.00% 无法按该精度打印。改成每题四次，267/356 就可以得到 75.00%。宏平均、部分得分和 Pass@K 需要另外核对协议。

<a id="replay"></a>
## 复核证据

```text
audit_results/<paper_id>/<run_id>/
├── report.md             读者报告与逐项复现命令
├── findings.json         稳定 ID、来源定位、每条发现的六项内容和证据路径
├── coverage.json         33 条规则、检查计数、未覆盖对象与原因
├── manifest.json         来源、版本、SHA-256、软件环境与参数
├── extracted/            页面和单元格索引、曲线、声明与结果的对应关系
├── evidence/             数值结果、对照以及复核决定
├── visualizations/       按需输出叠加图、残差图
└── verification_scripts/ 按需保存独立验证程序
```

四种状态分别为 **已验证异常**、**可疑现象**、**未发现异常** 和 **无法验证**。每条发现列明位置、描述、方法、证据、合理解释和结论影响。未提供代码或日志时，数据溯源规则会写明缺失材料。没有独立对照论文时，跨论文检查不计通过。

把原始材料与 `manifest.json` 中的哈希核对，再设置 `PD_INPUT_1`、`PD_INPUT_2` 等输入路径和新的 `PD_OUT`，执行其中的 `reproduction.command`。若使用了复核输入，须一并保留原始 `review-input.json`。`evidence/review.json` 保存处理结果。详细流程见[调查与复核指南](paper-detective/references/investigation.md)。

<details>
<summary><b>命令行复算 · 从任意目录运行</b></summary>

下列命令面向 macOS 和 Linux。它会直接获取上面的公开论文，限定在第 9 页 Figure 4(b)。`--audit` 生成数值初稿。外部检索、来源确认及结论复核由 Codex 结合上下文完成。

```bash
PD_HOME="${CODEX_HOME:-$HOME/.codex}"
PD_SKILL="$PD_HOME/skills/paper-detective"
PD_PYTHON="$PD_HOME/venvs/paper-detective/bin/python"
ENTRY="$PD_SKILL/scripts/extract_pdf.py"

"$PD_PYTHON" "$ENTRY" https://arxiv.org/pdf/2610.17953v1 \
  --pages 9 --figure '4(b)' --audit --render --language zh \
  --out-dir audit_results/figure4b/first
```

可以换用其他 arXiv 或 OpenReview 论文链接。检查整篇论文时去掉 `--pages` 和 `--figure`。遇到访问挑战或限流时，会保留受限原因。审计私有稿件时，使用本地路径和 `--offline`，并在每次复跑时指定新的空目录。

| 入口 | 输入 → 输出 |
|---|---|
| `extract_pdf.py` | 材料 → `index.json`，加 `--audit` 可完成整轮检查 |
| `extract_curves.py` | 页面索引或指定的位图区域 → `curves.json` |
| `check_tables.py` | 表格、声明、协议 → `tables.json` |
| `check_rng.py` | 有序序列 → `rng.json` 和重建图 |
| `check_curves.py` | 对齐序列和分组 → `curve_checks.json` 和差值图 |
| `check_images.py` | 媒体文件或页面索引 → `images.json` |
| `check_similarity.py` | 文本或页面索引 → `similarity.json` |

所有入口支持 `--help` 和 `--out-dir`。正常执行返回 0，缺少可用输入返回 2，解析失败或输出冲突返回 3。混合输入会保留可执行项，须同时检查各阶段的 `issues`。参数语法错误由 argparse 返回 2。

</details>

<a id="development"></a>
## 验收与边界

在仓库根目录创建独立的开发环境。日常审计只需要上面的安装步骤。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check paper-detective tests install.py
ruff format --check paper-detective tests install.py
```

- [规则覆盖表](docs/rules.md)逐项说明输入、执行者、证据落点、无法验证条件和正反例。[语义场景](tests/scenarios.md)保留原始片段与判定标准。
- [公开论文回归](docs/regression.md)区分首次发现、针对性补充验证、已知假设检验和未复现部分，案例专用参数只出现在测试目录中的[回归程序](tests/verify_case.py)，不会随 Skill 安装。
- **误报控制**采用独立表格行、相同趋势的独立曲线、不同打印精度、已披露模拟、共有引用、配对实验及材料缺失等对照。合成对照无法估计真实论文的总体误报率。
- **语义边界**包括 C1–C4、C6 的贡献与时间线，E2–E6 的协议和声明，以及 D1–D5 的实际执行与数据来源。其余规则也需要核对图例、单位、舍入、权重和是否重跑。坐标未标定时只给出图形空间的证据。视频仅比较原始文件字节。
- **材料安全**方面，默认只对外部代码做静态分析。不要执行下载的脚本、宏或反序列化文件。不要将未公开原文用于联网搜索。完整页面、日志、报告和缓存默认留在本地。报告只说明证据所支持的关系与影响，不推断动机。

<p align="center"><a href="paper-detective/SKILL.md">Skill 入口</a> · <a href="paper-detective/assets/report_template.md">报告模板</a> · <a href="docs/regression.md">回归记录</a></p>

<a id="license"></a>
## 许可协议

本项目的原创代码与文档采用 [MIT License](LICENSE)。第三方依赖、论文和数据沿用各自的许可条款。

<details>
<summary>MIT License · Copyright © 2026 ShanyueWang</summary>

```text
MIT License

Copyright (c) 2026 ShanyueWang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
