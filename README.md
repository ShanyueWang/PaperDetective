<h1 align="center">PaperDetective · 论文实验审计</h1>

<p align="center">
  把 PDF、arXiv 或 OpenReview 链接交给 Codex，核查论文中的实验结果。<br>
  报告会标出原文位置、复算结果和误差范围，并说明哪些结论仍缺少证据。
</p>

## 主要功能

| 审计方向 | 可以核查的问题 |
|---|---|
| 表格复算 | 均值、提升幅度和排名是否正确？换回基线原值后，第一名会变吗？ |
| 图形核验 | 曲线和误差带是否符合图注？曲线能否用随机序列重建？ |
| 跨论文比对 | 不同论文是否复用了相同的结果、图表或文字？是否说明了来源？ |
| 实验一致性 | 题量、评分方式、数据划分和评测预算是否支持论文的结论？ |
| 数据溯源 | 能否从代码和日志复算图表？是否遗漏了失败运行或筛选步骤？ |

审计公开论文时，Codex 会按线索联网查找原始论文、历史版本和勘误。私有稿件和日志默认在本地处理。

## 安装

需要 Python 3.10+ 和有权访问此私有仓库的 GitHub 账号。

```bash
git clone https://github.com/ShanyueWang/PaperDetective.git
cd PaperDetective
python3 install.py
```

安装器会自动创建独立的 Python 环境并安装依赖，无需额外的 API Key。

## 使用方法

新开一个 Codex 对话，附上论文或粘贴链接，输入以下任一请求。默认审计全文和附录，报告使用英文，可直接指定语言和范围。

> 用 `$paper-detective` 审计这篇论文，优先检查可能改变主结论的问题，用中文写报告。

| 场景 | 直接告诉 Codex |
|---|---|
| 比较两篇论文 | 用 `$paper-detective` 对比这两篇论文的实验表格和曲线，核查重复结果的来源。 |
| 只查一幅图 | 用 `$paper-detective` 只检查我标出的图，核对均值曲线和误差带。 |
| 投稿前自查 | 用 `$paper-detective` 对照草稿、绘图代码和原始日志，找出无法复算的结果。 |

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
