# The Little Book of Deep Learning 中文学习版

本目录基于 `lbdl.pdf` 生成了按章节拆分的双语 Markdown。每个段落均为中文在前、英文原文在后，便于对照学习。

## 章节文件

- [前言](chapters/00-foreword.md)
- [1 机器学习](chapters/01-machine-learning.md)
- [2 高效计算](chapters/02-efficient-computation.md)
- [3 训练](chapters/03-training.md)
- [4 模型组件](chapters/04-model-components.md)
- [5 架构](chapters/05-architectures.md)
- [6 预测](chapters/06-prediction.md)
- [7 生成](chapters/07-synthesis.md)
- [8 算力分野](chapters/08-the-compute-schism.md)
- [遗漏的内容](chapters/09-the-missing-bits.md)
- [参考文献](chapters/10-bibliography.md)

## 学习计划

- [面向 Java 开发者的 8 周学习计划](STUDY_PLAN.md)

## 生成脚本

- `scripts/extract-chapters.mjs`：从 PDF 抽取章节并清理重复文本层。
- `scripts/translate-chapters.mjs`：将英文段落转换为中英对照 Markdown。

PDF 中的数学公式和图中文字由文本层抽取，个别公式可能不如原 PDF 排版清晰；遇到公式推导时建议同步查看 `lbdl.pdf` 原版页面。
