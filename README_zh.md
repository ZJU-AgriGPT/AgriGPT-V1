# AgriGPT
[English](README.md) | [Hugging Face 资源](#hugging-face-资源) | [代码](#代码) | [图](#图) | [引用](#引用)

面向农业问答的领域适配与检索增强生成

## Hugging Face 资源
点击以下链接访问 Hugging Face 上的模型权重、训练数据和评测基准。

[模型权重](https://huggingface.co/ZJU-CCNT/AgriGPT-v1) · [训练数据](https://huggingface.co/datasets/ZJU-CCNT/AgriGPT_SFT_DATA) · [评测基准](https://huggingface.co/datasets/ZJU-CCNT/AgriGPT_benchmark)

## 代码

[推理](scripts/infer.py) · [评估](scripts/evaluate.py) · [评分](scripts/score.py)

[推理依赖](requirements.txt) · [评估依赖](requirements-eval.txt)



## 图

### AgriGPT 概览

AgriGPT 结合持续预训练、监督微调和 Tri-RAG，用于农业问答。概览图还总结了数据集和评测基准。

![AgriGPT 概览](assets/figures/02-overview.png)

### Agri-342k 数据引擎

数据引擎使用蒸馏、抽取和生成；生成阶段包含多智能体审查。

![Agri-342k 数据引擎](assets/figures/01-data.png)

### 多智能体审查示例

该示例展示智能体如何迭代审查并完善一个答案。

![多智能体审查示例](assets/figures/03-review.png)

### 评估指标

雷达图比较了 AgriGPT 与其他模型在自动评估和定性评估指标上的表现。

![评估指标](assets/figures/04-metrics.png)

## 引用

如果这项工作对您有帮助，请引用：

```bibtex
@article{yang2025agrigpt,
  title={Agrigpt: A large language model ecosystem for agriculture},
  author={Yang, Bo and Zhang, Yu and Feng, Lanfei and Chen, Yunkui and Zhang, Jianyu and Xu, Xiao and Aierken, Nueraili and Li, Yurui and Chen, Yuxuan and Yang, Guijun and others},
  journal={arXiv preprint arXiv:2508.08632},
  year={2025}
}
```
