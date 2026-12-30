# AgriGPT
[简体中文](README_zh.md) | [Hugging Face resources](#hugging-face-resources) | [Code](#code) | [Figures](#figures) | [Citation](#citation)

Domain Adaptation and Retrieval-Augmented Generation for Agricultural Question Answering

## Hugging Face resources
Click the links below to access the model weights, training data, and benchmark on Hugging Face.

[Model weights](https://huggingface.co/ZJU-CCNT/AgriGPT-v1) · [Training data](https://huggingface.co/datasets/ZJU-CCNT/AgriGPT_SFT_DATA) · [Benchmark](https://huggingface.co/datasets/ZJU-CCNT/AgriGPT_benchmark)

## Code

[Inference](scripts/infer.py) · [Evaluation](scripts/evaluate.py) · [Scoring](scripts/score.py)

[Inference dependencies](requirements.txt) · [Evaluation dependencies](requirements-eval.txt)



## Figures

### AgriGPT overview

AgriGPT combines continual pre-training, supervised fine-tuning, and Tri-RAG for agricultural question answering. The overview also summarizes the dataset and benchmark.

![AgriGPT overview](assets/figures/02-overview.png)

### Agri-342k data engine

The data engine uses distillation, extraction, and generation; the generation stage includes multi-agent review.

![Agri-342k data engine](assets/figures/01-data.png)

### Multi-agent review example

This example shows how agents iteratively review and refine an answer.

![Multi-agent review example](assets/figures/03-review.png)

### Evaluation metrics

The radar chart compares AgriGPT and other models across automatic and qualitative evaluation metrics.

![Evaluation metrics](assets/figures/04-metrics.png)

## Citation

If you find this work useful, please cite:

```bibtex
@article{yang2025agrigpt,
  title={Agrigpt: A large language model ecosystem for agriculture},
  author={Yang, Bo and Zhang, Yu and Feng, Lanfei and Chen, Yunkui and Zhang, Jianyu and Xu, Xiao and Aierken, Nueraili and Li, Yurui and Chen, Yuxuan and Yang, Guijun and others},
  journal={arXiv preprint arXiv:2508.08632},
  year={2025}
}
```
