# Kaggle LLM Science Exam 解决方案

本仓库是 [Kaggle - LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam) 竞赛的解决方案代码。任务是让模型基于 Wikipedia 知识回答有一定难度的 STEM 领域五选一选择题，官方评估指标为 **MAP@3**。

方案整体思路：**检索增强生成（RAG）+ 判别式模型微调**，并额外探索了**超大模型（70B）分片推理**的技术路线。

## 文件说明

| 文件 | 作用 | 阶段 |
|---|---|---|
| [llm-se-data-generation-multiquestion.ipynb](llm-se-data-generation-multiquestion.ipynb) | 用 GPT-3.5（LangChain + OpenAI API）读取 Wikipedia STEM 文章，自动生成带答案的五选一选择题，用作训练语料 | 数据生成 |
| [generate_faiss_index.py](generate_faiss_index.py) | 用 `sentence-transformers`（gte-base）将 Wikipedia 文本编码为向量，构建 FAISS `IndexFlatIP` 索引，供检索使用 | 索引构建 |
| [train_deberta_v3_large.py](train_deberta_v3_large.py) | 基于 `microsoft/deberta-v3-large`，用 `AutoModelForMultipleChoice` 微调多选题分类模型，MAP@3 为评估指标 | 模型训练 |
| [inference_deberta_v3_large_RAG.ipynb](inference_deberta_v3_large_RAG.ipynb) | 双路 FAISS 检索（gte-base / gte-large+PCA）获取上下文，分别喂给微调好的 DeBERTa 模型推理并融合结果，低置信度时回退到 backup 模型 | 主推理流程 |
| [inference-platypus2-70b-with-RAG.ipynb](inference-platypus2-70b-with-RAG.ipynb) | 用 `bge-small-en-v1.5` 检索上下文，通过 `ShardedLlama` 类将 Platypus2-70B 按层拆分、异步加载权重，在显存有限的 GPU 上逐层推理 | 大模型分片推理 |

## 整体流程

```
Wikipedia STEM 语料
      │
      ├─► generate_faiss_index.py ──────► FAISS 向量索引
      │                                        │
      ├─► llm-se-data-generation-multiquestion.ipynb ──► 训练用选择题数据集
      │                                        │
      └─► train_deberta_v3_large.py ◄──────────┘
                   │
                   ▼
          微调后的 DeBERTa 模型
                   │
      ┌────────────┴────────────┐
      ▼                         ▼
inference_deberta_v3_large_RAG.ipynb   inference-platypus2-70b-with-RAG.ipynb
   （FAISS 双路检索 + DeBERTa 判别式推理）   （FAISS 检索 + 70B 大模型分层推理）
      │                         │
      └────────────┬────────────┘
                    ▼
              submission.csv
```

## 关键技术点

- **RAG 检索**：使用 `sentence-transformers`（gte-base/gte-large、bge-small-en）编码题干+选项，在 FAISS 索引中检索最相关的 Wikipedia 段落作为上下文，部分环节用 PCA 对向量降维加速检索。
- **多选题建模**：将 `[CLS] context #### question [SEP] option [SEP]` 拼接成 5 个候选输入，用 `AutoModelForMultipleChoice` 做分类，自定义 `DataCollatorForMultipleChoice` 处理 batch 的展平/还原。
- **多路融合 + 置信度回退**：`inference_deberta_v3_large_RAG.ipynb` 中融合两路检索上下文的预测概率，当最高概率 < 0.4 时回退到 backup 模型结果，提升鲁棒性。
- **超大模型分片推理**：`ShardedLlama` 类将 70B 模型按 Transformer 层拆分，通过 `WeightsLoader` 多线程异步加载权重、KV Cache 复用前缀计算，实现在单张/多张有限显存 GPU（如 Kaggle T4）上运行 70B 模型。

## 运行环境

代码原本运行在 Kaggle Notebook 环境（依赖 `/kaggle/input/...` 数据集路径与离线 whl 包），需要：`transformers`、`datasets`、`sentence-transformers`、`faiss-gpu`、`langchain`、`tiktoken`、`accelerate`、`optimum`、`blingfire` 等库，以及 GPU（推理 70B 模型建议多卡）。
