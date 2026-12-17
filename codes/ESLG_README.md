# ESLG: DDI 事件语义引导的 Label Graph Regularization

本版本在原 MRLF-DDI/codesnew 上新增 DDI 事件语义标签图正则化模块，不改变 MRLF 主干模型结构。

## 新增文件

- `event_label_graph.py`
  - 从 `../data/DDIMDL_DDI_event.csv` 或 `../data/DDI_event.csv` 读取 DDI event 文本描述。
  - 使用 TF-IDF + cosine similarity 构建 event-event semantic label graph。
  - 训练时把 one-hot 标签扩展为语义软标签，形成 ESLG loss。

## 已修改文件

- 6 个训练脚本：
  - `Gridsearch_cross5_final_train_S0_Deng.py`
  - `Gridsearch_cross5_final_train_S1_Deng.py`
  - `Gridsearch_cross5_final_train_S2_Deng.py`
  - `Gridsearch_cross5_final_train_S0_86.py`
  - `Gridsearch_cross5_final_train_S1_86.py`
  - `Gridsearch_cross5_final_train_S2_86.py`

- 6 个测试脚本：
  - `Gridsearch_Deng_S0_test.py`
  - `Gridsearch_Deng_S1_test.py`
  - `Gridsearch_Deng_S2_test.py`
  - `Gridsearch_S0_test.py`
  - `Gridsearch_S1_test.py`
  - `Gridsearch_S2_test.py`

## 关键参数

训练脚本新增：

```bash
--use_eslg 1              # 开启 ESLG，默认 1
--eslg_lambda 0.05        # ESLG loss 权重，建议 0.03/0.05/0.1 网格
--eslg_alpha 0.10         # 语义软标签比例，建议 0.05/0.10/0.15
--eslg_topk 6             # 每个事件类别保留 top-k 语义邻居
--eslg_logit_gamma 0.0    # 验证/测试 logit diffusion，默认 0，先不要开
```

测试脚本新增：

```bash
--use_eslg 1
--eslg_logit_gamma 0.0
```

测试时默认不改变 logits；如果想尝试语义图推理校准，可设置 `--eslg_logit_gamma 0.05` 或 `0.1`。

## 推荐命令

Deng S2：

```bash
python Gridsearch_cross5_final_train_S2_Deng.py \
  --device cuda:0 \
  --n_epochs 50 \
  --use_eslg 1 \
  --eslg_lambda 0.05 \
  --eslg_alpha 0.10 \
  --eslg_topk 6 \
  --eslg_logit_gamma 0.0
```

Ryu S2：

```bash
python Gridsearch_cross5_final_train_S2_86.py \
  --device cuda:0 \
  --n_epochs 50 \
  --use_eslg 1 \
  --eslg_lambda 0.05 \
  --eslg_alpha 0.10 \
  --eslg_topk 6
```

关闭 ESLG 做消融：

```bash
--use_eslg 0
```

## 论文表述建议

ESLG 不使用测试样本或测试标签，只使用固定的 DDI event 文本描述构建类别语义图，因此不会造成测试泄露。它的目标是让语义相近的头部事件类别向尾部事件类别传递监督信号，缓解 one-hot 交叉熵对长尾类别不友好的问题。
