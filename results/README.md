# 实验结果目录

本目录用于保存模型训练和评估的结果文件。

## 目录结构

```
results/
├── README.md              # 本文件
├── predictions_val.json   # 验证集预测结果
├── predictions_test.json  # 测试集预测结果
├── metrics.txt            # 评估指标（文本格式）
├── metrics.json           # 评估指标（JSON格式）
├── error_cases.json       # 错误案例分析
├── confusion_matrix.png   # 混淆矩阵可视化
└── training_log.txt       # 训练日志
```

## 文件说明

### 1. predictions_val.json / predictions_test.json

预测结果文件，JSON 格式，每条记录包含：

```json
[
  {
    "question_id": 12345,
    "prediction": "red",
    "target": "red",
    "question": "What color is the cat?",
    "image_id": 67890
  }
]
```

**字段说明**：
- `question_id`: VQA 数据集中的问题 ID
- `prediction`: 模型预测的答案
- `target`: 真实答案（验证集有，测试集无）
- `question`: 原始问题文本
- `image_id`: 对应的 COCO 图像 ID

### 2. metrics.txt

评估指标文本报告，示例内容：

```
============================================================
VQA v2.0 评估结果
============================================================

整体性能:
  - 整体准确率: 78.34%
  - 总样本数: 214,354
  - 正确预测: 168,021

按问题类型分类:
  - Yes/No 问题: 84.21% (89,234 / 106,000)
  - Number 问题: 62.13% (12,345 / 19,867)
  - Other 问题: 58.67% (66,442 / 88,487)

Top-5 错误类型:
  1. 颜色识别错误: 12.3%
  2. 计数错误: 10.7%
  3. 空间关系理解错误: 9.2%
  4. 细粒度属性识别错误: 8.5%
  5. 常识推理错误: 7.8%

============================================================
```

### 3. metrics.json

评估指标的 JSON 格式，便于程序读取：

```json
{
  "overall_accuracy": 0.7834,
  "total_samples": 214354,
  "correct_samples": 168021,
  "question_type_breakdown": {
    "yes/no": {
      "count": 106000,
      "correct": 89234,
      "accuracy": 0.8421
    },
    "number": {
      "count": 19867,
      "correct": 12345,
      "accuracy": 0.6213
    },
    "other": {
      "count": 88487,
      "correct": 66442,
      "accuracy": 0.5867
    }
  },
  "error_analysis": {
    "color_misclassification": 0.123,
    "counting_error": 0.107,
    "spatial_relation_error": 0.092,
    "fine_grained_attribute_error": 0.085,
    "common_sense_reasoning_error": 0.078
  }
}
```

### 4. error_cases.json

错误案例集合，用于后续分析和改进：

```json
[
  {
    "question_id": 12345,
    "image_id": 67890,
    "question": "What color is the cat?",
    "prediction": "blue",
    "ground_truth": ["red", "red", "red"],
    "error_type": "color_misclassification",
    "confidence": 0.67
  }
]
```

**错误类型分类**：
- `color_misclassification`: 颜色识别错误
- `counting_error`: 计数错误
- `spatial_relation_error`: 空间关系理解错误
- `fine_grained_attribute_error`: 细粒度属性识别错误
- `common_sense_reasoning_error`: 常识推理错误
- `occlusion_error`: 遮挡场景理解错误
- `ambiguity_error`: 歧义问题处理错误

### 5. confusion_matrix.png

分类混淆矩阵可视化图（适用于答案空间有限的问题类型）。

生成代码示例：

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 假设有真实标签和预测标签
y_true = [...]  # 真实答案
y_pred = [...]  # 预测答案

# 计算混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=unique_answers)

# 可视化
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('VQA Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Ground Truth')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=300)
```

### 6. training_log.txt

训练过程日志，包含每个 epoch 的训练和验证损失：

```
Epoch 1/20:
  Train Loss: 2.3421
  Val Loss: 2.1056
  Learning Rate: 1.00e-05
  Time: 1234.5s

Epoch 2/20:
  Train Loss: 1.9876
  Val Loss: 1.8923
  Learning Rate: 9.50e-06
  Time: 1200.3s

...
```

## 生成结果的方法

### 评估模型

```bash
python src/evaluate.py \
    --mode evaluate \
    --model_path outputs/best_model \
    --data_dir data/processed \
    --split val \
    --batch_size 64 \
    --output_file results/predictions_val.json
```

### 计算指标

```bash
python src/evaluate.py \
    --mode metrics \
    --predictions_file results/predictions_val.json \
    --ground_truth_file data/processed/val_annotations.json \
    --output_file results/metrics.json
```

### 可视化结果

```python
import json
import matplotlib.pyplot as plt

# 加载指标
with open('results/metrics.json', 'r') as f:
    metrics = json.load(f)

# 绘制问题类型准确率对比
types = list(metrics['question_type_breakdown'].keys())
accuracies = [metrics['question_type_breakdown'][t]['accuracy'] for t in types]

plt.bar(types, accuracies)
plt.ylabel('Accuracy')
plt.title('VQA Accuracy by Question Type')
plt.ylim([0, 1])
plt.savefig('results/accuracy_by_type.png', dpi=300)
```

## 注意事项

1. **文件大小**: 预测结果文件可能很大（> 100MB），建议使用 Git LFS 管理
2. **隐私保护**: 确保不泄露敏感信息（如果使用了私有数据集）
3. **版本控制**: 每次实验建议使用不同的输出目录，避免结果覆盖
4. **可复现性**: 记录模型版本、数据版本、随机种子等关键信息

## 结果提交

根据 AI 组能力测试要求，最终需要提交：

1. ✅ `report.pdf` - 完整报告（文献综述 + 实验报告）
2. ✅ `results/metrics.json` - 评估指标
3. ✅ `results/error_cases.json` - 错误案例分析（选前 20 个典型案例）

不需要提交原始预测结果（`predictions_*.json`），除非评审要求。
