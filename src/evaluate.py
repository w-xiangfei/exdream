#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估脚本 - BLIP VQA 模型评估与推理
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import BlipProcessor, BlipForQuestionAnswering
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))
from src.data_loader import VQADataset, create_data_loader, collate_fn


# 设置日志
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class Evaluator:
    """BLIP VQA 模型评估器"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        初始化评估器
        
        Args:
            model_path: 模型路径
            device: 设备 ('cuda' 或 'cpu')
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() and device == "cuda" else "cpu")
        
        logger.info(f"正在加载模型: {model_path}")
        logger.info(f"设备: {self.device}")
        
        # 加载模型和处理器
        self.processor = BlipProcessor.from_pretrained(model_path)
        self.model = BlipForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("✅ 模型加载成功")
    
    def evaluate(
        self,
        data_dir: str,
        split: str = "val",
        batch_size: int = 64,
        output_file: str = None
    ) -> Dict:
        """
        在数据集上评估模型
        
        Args:
            data_dir: 数据目录
            split: 数据集划分
            batch_size: 批次大小
            output_file: 输出文件路径
        
        Returns:
            评估指标字典
        """
        logger.info(f"正在评估 {split} 数据集...")
        
        # 创建数据加载器
        dataset = VQADataset(
            data_dir=data_dir,
            split=split,
            processor_name=None,  # 已加载
            max_length=32
        )
        dataset.processor = self.processor  # 使用已加载的 processor
        
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=4,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        # 评估
        all_predictions = []
        all_targets = []
        all_question_ids = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                # 将数据移到设备
                inputs = {
                    'pixel_values': batch['pixel_values'].to(self.device),
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device)
                }
                
                # 生成答案
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=32,
                    num_beams=5,
                    early_stopping=True
                )
                
                # 解码预测
                predictions = self.processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True
                )
                
                # 收集结果
                all_predictions.extend(predictions)
                all_question_ids.extend(batch['question_id'])
                
                if 'target_answer' in batch:
                    all_targets.extend(batch['target_answer'])
        
        # 计算指标
        results = {}
        
        if all_targets:
            # 计算准确率
            correct = sum([
                1 for pred, target in zip(all_predictions, all_targets)
                if pred.strip().lower() == target.strip().lower()
            ])
            accuracy = correct / len(all_predictions)
            results['accuracy'] = accuracy
            
            logger.info(f"准确率: {accuracy * 100:.2f}%")
        
        # 保存预测结果
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            predictions_data = [
                {
                    'question_id': qid,
                    'prediction': pred,
                    'target': target if all_targets else None
                }
                for qid, pred, target in zip(
                    all_question_ids,
                    all_predictions,
                    all_targets if all_targets else [None] * len(all_predictions)
                )
            ]
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(predictions_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ 预测结果已保存: {output_file}")
            results['predictions_file'] = output_file
        
        return results
    
    def inference(
        self,
        image_path: str,
        question: str
    ) -> str:
        """
        单张图片推理
        
        Args:
            image_path: 图片路径
            question: 问题
        
        Returns:
            预测答案
        """
        from PIL import Image
        
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 处理输入
        inputs = self.processor(
            images=image,
            text=question,
            return_tensors="pt"
        ).to(self.device)
        
        # 生成答案
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_length=32)
        
        # 解码答案
        answer = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]
        
        return answer
    
    def compute_metrics(
        self,
        predictions_file: str,
        ground_truth_file: str,
        output_file: str = None
    ):
        """
        计算详细评估指标
        
        Args:
            predictions_file: 预测结果文件
            ground_truth_file: 真实标签文件
            output_file: 输出指标文件
        """
        logger.info("正在计算评估指标...")
        
        # 加载预测结果
        with open(predictions_file, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        
        # 加载真实标签
        with open(ground_truth_file, 'r', encoding='utf-8') as f:
            ground_truth = json.load(f)
        
        # 构建 question_id -> answers 映射
        gt_dict = {}
        for ann in ground_truth['annotations']:
            qid = ann['question_id']
            if qid not in gt_dict:
                gt_dict[qid] = []
            gt_dict[qid].append(ann['answer'])
        
        # 计算准确率
        total = 0
        correct = 0
        question_types = {'yes/no': 0, 'number': 0, 'other': 0}
        type_correct = {'yes/no': 0, 'number': 0, 'other': 0}
        
        error_cases = []
        
        for pred in predictions:
            qid = pred['question_id']
            prediction = pred['prediction'].strip().lower()
            
            if qid not in gt_dict:
                continue
            
            # 获取所有真实答案
            gt_answers = [a.strip().lower() for a in gt_dict[qid]]
            
            # VQA 评分规则：答案出现次数 / 总答案数 >= 0.5 视为正确
            max_count = max([gt_answers.count(a) for a in set(gt_answers)])
            score = max_count / len(gt_answers)
            
            is_correct = score >= 0.5
            
            total += 1
            if is_correct:
                correct += 1
            
            # 问题类型分类（简化）
            question = pred.get('question', '').lower()
            if question.startswith('is') or question.startswith('are') or question.startswith('does'):
                qtype = 'yes/no'
            elif any(char.isdigit() for char in prediction):
                qtype = 'number'
            else:
                qtype = 'other'
            
            question_types[qtype] += 1
            if is_correct:
                type_correct[qtype] += 1
            
            # 收集错误案例
            if not is_correct:
                error_cases.append({
                    'question_id': qid,
                    'prediction': pred['prediction'],
                    'ground_truth': gt_answers,
                    'type': qtype
                })
        
        # 计算指标
        overall_accuracy = correct / total if total > 0 else 0
        
        metrics = {
            'overall_accuracy': overall_accuracy,
            'total_samples': total,
            'correct_samples': correct,
            'question_type_breakdown': {}
        }
        
        for qtype in ['yes/no', 'number', 'other']:
            if question_types[qtype] > 0:
                type_acc = type_correct[qtype] / question_types[qtype]
                metrics['question_type_breakdown'][qtype] = {
                    'count': question_types[qtype],
                    'correct': type_correct[qtype],
                    'accuracy': type_acc
                }
        
        # 保存指标
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ 评估指标已保存: {output_file}")
        
        # 保存错误案例
        error_file = str(Path(output_file).parent / 'error_cases.json')
        with open(error_file, 'w', encoding='utf-8') as f:
            json.dump(error_cases[:100], f, indent=2, ensure_ascii=False)  # 只保存前100个
        
        logger.info(f"错误案例已保存: {error_file}")
        
        # 打印结果
        logger.info("=" * 60)
        logger.info("评估结果")
        logger.info("=" * 60)
        logger.info(f"整体准确率: {overall_accuracy * 100:.2f}%")
        logger.info(f"总样本数: {total}")
        for qtype, stats in metrics['question_type_breakdown'].items():
            logger.info(f"  {qtype}: {stats['accuracy'] * 100:.2f}% ({stats['count']} 样本)")
        logger.info("=" * 60)
        
        return metrics


def main():
    parser = argparse.ArgumentParser(description="评估 BLIP VQA 模型")
    
    # 模式选择
    parser.add_argument("--mode", type=str, default="evaluate",
                       choices=["evaluate", "inference", "metrics"],
                       help="运行模式")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, required=True,
                       help="模型路径")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, default=None,
                       help="数据目录（evaluate 模式）")
    parser.add_argument("--split", type=str, default="val",
                       choices=["train", "val", "test"],
                       help="数据集划分")
    
    # 推理参数
    parser.add_argument("--image_path", type=str, default=None,
                       help="图片路径（inference 模式）")
    parser.add_argument("--question", type=str, default=None,
                       help="问题（inference 模式）")
    
    # 指标计算参数
    parser.add_argument("--predictions_file", type=str, default=None,
                       help="预测结果文件（metrics 模式）")
    parser.add_argument("--ground_truth_file", type=str, default=None,
                       help="真实标签文件（metrics 模式）")
    
    # 输出参数
    parser.add_argument("--batch_size", type=int, default=64,
                       help="批次大小")
    parser.add_argument("--output_file", type=str, default=None,
                       help="输出文件路径")
    
    # 设备参数
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu"],
                       help="设备")
    
    args = parser.parse_args()
    
    # 根据模式执行
    if args.mode == "evaluate":
        # 评估模式
        if not args.data_dir:
            raise ValueError("evaluate 模式需要 --data_dir 参数")
        
        evaluator = Evaluator(args.model_path, args.device)
        results = evaluator.evaluate(
            data_dir=args.data_dir,
            split=args.split,
            batch_size=args.batch_size,
            output_file=args.output_file or f"results/predictions_{args.split}.json"
        )
    
    elif args.mode == "inference":
        # 推理模式
        if not args.image_path or not args.question:
            raise ValueError("inference 模式需要 --image_path 和 --question 参数")
        
        evaluator = Evaluator(args.model_path, args.device)
        answer = evaluator.inference(args.image_path, args.question)
        
        print("=" * 60)
        print(f"问题: {args.question}")
        print(f"答案: {answer}")
        print("=" * 60)
    
    elif args.mode == "metrics":
        # 计算指标模式
        if not args.predictions_file or not args.ground_truth_file:
            raise ValueError("metrics 模式需要 --predictions_file 和 --ground_truth_file 参数")
        
        evaluator = Evaluator(args.model_path, args.device)
        metrics = evaluator.compute_metrics(
            predictions_file=args.predictions_file,
            ground_truth_file=args.ground_truth_file,
            output_file=args.output_file or "results/metrics.json"
        )


if __name__ == "__main__":
    main()
