#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载模块 - VQA v2.0 数据集处理
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import BlipProcessor
import pandas as pd


class VQADataset(Dataset):
    """VQA v2.0 数据集类"""
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        processor_name: str = "Salesforce/blip-vqa-base",
        max_length: int = 32,
        is_test: bool = False
    ):
        """
        初始化 VQA 数据集
        
        Args:
            data_dir: 数据目录路径
            split: 数据集划分 ('train', 'val', 'test')
            processor_name: BLIP processor 名称
            max_length: 最大序列长度
            is_test: 是否为测试集（无标签）
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_length = max_length
        self.is_test = is_test
        
        # 加载 BLIP processor
        self.processor = BlipProcessor.from_pretrained(processor_name)
        
        # 加载数据
        self._load_data()
        
        # 图像预处理
        self.image_transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _load_data(self):
        """加载 VQA 数据和图像路径"""
        print(f"正在加载 {self.split} 数据集...")
        
        # 加载问题
        questions_file = self.data_dir / f"v2_OpenEnded_mscoco_{self.split}2014_questions.json"
        if questions_file.exists():
            with open(questions_file, 'r') as f:
                questions_data = json.load(f)
                self.questions = {q['question_id']: q for q in questions_data['questions']}
        else:
            print(f"警告: 找不到问题文件 {questions_file}")
            self.questions = {}
        
        # 加载标注（训练集和验证集）
        if not self.is_test:
            annotations_file = self.data_dir / f"v2_mscoco_{self.split}2014_annotations.json"
            if annotations_file.exists():
                with open(annotations_file, 'r') as f:
                    annotations_data = json.load(f)
                    self.annotations = {a['question_id']: a for a in annotations_data['annotations']}
            else:
                print(f"警告: 找不到标注文件 {annotations_file}")
                self.annotations = {}
        
        # 构建样本列表
        self.samples = []
        image_dir = self.data_dir / f"{self.split}2014"
        
        for question_id, question_data in self.questions.items():
            image_id = question_data['image_id']
            image_path = image_dir / f"COCO_{self.split}2014_{image_id:012d}.jpg"
            
            if image_path.exists():
                sample = {
                    'question_id': question_id,
                    'question': question_data['question'],
                    'image_id': image_id,
                    'image_path': str(image_path)
                }
                
                # 添加答案（如果可用）
                if not self.is_test and question_id in self.annotations:
                    sample['answers'] = self.annotations[question_id]['answers']
                
                self.samples.append(sample)
        
        print(f"✅ 成功加载 {len(self.samples)} 个样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """获取单个样本"""
        sample = self.samples[idx]
        
        # 加载图像
        image = Image.open(sample['image_path']).convert('RGB')
        
        # 处理文本和图像
        inputs = self.processor(
            images=image,
            text=sample['question'],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        
        # 移除 batch 维度
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # 添加元数据
        inputs['question_id'] = sample['question_id']
        inputs['image_id'] = sample['image_id']
        
        # 处理答案（训练/验证集）
        if not self.is_test and 'answers' in sample:
            answers = [a['answer'] for a in sample['answers']]
            inputs['answers'] = answers
            
            # 选择最常见的答案作为标签
            answer_counts = {}
            for answer in answers:
                answer_counts[answer] = answer_counts.get(answer, 0) + 1
            most_common_answer = max(answer_counts.items(), key=lambda x: x[1])[0]
            inputs['target_answer'] = most_common_answer
        
        return inputs


def collate_fn(batch: List[Dict]) -> Dict:
    """自定义 batch 整理函数"""
    batch_dict = {
        'pixel_values': torch.stack([x['pixel_values'] for x in batch]),
        'input_ids': torch.stack([x['input_ids'] for x in batch]),
        'attention_mask': torch.stack([x['attention_mask'] for x in batch]),
        'question_id': [x['question_id'] for x in batch],
        'image_id': [x['image_id'] for x in batch]
    }
    
    # 添加答案（如果存在）
    if 'answers' in batch[0]:
        batch_dict['answers'] = [x.get('answers', []) for x in batch]
        batch_dict['target_answer'] = [x.get('target_answer', '') for x in batch]
    
    return batch_dict


def create_data_loader(
    data_dir: str,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    **dataset_kwargs
) -> DataLoader:
    """创建数据加载器"""
    dataset = VQADataset(
        data_dir=data_dir,
        split=split,
        **dataset_kwargs
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return data_loader


def preprocess_data():
    """预处理数据的命令行入口"""
    parser = argparse.ArgumentParser(description="预处理 VQA v2.0 数据集")
    parser.add_argument("--data_dir", type=str, required=True, help="原始数据目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--model_name", type=str, default="Salesforce/blip-vqa-base", help="模型名称")
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 处理训练集
    print("=" * 60)
    print("处理训练集...")
    train_dataset = VQADataset(
        data_dir=args.data_dir,
        split="train",
        processor_name=args.model_name
    )
    print(f"训练集样本数: {len(train_dataset)}")
    
    # 处理验证集
    print("\n处理验证集...")
    val_dataset = VQADataset(
        data_dir=args.data_dir,
        split="val",
        processor_name=args.model_name
    )
    print(f"验证集样本数: {len(val_dataset)}")
    
    # 保存数据集信息
    info = {
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'model_name': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'dataset_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"\n✅ 预处理完成！信息已保存到 {args.output_dir}/dataset_info.json")


if __name__ == "__main__":
    preprocess_data()
