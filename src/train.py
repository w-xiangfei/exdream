#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练脚本 - BLIP VQA 模型训练
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    BlipForQuestionAnswering,
    BlipProcessor,
    AdamW,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import wandb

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


def set_seed(seed: int = 42):
    """设置随机种子以保证可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Trainer:
    """BLIP VQA 模型训练器"""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
        
        # 设置随机种子
        set_seed(args.seed)
        
        # 创建输出目录
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化模型和问题处理器
        logger.info(f"正在加载模型: {args.model_name}")
        self.processor = BlipProcessor.from_pretrained(args.model_name)
        self.model = BlipForQuestionAnswering.from_pretrained(args.model_name)
        self.model.to(self.device)
        
        # 初始化优化器和调度器
        self.optimizer = None
        self.scheduler = None
        
        # 训练状态
        self.global_step = 0
        self.epoch = 0
        
        # 初始化 wandb (可选)
        if args.use_wandb:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args)
            )
    
    def setup_optimizer(self, num_training_steps: int):
        """设置优化器和学习率调度器"""
        # 准备优化器参数
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.args.learning_rate,
            eps=1e-8
        )
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=num_training_steps
        )
    
    def train(self):
        """主训练循环"""
        logger.info("=" * 60)
        logger.info("开始训练...")
        logger.info(f"设备: {self.device}")
        logger.info(f"批次大小: {self.args.batch_size}")
        logger.info(f"学习率: {self.args.learning_rate}")
        logger.info(f"训练轮数: {self.args.num_epochs}")
        logger.info("=" * 60)
        
        # 创建数据加载器
        train_loader = create_data_loader(
            data_dir=self.args.data_dir,
            split="train",
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            shuffle=True,
            processor_name=self.args.model_name,
            max_length=self.args.max_length
        )
        
        val_loader = create_data_loader(
            data_dir=self.args.data_dir,
            split="val",
            batch_size=self.args.batch_size * 2,  # 验证时可以用更大的批次
            num_workers=self.args.num_workers,
            shuffle=False,
            processor_name=self.args.model_name,
            max_length=self.args.max_length
        )
        
        # 计算总训练步数
        total_steps = len(train_loader) * self.args.num_epochs
        self.setup_optimizer(total_steps)
        
        # 训练循环
        self.model.train()
        best_val_loss = float('inf')
        
        for epoch in range(self.args.num_epochs):
            self.epoch = epoch
            logger.info(f"\nEpoch {epoch + 1}/{self.args.num_epochs}")
            
            # 训练一个 epoch
            train_loss = self._train_epoch(train_loader)
            
            # 验证
            val_loss = self._validate(val_loader)
            
            # 保存检查点
            if (epoch + 1) % self.args.save_epochs == 0:
                self._save_checkpoint(val_loss)
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_best_model()
                logger.info(f"✅ 新的最佳模型！验证损失: {val_loss:.4f}")
            
            logger.info(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # 保存最终模型
        self._save_checkpoint(final=True)
        logger.info("\n✅ 训练完成！")
        logger.info(f"最佳验证损失: {best_val_loss:.4f}")
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个 epoch"""
        total_loss = 0
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # 将数据移到设备
            inputs = {
                'pixel_values': batch['pixel_values'].to(self.device),
                'input_ids': batch['input_ids'].to(self.device),
                'attention_mask': batch['attention_mask'].to(self.device),
                'labels': batch['input_ids'].to(self.device)  # 简化：使用输入作为标签
            }
            
            # 前向传播
            outputs = self.model(**inputs)
            loss = outputs.loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # 记录
            total_loss += loss.item()
            self.global_step += 1
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
            
            # 日志记录
            if self.args.use_wandb:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/learning_rate': self.scheduler.get_last_lr()[0],
                    'train/step': self.global_step
                })
            
            # 定期保存检查点
            if self.global_step % self.args.save_steps == 0:
                self._save_checkpoint()
        
        return total_loss / len(train_loader)
    
    def _validate(self, val_loader: DataLoader) -> float:
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                inputs = {
                    'pixel_values': batch['pixel_values'].to(self.device),
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device),
                    'labels': batch['input_ids'].to(self.device)
                }
                
                outputs = self.model(**inputs)
                loss = outputs.loss
                total_loss += loss.item()
        
        self.model.train()
        return total_loss / len(val_loader)
    
    def _save_checkpoint(self, val_loss: float = None, final: bool = False):
        """保存检查点"""
        checkpoint_dir = self.output_dir / f"checkpoint-{self.global_step}"
        checkpoint_dir.mkdir(exist_ok=True)
        
        # 保存模型
        self.model.save_pretrained(checkpoint_dir)
        self.processor.save_pretrained(checkpoint_dir)
        
        # 保存训练状态
        state = {
            'global_step': self.global_step,
            'epoch': self.epoch,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        if val_loss is not None:
            state['val_loss'] = val_loss
        
        torch.save(state, checkpoint_dir / 'trainer_state.pt')
        
        logger.info(f"检查点已保存: {checkpoint_dir}")
    
    def _save_best_model(self):
        """保存最佳模型"""
        best_dir = self.output_dir / "best_model"
        if best_dir.exists():
            import shutil
            shutil.rmtree(best_dir)
        
        self.model.save_pretrained(best_dir)
        self.processor.save_pretrained(best_dir)
        logger.info(f"最佳模型已保存: {best_dir}")


def main():
    parser = argparse.ArgumentParser(description="训练 BLIP VQA 模型")
    
    # 模型参数
    parser.add_argument("--model_name", type=str, default="Salesforce/blip-vqa-base",
                       help="预训练模型名称")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="从检查点恢复训练")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, required=True,
                       help="处理后数据目录")
    parser.add_argument("--max_length", type=int, default=32,
                       help="最大序列长度")
    
    # 训练参数
    parser.add_argument("--output_dir", type=str, default="outputs",
                       help="输出目录")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                       help="学习率")
    parser.add_argument("--num_epochs", type=int, default=20,
                       help="训练轮数")
    parser.add_argument("--warmup_steps", type=int, default=500,
                       help="学习率预热步数")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="权重衰减")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                       help="梯度裁剪阈值")
    
    # 硬件参数
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu"], help="训练设备")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="数据加载线程数")
    
    # 保存参数
    parser.add_argument("--save_steps", type=int, default=1000,
                       help="每 N 步保存一次检查点")
    parser.add_argument("--save_epochs", type=int, default=1,
                       help="每 N 轮保存一次检查点")
    
    # Wandb 参数
    parser.add_argument("--use_wandb", action="store_true",
                       help="是否使用 Wandb 记录")
    parser.add_argument("--wandb_project", type=str, default="blip-vqa",
                       help="Wandb 项目名称")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="Wandb 运行名称")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子")
    
    args = parser.parse_args()
    
    # 创建训练器并开始训练
    trainer = Trainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
