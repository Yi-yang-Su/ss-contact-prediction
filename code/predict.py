#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
二级结构预测推理脚本 v2

用法:
    # 从 checkpoint 目录加载 (需含 config.yaml + best_model.pt)
    python ss_prediction/predict.py \
        --pretrained ss_prediction/checkpoints/esm2_3b_lora \
        --sequence "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELT..."

    # 从 .pt 文件加载
    python ss_prediction/predict.py \
        --checkpoint ss_prediction/checkpoints/esm2_3b_lora/best_model.pt \
        --config ss_prediction/configs/esm2_3b_lora.yaml \
        --sequence "MKWVT..."

    # FASTA 文件批量预测
    python ss_prediction/predict.py \
        --pretrained ss_prediction/checkpoints/esm2_3b_lora \
        --fasta input.fasta --output results.json
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict

import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ss_prediction.models.ss_model import SSPredictionModel


def read_fasta(fasta_path: str) -> List[Dict[str, str]]:
    sequences = []
    current_header = None
    current_seq = []

    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_header is not None:
                    sequences.append({
                        "header": current_header,
                        "sequence": "".join(current_seq),
                    })
                current_header = line[1:]
                current_seq = []
            elif line:
                current_seq.append(line)

    if current_header is not None:
        sequences.append({
            "header": current_header,
            "sequence": "".join(current_seq),
        })
    return sequences


def format_ss_output(sequence: str, ss_pred: str, line_width: int = 60) -> str:
    lines = []
    for i in range(0, len(sequence), line_width):
        chunk_seq = sequence[i:i + line_width]
        chunk_ss = ss_pred[i:i + line_width]
        pos_str = f"{i+1:>5d}-{min(i+line_width, len(sequence)):>5d}"
        lines.append(f"  Seq: {chunk_seq}")
        lines.append(f"  SS:  {chunk_ss}")
        lines.append(f"  Pos: {pos_str}")
        lines.append("")
    return "\n".join(lines)


def predict_sequences(
    model: SSPredictionModel,
    sequences: List[str],
    batch_size: int = 4,
    return_probs: bool = False,
    return_contact: bool = False,
    return_contact_logits: bool = False,
) -> List[Dict]:
    all_results = []
    model.eval()

    batches = list(range(0, len(sequences), batch_size))
    pbar = tqdm(batches, desc="预测", unit="batch", dynamic_ncols=True)
    for i in pbar:
        batch_seqs = sequences[i:i + batch_size]
        results = model.predict(
            batch_seqs,
            return_probs=return_probs,
            return_contact=return_contact,
            return_contact_logits=return_contact_logits,
        )
        all_results.extend(results)
        pbar.set_postfix(已预测=f"{len(all_results)}/{len(sequences)}", refresh=True)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="二级结构预测 (v2 LoRA)")

    parser.add_argument("--checkpoint", type=str, default=None,
                        help="SS模型 .pt 文件路径 (需配合 --config)")
    parser.add_argument("--config", type=str, default=None,
                        help="配置文件 (仅 --checkpoint 时需要)")
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Checkpoint 目录 (含 config.yaml + best_model.pt)")

    parser.add_argument("--sequence", type=str, default=None)
    parser.add_argument("--fasta", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--output_fasta", type=str, default=None)
    parser.add_argument("--return_probs", action="store_true")
    parser.add_argument("--return_contact", action="store_true")
    parser.add_argument("--return_contact_logits", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=4)

    args = parser.parse_args()

    if not args.sequence and not args.fasta:
        parser.error("请指定 --sequence 或 --fasta")
    if not args.checkpoint and not args.pretrained:
        parser.error("请指定 --checkpoint 或 --pretrained")

    device = torch.device(
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    print(f"使用设备: {device}")

    # 加载模型
    print("加载模型...")
    if args.pretrained:
        model = SSPredictionModel.from_pretrained(args.pretrained, device=device)
    else:
        if not args.config:
            parser.error("使用 --checkpoint 时需要 --config")

        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / args.config
        with open(config_path) as f:
            config = yaml.safe_load(f)

        mc = config.get("model", {})
        lc = config.get("lora", {})
        model = SSPredictionModel(
            esm_model_name=mc.get("esm_model_name", "esm2_t36_3B_UR50D"),
            num_classes=mc.get("num_classes", 8),
            max_length=mc.get("max_length", 1024),
            dropout=mc.get("dropout", 0.1),
            use_lora=lc.get("enabled", True),
            use_dora=lc.get("use_dora", False),
            peft_method=lc.get("peft_method", "lora"),
            lora_r=lc.get("r", 8),
            lora_alpha=lc.get("alpha", 16),
            lora_dropout=lc.get("dropout", 0.05),
            lora_target_modules=lc.get("target_modules", ["q_proj", "v_proj"]),
            head_hidden_dim=mc.get("head_hidden_dim", None),
            use_crf=mc.get("use_crf", False),
            smoother_kernel_size=mc.get("smoother_kernel_size", 0),
            smoother_type=mc.get("smoother_type", "conv"),
            bi_ssm_d_model=mc.get("bi_ssm_d_model", 128),
            bi_ssm_d_state=mc.get("bi_ssm_d_state", 16),
            bi_ssm_d_conv=mc.get("bi_ssm_d_conv", 4),
            bi_ssm_expand=mc.get("bi_ssm_expand", 2),
            bi_ssm_dropout=mc.get("bi_ssm_dropout", 0.0),
            bi_lstm_hidden=mc.get("bi_lstm_hidden", 128),
            bi_lstm_dropout=mc.get("bi_lstm_dropout", 0.05),
            ss_head_type=mc.get("ss_head_type", "linear"),
            ss_head_lstm_hidden=mc.get("ss_head_lstm_hidden", 256),
            ss_head_lstm_layers=mc.get("ss_head_lstm_layers", 1),
            ss_head_use_gvp=mc.get("ss_head_use_gvp", True),
            ss_head_gvp_vector_channels=mc.get("ss_head_gvp_vector_channels", 16),
            ss_head_gvp_hidden_dim=mc.get("ss_head_gvp_hidden_dim", None),
            ss_head_gvp_dropout=mc.get("ss_head_gvp_dropout", 0.05),
            ss_head_gvp_kernel_size=mc.get("ss_head_gvp_kernel_size", 5),
            ss_head_mlp_hidden_dim=mc.get("ss_head_mlp_hidden_dim", mc.get("head_hidden_dim", 512)),
            attention_contact=config.get("attention_contact", {}),
        )

        ckpt = torch.load(args.checkpoint, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_trainable_state_dict(ckpt["model_state_dict"])
        else:
            model.load_trainable_state_dict(ckpt)
        model = model.to(device)

    model.eval()
    print(f"模型加载完成 (可训练参数: {model.get_num_params():,})")

    # 准备序列
    if args.fasta:
        fasta_entries = read_fasta(args.fasta)
        sequences = [e["sequence"] for e in fasta_entries]
        headers = [e["header"] for e in fasta_entries]
        print(f"从 FASTA 加载 {len(sequences)} 条序列")
    else:
        sequences = [args.sequence]
        headers = ["query"]

    # 预测
    print(f"预测 {len(sequences)} 条序列...")
    results = predict_sequences(
        model, sequences, batch_size=args.batch_size,
        return_probs=args.return_probs,
        return_contact=args.return_contact,
        return_contact_logits=args.return_contact_logits,
    )

    # 输出
    for header, result in zip(headers, results):
        seq = result["sequence"]
        ss = result["ss_pred"]
        print(f"\n{'='*60}")
        print(f"> {header}  (长度: {len(seq)})")
        print(f"{'='*60}")
        print(format_ss_output(seq, ss))

        ss_comp = {}
        for c in ss:
            ss_comp[c] = ss_comp.get(c, 0) + 1
        comp_str = ", ".join(
            f"{k}: {v} ({v/len(ss)*100:.1f}%)"
            for k, v in sorted(ss_comp.items())
        )
        print(f"  SS组成: {comp_str}")
        if (args.return_contact or args.return_contact_logits) and "contact_probs" in result:
            contact_len = int(result["contact_probs"].shape[0])
            print(f"  Contact矩阵: {contact_len}x{contact_len} (完整结果可用 --output 导出)")

    if args.output:
        output_data = []
        for header, result in zip(headers, results):
            entry = {
                "header": header,
                "sequence": result["sequence"],
                "ss_pred": result["ss_pred"],
                "ss_classes": result["ss_classes"],
            }
            if args.return_probs and "ss_probs" in result:
                entry["ss_probs"] = result["ss_probs"].tolist()
            if (args.return_contact or args.return_contact_logits) and "contact_probs" in result:
                entry["contact_probs"] = result["contact_probs"].tolist()
            if args.return_contact_logits and "contact_logits" in result:
                entry["contact_logits"] = result["contact_logits"].tolist()
            output_data.append(entry)

        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {args.output}")

    if args.output_fasta:
        with open(args.output_fasta, "w") as f:
            for header, result in zip(headers, results):
                f.write(f">{header}\n")
                f.write(f"{result['ss_pred']}\n")
        print(f"SS FASTA 已保存到: {args.output_fasta}")


if __name__ == "__main__":
    main()
