import os
import argparse
import subprocess
import torch
import pandas as pd
import numpy as np

# 确保从当前包导入所有必要的工具 (utils, DRACH_PAT, df2ds_multi 等)
from . import * 
from .model import DeepGm6A_Ensemble

def map_transcript_to_genome(rel_pos, refsdf):
    """
    【新增核心功能】将转录本相对坐标映射为基因组绝对坐标
    支持跨外显子跳跃计算及正负链反向推算
    """
    try:
        # 清洗染色体名称，确保纯数字或标准格式对齐
        chrom = str(refsdf['chr']).replace('Chr', '').replace('chr', '')
        # 默认第6列是链方向，根据你的 df 结构微调
        strand = str(refsdf.get(6, '+')).strip() 
        
        # 提取外显子区间
        ranges = refsdf['range']
        if not isinstance(ranges, list):
            return chrom, strand, None

        genome_pos = None
        current_len = 0
        
        # 正链：从前向后累加外显子长度
        if strand == '+':
            for start, end in ranges:
                exon_len = end - start + 1
                if rel_pos < current_len + exon_len:
                    genome_pos = start + (rel_pos - current_len)
                    break
                current_len += exon_len
                
        # 负链：转录本首端对应基因组坐标的末端，倒着减
        elif strand == '-':
            for start, end in reversed(ranges):
                exon_len = end - start + 1
                if rel_pos < current_len + exon_len:
                    genome_pos = end - (rel_pos - current_len)
                    break
                current_len += exon_len
                
        return chrom, strand, genome_pos
    except Exception as e:
        return None, None, None


def blast(fa, name, db, blast_path):
    # 加载数据库索引文件
    try:
        sdf = utils.load(f'{db}.df')
    except Exception as e:
        print(f"❌ Error loading DB: {db}.df - {e}")
        return pd.DataFrame()

    echop = subprocess.Popen(['echo', '-e', f'>query\n{fa}'], stdout=subprocess.PIPE)
    try:
        # 调用 blastn
        res = subprocess.check_output([
            f'{blast_path}/blastn', '-db', f'{db}', '-max_target_seqs', '1', 
            '-num_threads', '35', '-outfmt', '6 sacc'
        ], stdin=echop.stdout)
    except subprocess.CalledProcessError:
        return pd.DataFrame()

    if not res: return pd.DataFrame()
    ref = res.decode().strip().split('\n')[0]
    
    if ref not in sdf.index:
        matches = [k for k in sdf.index if str(ref) in str(k)]
        if not matches: return pd.DataFrame()
        ref = matches[0]

    refsdf = sdf.loc[ref]
    # 使用 preprocess 里的 get_drach
    quepos = list(get_drach(fa, DRACH_PAT))
    if not quepos: return pd.DataFrame()

    eval_list = []
    for p in quepos:
        # 【新增】实时计算基因组绝对坐标
        chrom, strand, g_pos = map_transcript_to_genome(p, refsdf)
        
        eval_list.append({
            'trans': f"{name} to {ref}",
            'pos': p,                    # 转录本内部相对坐标
            'chrom': chrom,              # 染色体
            'strand': strand,            # 正负链
            'genome_pos': g_pos,         # 基因组绝对坐标
            'label': 0,
            'seq': fa,
            'splice': refsdf['splice'], 
            'cds': refsdf['cds'],        
            'length': len(fa),
            'min': refsdf.get('min', 0),
            'max': refsdf.get('max', len(fa)),
            'grp': f"{name}_{p}"
        })
    return pd.DataFrame(eval_list)


def inference(seqs_str, blast_path, db, model_path, lsep='\n'):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 自动识别模型消融模式
    current_mode = 'full' if 'full' in model_path.lower() else 'seqonly'
    if 'genomeonly' in model_path.lower(): current_mode = 'genomeonly'
    
    print(f"--- Running Inference (DeepGm6A) | Mode: {current_mode} ---")
    
    # 加载模型权重
    model_data = torch.load(model_path, weights_only=False, map_location=device)
    
    # 初始化新架构模型 DeepGm6A_Ensemble
    model = DeepGm6A_Ensemble(mode=current_mode).to(device)
    
    # 鲁棒性加载权重 (兼容 dict 和 object 两种历史存储方式)
    if isinstance(model_data, dict):
        model.load_state_dict(model_data)
    elif hasattr(model_data, 'state_dict'):
        model.load_state_dict(model_data.state_dict())
    else:
        try:
            model = model_data.to(device)
        except:
            print("⚠️ Warning: Loading full model object failed, trying state_dict...")
            model.load_state_dict(model_data.state_dict())
            
    model.eval()

    evaldfs = []
    # 处理输入序列字符串
    if '>' in seqs_str:
        seq_blocks = seqs_str.split('>')
    else:
        # 兼容纯序列或不同格式
        seq_blocks = ['temp\n' + seqs_str]

    for block in seq_blocks:
        if not block.strip(): continue
        lines = block.strip().split(lsep)
        # 处理可能没有 > 的情况
        if len(lines) > 1:
            name = lines[0].split()[0]
            seq_content = ''.join(lines[1:]).strip().upper()
        else:
            name = "query"
            seq_content = lines[0].strip().upper()
        
        evaldf = blast(seq_content, name, db=db, blast_path=blast_path)
        if evaldf.empty: continue

        # 数据转换与 Dataloader
        evalds, grpidx = df2ds_multi(evaldf, return_grp=True, mode=current_mode)
        evaldl = ds2dl(evalds, drop_last=False, num_workers=0, shuffle=False, batch_size=32)
        
        with torch.no_grad():
            # 预测循环
            preds, _ = pred_loop(evaldl, model, device=device)
            probs = np.array(preds) 
            # 确保概率在 0-1 之间
            if probs.max() > 1.01 or probs.min() < -0.01:
                probs = torch.sigmoid(torch.tensor(probs).float()).numpy()

        res_df = evaldf.set_index('grp').loc[grpidx].copy()
        res_df['pred'] = probs
        evaldfs.append(res_df)
        print(f"✅ Predicted: {name} (Sites: {len(res_df)})")

    return pd.concat(evaldfs) if evaldfs else pd.DataFrame()


def inference_warpper(args):
    if not os.path.exists(args.fasta):
        print(f"❌ [Error] Fasta file not found: {args.fasta}")
        return
    
    # 读取整个 fasta 文件内容
    with open(args.fasta) as f:
        content = f.read()
        
    res = inference(content, blast_path=args.blast, db=args.db, model_path=args.model)
    
    if not res.empty:
        # 【新增】支持动态阈值判定 (如果不指定，默认为 0.7 严苛模式)
        threshold = getattr(args, 'threshold', 0.7)

        # 结果置信度分级
        def get_confidence(p):
            if p >= 0.9: return "Very High"
            if p >= threshold: return "High"
            if p >= 0.5: return "Moderate"
            return "Low"

        res['Confidence'] = res['pred'].apply(get_confidence)
        res['is_m6A'] = (res['pred'] >= threshold).astype(int)

        # 【核心改进】加入基因组绝对坐标输出
        output_cols = ['chrom', 'genome_pos', 'strand', 'trans', 'pos', 'pred', 'Confidence', 'is_m6A']
        final_cols = [c for c in output_cols if c in res.columns]
        
        # 自动创建输出目录
        out_dir = os.path.dirname(args.out)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)

        # 【核心改进】自动按预测打分从高到低排序，天生适配下游 Top-K 验证分析！
        res_sorted = res[final_cols].sort_values(by='pred', ascending=False)
        
        res_sorted.to_csv(args.out, index=False)
        print(f"🚀 Prediction completed! Total sites evaluated: {len(res_sorted)}")
        print(f"📊 Results Saved: {args.out} (Sorted by prediction score)")
    else:
        print(f"⚠️ No sites predicted for {args.fasta}.")

# ---------------------------------------------------------
# 如果需要在命令行直接独立运行该文件，可以使用以下入口
# ---------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DeepGm6A Inference Pipeline")
    parser.add_argument('--fasta', type=str, required=True, help='Path to input fasta file')
    parser.add_argument('--blast', type=str, required=True, help='Path to blastn executable directory')
    parser.add_argument('--db', type=str, required=True, help='Path to blast database prefix')
    parser.add_argument('--model', type=str, required=True, help='Path to trained .model weight file')
    parser.add_argument('--out', type=str, required=True, help='Path to output CSV file')
    parser.add_argument('--threshold', type=float, default=0.7, help='Probability threshold for is_m6A=1 (Default: 0.7)')
    
    args = parser.parse_args()
    inference_warpper(args)