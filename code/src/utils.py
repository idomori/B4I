# -*- coding: UTF-8 -*-

import os
import random
import logging
import torch
import datetime
import numpy as np
import pandas as pd
from typing import List, Dict, NoReturn, Any
import matplotlib.pyplot as plt
import scipy.stats as stats

def init_seed(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True


def df_to_dict(df: pd.DataFrame) -> dict:
	res = df.to_dict('list')
	for key in res:
		res[key] = np.array(res[key])
	return res


def batch_to_gpu(batch: dict, device) -> dict:
	for c in batch:
		if type(batch[c]) is torch.Tensor:
			batch[c] = batch[c].to(device)
	return batch


def check(check_list: List[tuple]) -> NoReturn:
	# observe selected tensors during training.
	logging.info('')
	for i, t in enumerate(check_list):
		d = np.array(t[1].detach().cpu())
		logging.info(os.linesep.join(
			[t[0] + '\t' + str(d.shape), np.array2string(d, threshold=20)]
		) + os.linesep)


def eval_list_columns(df: pd.DataFrame) -> pd.DataFrame:
	for col in df.columns:
		if pd.api.types.is_string_dtype(df[col]):
			df[col] = df[col].apply(lambda x: eval(str(x)))  # some list-value columns
	return df


def format_metric(result_dict: Dict[str, Any]) -> str:
	assert type(result_dict) == dict
	format_str = []
	metrics = np.unique([k.split('@')[0] for k in result_dict.keys()])
	topks = np.unique([int(k.split('@')[1]) for k in result_dict.keys() if '@' in k])
	if not len(topks):
		topks = ['All']
	for topk in np.sort(topks):
		for metric in np.sort(metrics):
			name = '{}@{}'.format(metric, topk)
			m = result_dict[name] if topk != 'All' else result_dict[metric]
			if type(m) is float or type(m) is np.float_ or type(m) is np.float32 or type(m) is np.float64:
				format_str.append('{}:{:<.4f}'.format(name, m))
			elif type(m) is int or type(m) is np.int_ or type(m) is np.int32 or type(m) is np.int64:
				format_str.append('{}:{}'.format(name, m))
	return ','.join(format_str)


def format_arg_str(args, exclude_lst: list, max_len=20) -> str:
	linesep = os.linesep
	arg_dict = vars(args)
	keys = [k for k in arg_dict.keys() if k not in exclude_lst]
	values = [arg_dict[k] for k in keys]
	key_title, value_title = 'Arguments', 'Values'
	key_max_len = max(map(lambda x: len(str(x)), keys))
	value_max_len = min(max(map(lambda x: len(str(x)), values)), max_len)
	key_max_len, value_max_len = max([len(key_title), key_max_len]), max([len(value_title), value_max_len])
	horizon_len = key_max_len + value_max_len + 5
	res_str = linesep + '=' * horizon_len + linesep
	res_str += ' ' + key_title + ' ' * (key_max_len - len(key_title)) + ' | ' \
			   + value_title + ' ' * (value_max_len - len(value_title)) + ' ' + linesep + '=' * horizon_len + linesep
	for key in sorted(keys):
		value = arg_dict[key]
		if value is not None:
			key, value = str(key), str(value).replace('\t', '\\t')
			value = value[:max_len-3] + '...' if len(value) > max_len else value
			res_str += ' ' + key + ' ' * (key_max_len - len(key)) + ' | ' \
					   + value + ' ' * (value_max_len - len(value)) + linesep
	res_str += '=' * horizon_len
	return res_str


def check_dir(file_name: str):
	dir_path = os.path.dirname(file_name)
	if not os.path.exists(dir_path):
		print('make dirs:', dir_path)
		os.makedirs(dir_path)


def non_increasing(lst: list) -> bool:
	return all(x >= y for x, y in zip([lst[0]]*(len(lst)-1), lst[1:])) # update the calculation of non_increasing to fit ealry stopping, 2023.5.14, Jiayu Li


def get_time():
	return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate_rank_consistency(rank_list1, rank_list2):
	"""
	计算两个排名列表的一致性（斯皮尔曼等级相关系数）
	自动补全差异元素：缺失元素默认排在列表末尾，按顺序赋值后续排名
	:param rank_list1: 第一个排名列表（元素为对象标识，如特征名，已按优先级排序）
	:param rank_list2: 第二个排名列表（格式同上）
	:return: 斯皮尔曼相关系数、显著性P值
	"""
	# 提取所有唯一元素（合并两个列表的元素，避免遗漏）
	all_elements = list(set(rank_list1) | set(rank_list2))
	n_total = len(all_elements)

	# 校验：至少需要2个元素才能计算一致性
	if n_total < 2:
		raise ValueError("两个列表合并后至少需要2个元素才能计算一致性")

	# 补全第一个列表：缺失元素按顺序添加到末尾
	missing_in_1 = [elem for elem in all_elements if elem not in rank_list1]
	completed_rank1 = rank_list1 + missing_in_1

	# 补全第二个列表：缺失元素按顺序添加到末尾
	missing_in_2 = [elem for elem in all_elements if elem not in rank_list2]
	completed_rank2 = rank_list2 + missing_in_2

	# 为补全后的列表分配排名（索引+1，越靠前排名越优）
	rank_dict1 = {elem: idx+1 for idx, elem in enumerate(completed_rank1)}
	rank_dict2 = {elem: idx+1 for idx, elem in enumerate(completed_rank2)}

	# 按统一顺序提取排名，确保一一对应
	final_ranks1 = [rank_dict1[elem] for elem in all_elements]
	final_ranks2 = [rank_dict2[elem] for elem in all_elements]

	# 计算斯皮尔曼等级相关系数
	spearman_corr, p_value = stats.spearmanr(final_ranks1, final_ranks2)
	return spearman_corr, p_value#, completed_rank1, completed_rank2



def calculate_rank_consistency(rank_list1, rank_list2, focus=None):
	"""
	计算两个排名列表的一致性（斯皮尔曼等级相关系数）
	自动补全差异元素：缺失元素默认排在列表末尾，按顺序赋值后续排名
	:param rank_list1: 第一个排名列表（元素为对象标识，如特征名，已按优先级排序）
	:param rank_list2: 第二个排名列表（格式同上）
	:return: 斯皮尔曼相关系数、显著性P值
	"""
	# 提取所有唯一元素（合并两个列表的元素，避免遗漏）
	# all_elements = list(set(rank_list1) | set(rank_list2))
	# n_total = len(all_elements)

	# # 校验：至少需要2个元素才能计算一致性
	# if n_total < 2:
	# 	raise ValueError("两个列表合并后至少需要2个元素才能计算一致性")

	# # 补全第一个列表：缺失元素按顺序添加到末尾
	# missing_in_1 = [elem for elem in all_elements if elem not in rank_list1]
	# completed_rank1 = rank_list1 + missing_in_1

	# # 补全第二个列表：缺失元素按顺序添加到末尾
	# missing_in_2 = [elem for elem in all_elements if elem not in rank_list2]
	# completed_rank2 = rank_list2 + missing_in_2

	# 保留两个列表共有的元素，按 rank_list1 的顺序
	common_elements = [elem for elem in rank_list1 if elem in rank_list2]
	if focus:
		common_elements = [elem for elem in common_elements if elem.startswith(focus)]
	print(common_elements)
	if len(common_elements) < 2:
		raise ValueError("两个列表没有足够的共同元素来计算一致性")
	# 使用共有元素作为最终比较的元素集合（按 rank_list1 的顺序）
	all_elements = common_elements
	# 补全排名：仅包含共有元素，保留各自原始顺序
	completed_rank1 = [elem for elem in rank_list1 if elem in common_elements]
	completed_rank2 = [elem for elem in rank_list2 if elem in common_elements]
	print(len(completed_rank1), completed_rank1)
	print(len(completed_rank2), completed_rank2)
	# 为补全后的列表分配排名（索引+1，越靠前排名越优）
	rank_dict1 = {elem: idx+1 for idx, elem in enumerate(completed_rank1)}
	rank_dict2 = {elem: idx+1 for idx, elem in enumerate(completed_rank2)}

	# 按统一顺序提取排名，确保一一对应
	final_ranks1 = [rank_dict1[elem] for elem in all_elements]
	final_ranks2 = [rank_dict2[elem] for elem in all_elements]

	# 计算斯皮尔曼等级相关系数
	spearman_corr, p_value = stats.spearmanr(final_ranks1, final_ranks2)
	return spearman_corr, p_value#, completed_rank1, completed_rank2

def all_consistency(avg_importance_rank, figsize=(8, 5), save_path=None):
	"""
	计算并可视化各区域与'all'区域的排名一致性
	:param avg_importance_rank: 字典格式，key为区域名称，value为Series（索引为特征名，值为重要性）
	:param figsize: 图片大小
	:param save_path: 图片保存路径（None则不保存）
	"""
	# 存储结果
	regions = []
	correlations = []
	p_values = []

	# 计算各区域与'all'的一致性
	for region in avg_importance_rank:
		if region == 'all':
			continue

		corr, p_val = calculate_rank_consistency(avg_importance_rank['all'], avg_importance_rank[region])
		print(f"{region}: 相关系数 = {corr:.3f}, p值 = {p_val:.3f}")

		regions.append(region)
		correlations.append(corr)
		p_values.append(p_val)

	# 创建可视化
	# plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文（Windows）
	# # plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac系统
	# plt.rcParams['axes.unicode_minus'] = False  # 支持负号

	fig, ax = plt.subplots(figsize=figsize)

	# 绘制柱状图
	bars = ax.bar(regions, correlations, color='lightcoral', alpha=0.8, edgecolor='black', linewidth=0.5)

	# 添加数值标签
	for bar, corr, p_val in zip(bars, correlations, p_values):
		height = bar.get_height()
		# 显示相关系数和显著性标记
		sig_mark = '**' if p_val < 0.01 else '*' if p_val < 0.05 else '+' if p_val < 0.1 else ''
		ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.05,
				f'{corr:.3f}\n{sig_mark}', ha='center', va='bottom' if height >= 0 else 'top',
				fontsize=9)

	# 设置坐标轴
	ax.set_xlabel('region', fontsize=12, fontweight='bold')
	ax.set_ylabel('spearman corr', fontsize=12, fontweight='bold')
	ax.set_title('ranking consistency between regions and all', fontsize=14, fontweight='bold', pad=20)

	# 设置y轴范围（确保所有数据都能显示）
	y_min = min(correlations) - 0.1 if correlations else -1.0
	y_max = max(correlations) + 0.1 if correlations else 1.0
	ax.set_ylim(y_min, y_max)

	# 添加水平参考线（r=0和r=1）
	# ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
	# ax.axhline(y=1, color='green', linestyle=':', linewidth=1.0, alpha=0.7, label='完全一致 (r=1)')

	# 旋转x轴标签（避免重叠）
	plt.xticks(rotation=45, ha='right')

	# 添加图例
	# ax.legend(loc='lower right', framealpha=0.8)

	# 调整布局
	plt.tight_layout()

	# 保存图片（如果指定路径）
	if save_path:
		plt.savefig(save_path, dpi=300, bbox_inches='tight')
		print(f"图片已保存至: {save_path}")

	# 显示图片
	plt.show()

	# 返回结果（便于后续分析）
	return dict(zip(regions, correlations)), dict(zip(regions, p_values))


def bin_with_zscore(series, bins=10, robust=False, ddof=0):
    """
    Z-score a numeric Series and bin into fixed-width bins in z-score space.
    Always returns contiguous non-negative integers.
      - Bin codes: 0..(bins-1)
      - NaN / undefined: bins (i.e., max+1)
    """
    x = pd.to_numeric(series, errors="coerce")

    # --- compute z-scores ---
    if robust:
        med = x.median(skipna=True)
        mad = (x - med).abs().median(skipna=True)
        scale = 1.4826 * mad
        z = (x - med) / scale if scale else pd.Series(np.nan, index=x.index)
    else:
        mu = x.mean(skipna=True)
        sd = x.std(skipna=True, ddof=ddof)
        z = (x - mu) / sd if sd else pd.Series(np.nan, index=x.index)

    # --- make bins in z-score space ---
    edges = np.linspace(-5, 5, bins + 1)  # e.g. 10 bins from -5σ to +5σ
    cat = pd.cut(z, bins=edges, include_lowest=True)

    # --- factorize to ensure contiguous codes ---
    codes = pd.Series(pd.factorize(cat, sort=True)[0], index=series.index)

    # --- move NaNs to max+1 ---
    if codes.isna().any() or (codes < 0).any():
        max_code = codes[codes >= 0].max() if (codes >= 0).any() else -1
        codes = codes.fillna(max_code + 1)
        codes[codes < 0] = max_code + 1
        codes = codes.astype(int)

    return z, codes


def bin_with_zscore_quantile(series, bins=10, robust=False, ddof=0):
    """
    Z-score a numeric Series and bin into quantiles (deciles by default).
    Always returns contiguous non-negative integers:
      - Bin codes: 0..(bins-1)
      - NaN / undefined: bins (i.e., max+1)
    """
    x = pd.to_numeric(series, errors="coerce")

    # --- compute z-scores ---
    if robust:
        med = x.median(skipna=True)
        mad = (x - med).abs().median(skipna=True)
        scale = 1.4826 * mad
        z = (x - med) / scale if scale else pd.Series(np.nan, index=x.index)
    else:
        mu = x.mean(skipna=True)
        sd = x.std(skipna=True, ddof=ddof)
        z = (x - mu) / sd if sd else pd.Series(np.nan, index=x.index)

    # --- quantile bins ---
    try:
        cat = pd.qcut(z, q=bins, duplicates="drop")
    except ValueError:
        # qcut fails if all z-scores are NaN or identical
        cat = pd.Series([np.nan] * len(z), index=z.index)

    # --- factorize to ensure contiguous codes ---
    codes = pd.Series(pd.factorize(cat, sort=True)[0], index=series.index)

    # --- move NaNs to max+1 ---
    if codes.isna().any() or (codes < 0).any():
        max_code = codes[codes >= 0].max() if (codes >= 0).any() else -1
        codes = codes.fillna(max_code + 1)
        codes[codes < 0] = max_code + 1
        codes = codes.astype(int)

    return z, codes
