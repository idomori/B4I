import numpy as np
from sklearn.metrics import ndcg_score, roc_auc_score, accuracy_score, mean_squared_error, mean_absolute_error, f1_score, recall_score, precision_score
from sklearn.preprocessing import label_binarize
from typing import Dict, Union, Callable, List, Optional

def reduce_classes_by_threshold(y_true, y_pred, threshold1, threshold2):
    """
    根据两个阈值将1-10的类别划分为三个新类别
    
    参数:
    y_true (list or np.ndarray): 原始真实标签列表
    y_pred (list or np.ndarray): 原始预测标签列表
    threshold1 (int): 第一个阈值，必须在1-9之间
    threshold2 (int): 第二个阈值，必须大于threshold1且在2-10之间
    
    返回:
    tuple: 包含两个列表的元组 (new_y_true, new_y_pred)
    """
    # 验证阈值有效性
    if not (1 <= threshold1 <= 9 and threshold2 > threshold1 and threshold2 <= 10):
        raise ValueError(f"阈值设置无效: threshold1={threshold1}, threshold2={threshold2}")
    
    # 验证原始标签范围
    if not (np.all(y_true >= 1) and np.all(y_true <= 10)):
        raise ValueError("真实标签包含超出1-10范围的值")
    if not (np.all(y_pred >= 1) and np.all(y_pred <= 10)):
        raise ValueError("预测标签包含超出1-10范围的值")
    
    # 定义类别映射函数
    def map_class(value):
        if value <= threshold1:
            return 1  # 新类别1: 1-threshold1
        elif value <= threshold2:
            return 2  # 新类别2: threshold1+1 - threshold2
        else:
            return 3  # 新类别3: threshold2+1 - 10
    
    # 应用映射函数
    new_y_true = np.vectorize(map_class)(y_true)
    new_y_pred = np.vectorize(map_class)(y_pred)
    
    return new_y_true, new_y_pred

def calculate_confusion_matrix(y_true, y_pred, num_classes):
    """
    计算并返回混淆矩阵
    
    参数:
    y_true (np.ndarray): 真实标签数组
    y_pred (np.ndarray): 预测标签数组
    num_classes (int): 类别数量
    
    返回:
    np.ndarray: 混淆矩阵，形状为 (num_classes, num_classes)
    """
    # 初始化混淆矩阵为全零
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    # 确保输入数组长度一致
    if len(y_true) != len(y_pred):
        raise ValueError("真实标签和预测标签的长度必须相同")
    
    # 遍历所有样本，填充混淆矩阵
    for i in range(len(y_true)):
        true_class = y_true[i]
        pred_class = y_pred[i]
        
        # 检查类别是否在有效范围内
        if true_class < 1 or true_class > num_classes:
            raise ValueError(f"真实标签包含超出范围的值: {true_class}")
        if pred_class < 1 or pred_class > num_classes:
            raise ValueError(f"预测标签包含超出范围的值: {pred_class}")
        
        # 更新混淆矩阵（注意索引要减1，因为数组索引从0开始）
        cm[true_class-1][pred_class-1] += 1
    #print(cm)
    return cm


def weighted_error_rate(ground_truths, predictions, weight_func=None):
    """
    计算加权错误率
    
    参数:
    ground_truths: 真实标签列表，范围1-4
    predictions: 预测值列表，范围1-10或已映射到1-4
    weight_func: 错误权重函数，默认使用绝对差值
    
    返回:
    加权错误率
    """
    if weight_func is None:
        weight_func = lambda x, y: abs(x - y)
    
    total_weighted_error = 0
    for gt, pred in zip(ground_truths, predictions):
        total_weighted_error += weight_func(gt, pred)
    
    return total_weighted_error / len(ground_truths)

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    计算回归任务的评估指标：MSE、MAE
    
    参数:
    y_true (np.ndarray): 真实值数组
    y_pred (np.ndarray): 预测值数组
    
    返回:
    Dict[str, float]: 包含回归指标的字典
    """
    # 计算原始分数的MSE和MAE
    mse_raw = mean_squared_error(y_true, y_pred)
    mae_raw = mean_absolute_error(y_true, y_pred)
    
    # 计算四舍五入后分数的MSE和MAE
    y_pred_rounded = np.round(y_pred).astype(int)
    mse_rounded = mean_squared_error(y_true, y_pred_rounded)
    mae_rounded = mean_absolute_error(y_true, y_pred_rounded)
    
    #print('MAE', round(mae_raw, 4))
    # import pdb; pdb.set_trace()
    return {
        # 'MSEraw': round(mse_raw, 4),
        # 'MSErounded': round(mse_rounded, 4),
        # 'MAEraw': round(mae_raw, 4),
        # 'MAErounded': round(mae_rounded, 4)
        'MSE': round(mse_rounded, 4),
        'MAE': round(mae_raw, 4),
    }

def calculate_regression_metrics_category(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    计算每一类的回归任务的评估指标：MSE、MAE
    
    参数:
    y_true (np.ndarray): 真实值数组
    y_pred (np.ndarray): 预测值数组
    
    返回:
    Dict[str, float]: 包含回归指标的字典
    """
    # 获取所有唯一的真实值类别
    unique_categories = np.unique(y_true)
    
    # 存储每个类别的指标
    metrics = {}
    
    # 对每个类别计算指标
    for category in unique_categories:
        # 找到属于当前类别的样本索引
        mask = (y_true == category)
        
        # 提取当前类别的真实值和预测值
        y_true_cat = y_true[mask]
        y_pred_cat = y_pred[mask]
        
        # 计算原始分数的MSE和MAE
        mse_raw = mean_squared_error(y_true_cat, y_pred_cat)
        mae_raw = mean_absolute_error(y_true_cat, y_pred_cat)
        
        # 计算四舍五入后分数的MSE和MAE
        y_pred_rounded = np.round(y_pred_cat).astype(int)
        mse_rounded = mean_squared_error(y_true_cat, y_pred_rounded)
        mae_rounded = mean_absolute_error(y_true_cat, y_pred_rounded)
        
        # 将结果存入字典，使用类别作为键的一部分
        # metrics[f'MSEraw_{category}'] = round(mse_raw, 4)
        # metrics[f'MSErounded_{category}'] = round(mse_rounded, 4)
        # metrics[f'MAEraw_{category}'] = round(mae_raw, 4)
        # metrics[f'MAErounded_{category}'] = round(mae_rounded, 4)

        metrics[f'MSE_{category}'] = round(mse_rounded, 4)
        metrics[f'MAE_{category}'] = round(mae_raw, 4)
    
    return metrics

def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    y_pred_prob: np.ndarray = None,
) -> Dict[str, float]:
    """
    计算分类任务的评估指标：ACC、AUC、F1分数
    
    参数:
    y_true (np.ndarray): 真实标签数组
    y_pred (np.ndarray): 预测标签数组
    num_classes (int): 类别数量
    
    返回:
    Dict[str, float]: 包含分类指标的字典
    """
    # 计算ACC（使用四舍五入后的分数作为预测标签）
    acc = accuracy_score(y_true, y_pred)

    # 计算Recall（加权平均）
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        
    # 计算Precision（加权平均）
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # 计算F1分数（加权平均）
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # 计算AUC（优先使用概率；若未提供则回退到基于硬预测标签的旧逻辑）
    y_true_bin = label_binarize(y_true, classes=list(range(1, num_classes + 1)))
    y_pred_bin = label_binarize(y_pred, classes=list(range(1, num_classes + 1)))
    
    # 计算每个类别的AUC
    auc_scores = {}
    # for i in range(num_classes):
    #     try:
    #         auc_scores[f'AUC_class_{i+1}'] = round(roc_auc_score(y_true_bin[:, i], y_pred_bin[:, i]), 4)
    #     except ValueError:
    #         auc_scores[f'AUC_class_{i+1}'] = float('nan')
    
    probs = None
    if y_pred_prob is not None:
        probs = np.asarray(y_pred_prob, dtype=float)
        if probs.ndim != 2 or probs.shape[0] != len(y_true) or probs.shape[1] != num_classes:
            raise ValueError(
                f"y_pred_prob must have shape (n_samples, {num_classes}); got {probs.shape}"
            )

    try:
        # 当提供了完整概率分布时，使用真正的多分类宏平均AUC。
        if probs is not None:
            auc_macro = roc_auc_score(
                y_true_bin,
                probs,
                average='macro',
                multi_class='ovr',
            )
        else:
            valid_auc = []
            for i in range(num_classes):
                try:
                    valid_auc.append(roc_auc_score(y_true_bin[:, i], y_pred_bin[:, i]))
                except ValueError:
                    continue
            auc_macro = np.mean(valid_auc) if valid_auc else float('nan')
    except ValueError:
        auc_macro = float('nan')

    try:
        # 构建二分类任务：标签 >= 3 为正样本，< 3 为负样本。
        positive_start = min(2, num_classes)
        if num_classes <= positive_start:
            raise ValueError("AUC_gt3 requires at least 3 classes.")
        new_true = np.where(y_true >= 3, 1, 0)
        if probs is not None:
            new_score = probs[:, positive_start:].sum(axis=1)
        else:
            new_score = np.where(y_pred >= 3, 1.0, 0.0)
        auc_scores['AUC_gt3'] = round(roc_auc_score(new_true, new_score), 4)
    except ValueError:
        auc_scores['AUC_gt3'] = float('nan')
    
    metrics= {
        'ACC': round(acc, 4),
        'F1score': round(f1, 4),
        'Recall': round(recall, 4),
        'Precision': round(precision, 4),
        'AUCmacro': round(auc_macro, 4) if not np.isnan(auc_macro) else float('nan')
    }
    metrics.update(auc_scores)
    #print(auc_scores)
    # import pdb; pdb.set_trace()
    return metrics

def calculate_recall_metrics(y_true: np.ndarray, y_pred_scores: np.ndarray, k_list: List[int] = None, threshold: int = 4) -> Dict[str, float]:
    """
    计算不同k值下的Recall指标
    
    参数:
    y_true (np.ndarray): 真实标签数组
    y_pred_scores (np.ndarray): 预测分数数组
    k_list (List[int]): 要计算的k值列表，默认为[10, 20, 50, 100]
    threshold (int): 定义相关样本的阈值，默认为4
    
    返回:
    Dict[str, float]: 包含不同k值下Recall的字典
    """
    if k_list is None:
        k_list = [10, 20, 50, 100]
    
    results = {}
    
    for k in k_list:
        # 按预测分数排序
        sorted_indices = np.argsort(-y_pred_scores)[:k]
        top_k_labels = y_true[sorted_indices]
        
        # 真实高相关样本数
        relevant_total = np.sum(y_true >= threshold)
        
        # 预测命中的高相关样本数
        relevant_hits = np.sum(top_k_labels >= threshold)
        
        # 避免除零错误
        recall = relevant_hits / relevant_total if relevant_total > 0 else 0
        results[f'Recall>={threshold}@{k}'] = round(recall, 4)
    
    return results

def calculate_ndcg_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pred_scores: np.ndarray, k_list: List[int] = None, is_trace: bool = False) -> Dict[str, float]:
    """
    计算不同k值下的NDCG指标
    
    参数:
    y_true (np.ndarray): 真实标签数组
    y_pred_scores (np.ndarray): 预测分数数组
    k_list (List[int]): 要计算的k值列表，默认为[10, 20, 50, 100]
    
    返回:
    Dict[str, float]: 包含不同k值下NDCG的字典
    """
    if k_list is None:
        k_list = [3, 5, 10]
    
    results = {}
    
    for k in k_list:
        ndcg_value = _calculate_ndcg(y_true, y_pred_scores, k, is_trace=is_trace)
        #import pdb; pdb.set_trace()
        ndcg_value_raw = _calculate_ndcg(y_true, y_pred, k)
        # ndcg_value_binary = calculate_binary_ndcg(y_true, y_pred_scores, k, threshold=4)
        results[f'NDCG@{k}'] = round(ndcg_value, 4)
        results[f'NDCG@{k}_binary'] = round(ndcg_value_raw, 4)
        # results[f'NDCG@{k}_binary'] = round(ndcg_value_binary, 4)
        
        # 计算加权命中率
        weighted_hit_rate = _calculate_weighted_hit_rate(y_true, y_pred_scores, k)
        results[f'Weighted_Hit_Rate@{k}'] = round(weighted_hit_rate, 4)
    #print(results)
    # import pdb; pdb.set_trace()
    return results

def _calculate_ndcg(labels: np.ndarray, predictions: np.ndarray, k: int, is_trace: bool = False) -> float:
    """计算NDCG（归一化折损累积增益）"""
    if k is None:
        k = len(predictions)
    #import pdb; pdb.set_trace()
    predictions = predictions - 1
    labels = labels - 1

    sorted_indices = np.argsort(predictions)[::-1]
    sorted_labels = labels[sorted_indices]
    dcg = 0.0
    for i in range(k):
        rel = sorted_labels[i]  # 第 i+1 个位置的相关性（i从0开始，对应公式中的 i=1~K）
        numerator = 2 ** rel - 1  # 分子：2^rel - 1
        denominator = np.log2(i + 2)  # 分母：log2(位置+1)，位置=i+1，故 i+1+1 = i+2
        dcg += numerator / denominator
    
    ideal_sorted_labels = np.sort(labels)[::-1]  
    idcg = 0.0
    for i in range(k):
        rel = ideal_sorted_labels[i]
        numerator = 2 ** rel - 1
        denominator = np.log2(i + 2)
        idcg += numerator / denominator
    
    # # 按预测分数排序
    # sorted_indices2 = np.argsort(-predictions)[:k]
    # sorted_labels2 = labels[sorted_indices2]
    
    # # 计算DCG
    # ranks2 = np.arange(1, len(sorted_labels2) + 1)
    # dcg2 = np.sum((np.power(2, sorted_labels2) - 1) / np.log2(ranks2 + 1))
    
    # # 计算IDCG (按真实标签降序排序)
    # ideal_labels2 = np.sort(labels)[::-1][:k]
    # idcg2 = np.sum((np.power(2, ideal_labels2) - 1) / np.log2(ranks2 + 1))
    
    # 避免除零错误
    # if is_trace is True:
    #     import pdb; pdb.set_trace()
    return dcg / idcg if idcg != 0 else 0


def calculate_binary_ndcg(labels: np.ndarray, predictions: np.ndarray, k: int, threshold: int = 4) -> float:
    """
    计算基于二元相关性的NDCG
    labels: 真实标签 (整数 1~4)
    predictions: 预测分数 (浮点数或整数)
    k: 前k个
    threshold: 阈值 (默认为4，>=阈值算相关)
    """
    if k is None:
        k = len(predictions)

    # 转换为二值标签
    binary_labels = (labels >= threshold).astype(int)

    # 按预测分数排序
    sorted_indices = np.argsort(-predictions)[:k]
    sorted_labels = binary_labels[sorted_indices]

    # 计算 DCG
    ranks = np.arange(1, len(sorted_labels) + 1)
    dcg = np.sum(sorted_labels / np.log2(ranks + 1))

    # 计算 IDCG
    ideal_labels = np.sort(binary_labels)[::-1][:k]
    idcg = np.sum(ideal_labels / np.log2(ranks + 1))

    return dcg / idcg if idcg != 0 else 0.0

def _calculate_weighted_hit_rate(labels: np.ndarray, predictions: np.ndarray, k: int = 5) -> float:
    """计算加权命中率，考虑标签等级"""
    # 按预测分数排序
    sorted_indices = np.argsort(-predictions)[:k]
    top_k_labels = labels[sorted_indices] - 1  # 转换为0-2以便计算
    
    # 计算加权命中分数 (标签值作为权重)
    hit_score = np.sum(top_k_labels) / (2 * k)  # 最大可能分数为2*k
    return hit_score

def is_continuous_probability(prob_array):
    """检查概率数组是否为连续值（非仅0和1）"""
    # 转换为numpy数组
    prob_array = np.asarray(prob_array)
    # 检查是否存在既不是0也不是1的值
    return not np.all((prob_array == 0) | (prob_array == 1))

def evaluate_classifier(y_true, y_pred, y_pred_proba=None):
    # 计算混淆矩阵

    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
    cm = confusion_matrix(y_true, y_pred)
    
    # 计算基本分类指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # 初始化AUC
    auc = None
    
    # 计算AUC（仅适用于二分类且提供了预测概率的情况）
    # 计算AUC（仅适用于二分类且提供了连续预测概率的情况）
    if y_pred_proba is not None:
        # 检查是否为二分类问题
        if len(np.unique(y_true)) == 2:
            # 确保预测概率是一维数组（只需要正类的概率）
            if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 2:
                y_pred_proba = y_pred_proba[:, 1]
            
            # 检查概率是否为连续值（非仅0和1）
            if not is_continuous_probability(y_pred_proba):
                print("警告：概率值仅包含0和1，无法计算AUC")
                auc = 0.0
            else:
                try:
                    auc = roc_auc_score(y_true, y_pred_proba)
                except ValueError as e:
                    print(f"计算AUC时出错: {e}")
                    auc = 0.0
        else:
            auc = 0.0
    else:
        auc = 0.0
    
    # 生成详细分类报告
    class_report = classification_report(y_true, y_pred, output_dict=True)
    
    # 整理结果
    metrics = {
        'ACC': round(accuracy,4),
        'AUC_gt3': round(precision,4),
        'Recall>=4@10': round(recall,4),
        'F1score': round(f1,4),
        'AUCmacro': round(auc,4),  # 当无法计算时为None
    }
    print(cm)
    print(class_report)

    return metrics, cm


def evaluate_predictions(y_true, y_pred, y_pred_prob_auc=None, num_class=10, y_pred_classification=None):
    """
    统一评估预测结果，根据预测类型返回相应的评估指标
    
    参数:
    y_true: 真实标签 
    y_pred: 预测值
    
    返回:
    - 包含评估指标的字典
    """
    if num_class==2:
        metrics, cm = evaluate_classifier(y_true, y_pred, y_pred_prob_auc)
        return metrics, cm
    
    else:
        metrics = {}
        
        # 确保输入是numpy数组
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        if y_pred_classification is None:
            y_pred_class = np.round(y_pred).astype(int)  # 四舍五入后的预测标签
        else:
            y_pred_class = np.array(y_pred_classification).astype(int)
        # import pdb; pdb.set_trace()

        metrics={}
        cm = calculate_confusion_matrix(y_true.astype(int), y_pred_class, num_class)

        regression_metrics = calculate_regression_metrics(y_true, y_pred)
        #print(regression_metrics)
        metrics.update(regression_metrics)

        # regression_category_metrics = calculate_regression_metrics_category(y_true, y_pred)
        # metrics.update(regression_category_metrics)
        
        # 3. 计算分类指标
        classification_metrics = calculate_classification_metrics(
            y_true,
            y_pred_class,
            num_classes=num_class,
            y_pred_prob=y_pred_prob_auc,
        )
        #print(classification_metrics)
        metrics.update(classification_metrics)
        
        # 4. 计算加权错误率
        # w_error_rate = weighted_error_rate(y_true, y_pred)
        # metrics["weighted_error_rate"] = round(w_error_rate, 4)
        
        # 5. 计算Recall指标
        # recall_metrics = calculate_recall_metrics(y_true.astype(int), y_pred_round)
        # metrics.update(recall_metrics)
        
        # 6. 计算NDCG指标
        #import pdb;pdb.set_trace()
        # NDCG helper expects a 1-D ranking score, not a multiclass probability matrix.
        # Keep the existing label-based behavior here while allowing probabilities above
        # to be used for AUC/classification metrics.
        ndcg_metrics = calculate_ndcg_metrics(y_true, y_pred, y_pred_class)
        metrics.update(ndcg_metrics)

        # new_y_true, new_y_pred = reduce_classes_by_threshold(y_true, y_pred, 7, 9)
        
        return metrics, cm
