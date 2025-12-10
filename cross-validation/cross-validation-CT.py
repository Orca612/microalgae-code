import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os
from glob import glob
import matplotlib.pyplot as plt

# 配置绘图文本显示
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 22
plt.rcParams['font.weight'] = 'heavy'
plt.rcParams['axes.unicode_minus'] = False

# 配置路径
input_folder = "编码"
output_folder = "结果"
os.makedirs(output_folder, exist_ok=True)

# 获取文件列表
file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

# 特征配置
features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'

# CatBoost模型参数配置
catboost_params = {
    'iterations': 1200,        # 树的数量
    'learning_rate': 0.1,      # 学习率
    'depth': 12,               # 树深度
    'loss_function': 'RMSE',   # 损失函数
    'verbose': False,          # 关闭训练日志
    'random_seed': 38
}

# 交叉验证配置
N_SPLITS = 5  # 5折交叉验证
all_summary_results = []  # 存储所有文件的汇总结果

for file_path in file_list:
    try:
        # 文件基础信息
        base_name = os.path.basename(file_path)
        file_prefix = os.path.splitext(base_name)[0]
        print(f"\n{'='*50} 正在处理文件：{base_name} {'='*50}")

        # 数据加载与预处理
        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()

        # 检查特征和目标列是否存在
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            raise ValueError(f"文件缺少必要特征列：{missing_features}")
        if target_column not in df.columns:
            raise ValueError(f"文件缺少目标列：{target_column}")

        X = df[features].copy()
        y = df[target_column].copy()
        print(f"数据规模：样本数={len(X)}，特征数={len(features)}")


        # 回归任务分层处理：对目标变量分箱，用于StratifiedKFold
        discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
        y_binned = discretizer.fit_transform(y.values.reshape(-1, 1)).flatten()

        # 初始化分层5折划分器
        skf = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=38
        )

        # 存储当前文件的5折详细结果
        fold_results = []
        all_y_true = []  # 存储所有折的真实值
        all_y_pred = []  # 存储所有折的预测值
        all_residuals = []  # 存储所有折的残差

        # 5折交叉验证循环
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_binned), 1):
            print(f"\n--- 第 {fold} 折训练 ---")
            # 划分当前折的训练集和验证集
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # 建模训练
            model = CatBoostRegressor(**catboost_params)
            model.fit(X_train, y_train)

            # 预测与评估
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)

            # 计算当前折的指标
            fold_metrics = {
                '折数': fold,
                '训练集样本数': len(X_train),
                '验证集样本数': len(X_val),
                '训练集MSE': mean_squared_error(y_train, y_train_pred),
                '训练集RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                '训练集R²': r2_score(y_train, y_train_pred),
                '验证集MSE': mean_squared_error(y_val, y_val_pred),
                '验证集RMSE': np.sqrt(mean_squared_error(y_val, y_val_pred)),
                '验证集R²': r2_score(y_val, y_val_pred)
            }
            fold_results.append(fold_metrics)
            print(f"第 {fold} 折结果：训练集R²={fold_metrics['训练集R²']:.3f}，验证集R²={fold_metrics['验证集R²']:.3f}")

            # 收集所有折的预测结果（用于最终汇总可视化）
            all_y_true.extend(y_val.values)
            all_y_pred.extend(y_val_pred)
            all_residuals.extend(y_val.values - y_val_pred)

        # 计算5折汇总指标
        fold_df = pd.DataFrame(fold_results)
        summary_metrics = {
            '文件名': base_name,
            '总样本数': len(X),
            # 5折验证集平均指标（稳健指标）
            '5折平均验证MSE': fold_df['验证集MSE'].mean(),
            '5折平均验证RMSE': fold_df['验证集RMSE'].mean(),
            '5折验证RMSE标准差': fold_df['验证集RMSE'].std(),
            '5折平均验证R²': fold_df['验证集R²'].mean(),
            '5折验证R²标准差': fold_df['验证集R²'].std(),
            # 5折训练集平均指标
            '5折平均训练MSE': fold_df['训练集MSE'].mean(),
            '5折平均训练RMSE': fold_df['训练集RMSE'].mean(),
            '5折平均训练R²': fold_df['训练集R²'].mean()
        }
        all_summary_results.append(summary_metrics)

        # 打印汇总结果
        print(f"\n{file_prefix} 5折交叉验证汇总结果：")
        print(f"5折平均验证RMSE：{summary_metrics['5折平均验证RMSE']:.2f}±{summary_metrics['5折验证RMSE标准差']:.2f}")
        print(f"5折平均验证R²：{summary_metrics['5折平均验证R²']:.3f}±{summary_metrics['5折验证R²标准差']:.3f}")

        # 可视化：1. 汇总预测散点图（所有折的验证集结果）
        plt.figure(figsize=(10, 6))
        plt.scatter(all_y_true, all_y_pred, c='darkblue', alpha=0.7, s=60)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('True Value(%)')
        plt.ylabel('Predicted Value(%)')
        # 添加汇总指标文本框
        text_s = (f'5-Fold Avg Val R²={summary_metrics["5折平均验证R²"]:.3f}±{summary_metrics["5折验证R²标准差"]:.3f}\n'
                  f'5-Fold Avg Val RMSE={summary_metrics["5折平均验证RMSE"]:.2f}±{summary_metrics["5折验证RMSE标准差"]:.2f}\n'
                  f'5-Fold Avg Train R²={summary_metrics["5折平均训练R²"]:.3f}')
        plt.text(x=0.05, y=0.7, s=text_s, transform=plt.gca().transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.legend(['Ideal Prediction', 'Validation Set'], loc='lower right')
        plt.grid(True, alpha=0.3)
        pred_plot_path = os.path.join(output_folder, f'{file_prefix}_5fold_pred_plot.svg')
        plt.savefig(pred_plot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"预测散点图已保存至：{pred_plot_path}")

        # 可视化：2. 汇总残差图（所有折的验证集结果）
        plt.figure(figsize=(10, 6))
        plt.scatter(all_y_true, all_residuals, c='darkred', alpha=0.7, s=60)
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        plt.xlabel('Actual Adsorption Effect(%)')
        plt.ylabel('Residual(%)')
        plt.legend(['Zero Residual Line', 'Validation Set'], loc='upper right')
        plt.grid(True, alpha=0.3)
        residual_plot_path = os.path.join(output_folder, f'{file_prefix}_5fold_residual_plot.svg')
        plt.savefig(residual_plot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"残差图已保存至：{residual_plot_path}")

        # 可视化：3. 5折指标箱线图（展示稳定性）
        plt.figure(figsize=(12, 5))
        # 子图1：RMSE分布
        plt.subplot(1, 2, 1)
        plt.boxplot(fold_df['验证集RMSE'], labels=['5-Fold Val RMSE'], patch_artist=True, boxprops=dict(facecolor='lightblue'))
        plt.ylabel('RMSE')
        plt.title('5-Fold Validation RMSE Distribution')
        plt.grid(True, alpha=0.3)
        # 子图2：R²分布
        plt.subplot(1, 2, 2)
        plt.boxplot(fold_df['验证集R²'], labels=['5-Fold Val R²'], patch_artist=True, boxprops=dict(facecolor='lightgreen'))
        plt.ylabel('R²')
        plt.title('5-Fold Validation R² Distribution')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        boxplot_path = os.path.join(output_folder, f'{file_prefix}_5fold_boxplot.svg')
        plt.savefig(boxplot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"5折指标箱线图已保存至：{boxplot_path}")

        # 结果保存：1. 5折详细结果（每折指标）
        fold_detail_path = os.path.join(output_folder, f'{file_prefix}_5fold_details.xlsx')
        fold_df.to_excel(fold_detail_path, index=False, engine='openpyxl')
        print(f"5折详细结果已保存至：{fold_detail_path}")

        # 结果保存：2. 5折汇总结果
        summary_path = os.path.join(output_folder, f'{file_prefix}_5fold_summary.xlsx')
        pd.DataFrame([summary_metrics]).to_excel(summary_path, index=False, engine='openpyxl')
        print(f"5折汇总结果已保存至：{summary_path}")

        print(f"{'='*50} 文件 {base_name} 处理完成 {'='*50}\n")

    except Exception as e:
        print(f"{'='*50} 处理文件 {base_name} 时发生错误 {'='*50}")
        print(f"错误信息：{str(e)}")
        print(f"跳过该文件，继续处理下一个...\n")
        continue

# 保存所有文件的全局汇总结果
if all_summary_results:
    global_summary_path = os.path.join(output_folder, '所有文件_5折交叉验证汇总.xlsx')
    pd.DataFrame(all_summary_results).to_excel(global_summary_path, index=False, engine='openpyxl')
    print(f"\n所有文件处理完成！全局汇总结果已保存至：{global_summary_path}")
else:
    print("\n警告：未生成任何汇总结果（可能所有文件处理失败或无有效文件）！")