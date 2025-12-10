import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.neighbors import KNeighborsRegressor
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
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['font.sans-serif'] = ['SimHei']  # 兼容中文标签（如需移除可注释）

# 配置路径
input_folder = "编码"
output_folder = "交叉验证"
os.makedirs(output_folder, exist_ok=True)

# 获取文件列表
file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

# 特征配置
features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'

# 交叉验证与模型核心配置
N_SPLITS = 5  # 5折交叉验证
RANDOM_STATE = 38  # 全局随机种子
# KNN模型参数
knn_params = {
    'n_neighbors': 5,        # 近邻数
    'weights': 'distance',   # 权重方式
    'p': 1,                  # 曼哈顿距离
    'metric': 'minkowski'    # 距离度量方式
}

# 存储所有文件的汇总结果
all_summary_results = []

for file_path in file_list:
    try:
        # 文件基础信息
        base_name = os.path.basename(file_path)
        file_prefix = os.path.splitext(base_name)[0]
        print(f"\n{'='*50} 正在处理文件：{base_name} {'='*50}")

        # 数据加载与预处理
        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()  # 去除列名首尾空格，避免匹配错误

        # 检查特征和目标列是否存在
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            raise ValueError(f"文件缺少必要特征列：{missing_features}")
        if target_column not in df.columns:
            raise ValueError(f"文件缺少目标列：{target_column}")

        X = df[features].copy()
        y = df[target_column].copy()
        print(f"数据规模：样本数={len(X)}，特征数={len(features)}")

        # 回归任务分层处理：目标变量分箱
        # 核心目的：将连续目标变量离散为"伪类别"，确保每折数据分布与原始数据一致
        discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
        y_binned = discretizer.fit_transform(y.values.reshape(-1, 1)).flatten()
        print(f"目标变量分箱完成，分箱后类别分布：{np.bincount(y_binned.astype(int))}")

        # 初始化分层5折划分器
        skf = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        # 存储当前文件的5折详细结果与可视化数据
        fold_results = []
        all_y_true = []  # 所有折的验证集真实值
        all_y_pred = []  # 所有折的验证集预测值
        all_residuals = []  # 所有折的验证集残差

        # 5折交叉验证循环
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_binned), 1):
            print(f"\n--- 第 {fold} 折训练 ---")
            # 按索引划分当前折的训练集/验证集
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # 标准化必须在"每折内部"执行，仅用当前折的训练集拟合scaler，避免数据泄露
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)  # 训练集：拟合+转换
            X_val_scaled = scaler.transform(X_val)          # 验证集：仅转换（复用训练集的统计信息）
            # -----------------------------------------------------------------------------------------

            # 建模训练
            knn = KNeighborsRegressor(**knn_params)
            knn.fit(X_train_scaled, y_train)

            # 预测与指标计算
            y_train_pred = knn.predict(X_train_scaled)
            y_val_pred = knn.predict(X_val_scaled)

            # 计算当前折的核心指标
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

            # 收集可视化数据
            all_y_true.extend(y_val.values)
            all_y_pred.extend(y_val_pred)
            all_residuals.extend(y_val.values - y_val_pred)

        # 计算5折汇总指标
        fold_df = pd.DataFrame(fold_results)
        summary_metrics = {
            '文件名': base_name,
            '总样本数': len(X),
            # 5折验证集平均指标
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

        # 打印当前文件汇总结果
        print(f"\n{file_prefix} 5折交叉验证汇总结果：")
        print(f"5折平均验证RMSE：{summary_metrics['5折平均验证RMSE']:.2f}±{summary_metrics['5折验证RMSE标准差']:.2f}")
        print(f"5折平均验证R²：{summary_metrics['5折平均验证R²']:.3f}±{summary_metrics['5折验证R²标准差']:.3f}")

        # 可视化1：汇总预测散点图
        plt.figure(figsize=(10, 6))
        plt.scatter(all_y_true, all_y_pred, c='teal', alpha=0.7, s=60)  # 青绿色区分KNN
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)  # 理想预测线
        plt.xlabel('True Value(%)')
        plt.ylabel('Predicted Value(%)')
        # 文本框显示汇总指标
        text_s = (f'5-Fold Avg Val R²={summary_metrics["5折平均验证R²"]:.3f}±{summary_metrics["5折验证R²标准差"]:.3f}\n'
                  f'5-Fold Avg Val RMSE={summary_metrics["5折平均验证RMSE"]:.2f}±{summary_metrics["5折验证RMSE标准差"]:.2f}\n'
                  f'5-Fold Avg Train R²={summary_metrics["5折平均训练R²"]:.3f}')
        plt.text(x=0.05, y=0.7, s=text_s, transform=plt.gca().transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.legend(['Ideal Prediction', 'Validation Set'], loc='lower right')
        plt.grid(True, alpha=0.3)
        # 按统一命名规则保存
        pred_plot_path = os.path.join(output_folder, f'{file_prefix}_KNN_5fold_pred_plot.svg')
        plt.savefig(pred_plot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"KNN预测散点图已保存至：{pred_plot_path}")

        # 可视化2：汇总残差图
        plt.figure(figsize=(10, 6))
        plt.scatter(all_y_true, all_residuals, c='cyan', alpha=0.7, s=60)  # 青色区分KNN
        plt.axhline(y=0, color='r', linestyle='--', lw=2)  # 零残差线
        plt.xlabel('Actual Adsorption Effect(%)')
        plt.ylabel('Residual(%)')
        plt.legend(['Zero Residual Line', 'Validation Set'], loc='upper right')
        plt.grid(True, alpha=0.3)
        residual_plot_path = os.path.join(output_folder, f'{file_prefix}_KNN_5fold_residual_plot.svg')
        plt.savefig(residual_plot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"KNN残差图已保存至：{residual_plot_path}")

        # 可视化3：5折指标箱线图
        plt.figure(figsize=(12, 5))
        # 子图1：验证集RMSE分布
        plt.subplot(1, 2, 1)
        plt.boxplot(fold_df['验证集RMSE'], labels=['5-Fold Val RMSE'],
                    patch_artist=True, boxprops=dict(facecolor='lightcyan'))  # 浅青色区分KNN
        plt.ylabel('RMSE')
        plt.title('5-Fold Validation RMSE Distribution')
        plt.grid(True, alpha=0.3)
        # 子图2：验证集R²分布
        plt.subplot(1, 2, 2)
        plt.boxplot(fold_df['验证集R²'], labels=['5-Fold Val R²'],
                    patch_artist=True, boxprops=dict(facecolor='mediumturquoise'))  # 中青绿区分KNN
        plt.ylabel('R²')
        plt.title('5-Fold Validation R² Distribution')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        boxplot_path = os.path.join(output_folder, f'{file_prefix}_KNN_5fold_boxplot.svg')
        plt.savefig(boxplot_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        print(f"KNN 5折指标箱线图已保存至：{boxplot_path}")

        # 结果保存1：5折详细结果
        fold_detail_path = os.path.join(output_folder, f'{file_prefix}_KNN_5fold_details.xlsx')
        fold_df.to_excel(fold_detail_path, index=False, engine='openpyxl')
        print(f"KNN 5折详细结果已保存至：{fold_detail_path}")

        # 结果保存2：单文件汇总结果
        summary_path = os.path.join(output_folder, f'{file_prefix}_KNN_5fold_summary.xlsx')
        pd.DataFrame([summary_metrics]).to_excel(summary_path, index=False, engine='openpyxl')
        print(f"KNN 5折汇总结果已保存至：{summary_path}")

        print(f"{'='*50} 文件 {base_name} 处理完成 {'='*50}\n")

    except Exception as e:
        print(f"{'='*50} 处理文件 {base_name} 时发生错误 {'='*50}")
        print(f"错误信息：{str(e)}")
        print(f"跳过该文件，继续处理下一个...\n")
        continue

# 结果保存3：所有文件全局汇总
if all_summary_results:
    global_summary_path = os.path.join(output_folder, '所有文件_KNN_5折交叉验证汇总.xlsx')
    pd.DataFrame(all_summary_results).to_excel(global_summary_path, index=False, engine='openpyxl')
    print(f"\n所有文件处理完成！KNN模型全局汇总结果已保存至：{global_summary_path}")
else:
    print("\n警告：未生成任何汇总结果（可能所有文件处理失败或无有效文件）！")