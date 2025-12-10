import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os
from glob import glob
import shap
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
from itertools import combinations
from mpl_toolkits.mplot3d import Axes3D
import re
#配置绘图文本字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 22
plt.rcParams['font.weight'] = 'heavy'

# 初始化全局存储变量
all_results = []
all_shap = pd.DataFrame()
all_X_test = pd.DataFrame()

# 配置路径
input_folder = "编码"
output_folder = "shap分析"
shap_folder = os.path.join(output_folder, "SHAP_Results")
pdp_folder = os.path.join(output_folder, "PDP_Results")
os.makedirs(output_folder, exist_ok=True)
os.makedirs(shap_folder, exist_ok=True)
os.makedirs(pdp_folder, exist_ok=True)

file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'

catboost_params = {
    'iterations': 1200,
    'learning_rate': 0.1,
    'depth': 12,
    'loss_function': 'RMSE',
    'verbose': False,
    'random_seed': 42
}

def clean_filename(filename):
    return re.sub(r'[\\/*?:"<>|]', '', filename)

for file_path in file_list:
    try:
        base_name = os.path.basename(file_path)
        output_name = f"{os.path.splitext(base_name)[0]}模型评估结果.xlsx"
        output_name = clean_filename(output_name)
        output_path = os.path.join(output_folder, output_name)

        print(f"\n正在处理文件：{base_name}")

        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()

        # 检查特征列和目标列是否存在
        missing_features = [feat for feat in features if feat not in df.columns]
        if missing_features:
            print(f"文件 {base_name} 中缺少以下特征列: {missing_features}")
            continue
        if target_column not in df.columns:
            print(f"文件 {base_name} 中缺少目标列: {target_column}")
            continue

        X = df[features]
        y = df[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = CatBoostRegressor(**catboost_params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_train_pred = model.predict(X_train)

        metrics = {
            '训练集 MSE': mean_squared_error(y_train, y_train_pred),
            '测试集 MSE': mean_squared_error(y_test, y_pred),
            '训练集 RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            '测试集 RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            '训练集 R²': r2_score(y_train, y_train_pred),
            '测试集 R²': r2_score(y_test, y_pred)
        }

        results_df = pd.DataFrame({
            '数据集': ['训练集', '测试集'],
            'MSE': [metrics['训练集 MSE'], metrics['测试集 MSE']],
            'RMSE': [metrics['训练集 RMSE'], metrics['测试集 RMSE']],
            'R²': [metrics['训练集 R²'], metrics['测试集 R²']]
        })
        results_df.to_excel(output_path, index=False)

        summary_data = {
            '文件名': base_name,
            **metrics
        }

        print(f"已保存结果至：{output_path}")

        # SHAP分析
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # 可视化
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
        ax = plt.gca()  # 获取边框
        # 确保上方和右侧的边框可见
        ax.spines['left'].set_visible(True)
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.spines['left'].set_color('gray')
        ax.spines['right'].set_color('gray')
        ax.spines['top'].set_color('gray')
        ax.spines['bottom'].set_color('gray')
        plt.savefig(os.path.join(shap_folder, f"{clean_filename(base_name)}_特征重要性.png"), dpi=600)
        plt.close()

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test, show=False)
        ax = plt.gca()  # 获取边框
        # 确保上方和右侧的边框可见
        ax.spines['left'].set_visible(True)
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_color('gray')
        ax.spines['right'].set_color('gray')
        ax.spines['top'].set_color('gray')
        ax.spines['bottom'].set_color('gray')
        plt.savefig(os.path.join(shap_folder, f"{clean_filename(base_name)}_SHAP分布.png"), dpi=600)
        plt.close()

        # 保存SHAP值
        shap_df = pd.DataFrame(shap_values, columns=features)
        shap_df['文件名'] = base_name
        all_shap = pd.concat([all_shap, shap_df], axis=0)

        # 保存X_test数据
        x_test_df = X_test.copy()
        x_test_df['文件名'] = base_name
        all_X_test = pd.concat([all_X_test, x_test_df], axis=0)

        # 汇总统计
        mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=features)

        # 偏依赖图绘制
        for feature in features:
            plt.figure(figsize=(10, 8))
            # 使用 sklearn 的 PDP 函数替代
            PartialDependenceDisplay.from_estimator(
                model,
                X_test,
                [feature],
                line_kw={'color': '#1E88E5'},  # 设置线条颜色，匹配 SHAP 默认风格
                percentiles=(0, 1),  # 关键修改：使用全量数据范围 (0%-100%)
                grid_resolution=100,
                ax=plt.gca()
            )

            # 设置字体
            plt.rcParams.update({
                'font.family': 'serif',
                'font.serif': ['Times New Roman'],
                'font.size': 32,
                'font.weight': 'heavy'
            })

            # 获取当前坐标轴
            ax = plt.gca()

            # 设置刻度字体
            plt.setp(ax.get_xticklabels(), fontsize=32, fontweight='heavy')
            plt.setp(ax.get_yticklabels(), fontsize=32, fontweight='heavy')

            # 设置边框
            bwith = 2
            ax.spines['bottom'].set_linewidth(bwith)
            ax.spines['left'].set_linewidth(bwith)
            ax.spines['top'].set_linewidth(bwith)
            ax.spines['right'].set_linewidth(bwith)

            plt.tight_layout()
            plt.savefig(os.path.join(pdp_folder, f"{feature}_pdp.png"), dpi=600)
            plt.close()
        # 更新结果
        summary_data.update({f"{feat}_SHAP": mean_abs_shap[feat] for feat in features})
        all_results.append(summary_data)

    except Exception as e:
        print(f"处理 {base_name} 时发生错误：{str(e)}")
        continue

# 保存全局SHAP结果并可视化
if not all_shap.empty:
    all_shap.to_excel(os.path.join(output_folder, "全局SHAP分析结果.xlsx"), index=False)

    global_shap_values = all_shap.drop(columns=['文件名']).values
    global_X_data = all_X_test.drop(columns=['文件名'])
    plt.figure(figsize=(12, 8))
    shap.summary_plot(global_shap_values, global_X_data, plot_type="bar", show=False)
    # 确保上方和右侧的边框可见
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['right'].set_color('gray')
    ax.spines['top'].set_color('gray')
    ax.spines['bottom'].set_color('gray')
    plt.savefig(os.path.join(shap_folder, "全局SHAP_特征重要性.png"), dpi=600, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(12, 8))
    shap.summary_plot(global_shap_values, global_X_data, show=False)
    plt.savefig(os.path.join(shap_folder, "全局SHAP_分布图.png"), dpi=600, bbox_inches='tight')
    plt.close()

    print(f"已生成全局SHAP可视化图表于：{shap_folder}")

# 汇总结果保存
if all_results:
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(output_folder, "CatBoost模型评估汇总结果.xlsx")
    summary_df.to_excel(summary_path, index=False)
    print(f"\n所有结果已汇总保存至：{summary_path}")
else:
    print("\n警告：未生成任何结果文件")

print("\n所有文件处理完成！")