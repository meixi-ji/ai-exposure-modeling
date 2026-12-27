"""
厨师职业就业预测与AI影响分析模型
增强版：包含完整检验模块
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 增强的灰色预测模型 ====================
class EnhancedGreyForecastModel:
    """增强的灰色预测模型，包含完整检验模块"""
    
    def __init__(self, data):
        """
        初始化增强灰色预测模型
        data: 原始数据序列
        """
        self.data = np.array(data, dtype=np.float64)
        self.n = len(data)
        self.model_name = "GM(1,1)"
        
    def fit(self):
        """训练GM(1,1)模型并执行完整检验"""
        
        print("="*60)
        print(f"灰色预测模型 {self.model_name} 完整检验")
        print("="*60)
        
        # 步骤1: 执行原始数据检验
        self._raw_data_test()
        
        # 步骤2: 建立GM(1,1)模型
        self._build_model()
        
        # 步骤3: 执行残差检验
        self._residual_test()
        
        # 步骤4: 执行后验差检验
        self._posterior_test()
        
        # 步骤5: 综合评估
        self._comprehensive_evaluation()
        
        return self
    
    def _raw_data_test(self):
        """原始数据检验：级比检验和光滑比检验"""
        print("\n1. 原始数据检验")
        print("-"*40)
        
        # 1.1 级比检验 (λ检验)
        lambda_ratios = []
        for k in range(1, self.n-1):
            lambda_k = self.data[k] / self.data[k+1]
            lambda_ratios.append(lambda_k)
        
        lambda_ratios = np.array(lambda_ratios)
        
        # 计算可容覆盖区间
        exp_lower = np.exp(-2/(self.n+1))
        exp_upper = np.exp(2/(self.n+1))
        
        print(f"  数据长度 n = {self.n}")
        print(f"  可容覆盖区间: ({exp_lower:.4f}, {exp_upper:.4f})")
        print(f"  级比序列 λ(k): {[f'{λ:.4f}' for λ in lambda_ratios]}")
        
        # 判断级比是否在区间内
        in_interval = np.sum((lambda_ratios >= exp_lower) & (lambda_ratios <= exp_upper))
        ratio_in_interval = in_interval / len(lambda_ratios) * 100
        
        print(f"  级比在可容覆盖区间内的比例: {ratio_in_interval:.1f}%")
        
        if ratio_in_interval > 80:
            print("  ✓ 级比检验通过: 数据适合GM(1,1)建模")
            self.lambda_test_passed = True
        else:
            print("  ⚠ 级比检验警告: 数据可能不完全适合GM(1,1)建模")
            self.lambda_test_passed = False
        
        # 1.2 光滑比检验
        smooth_ratios = []
        X1_cumsum = np.cumsum(self.data)
        
        for k in range(1, self.n):
            rho_k = self.data[k] / X1_cumsum[k-1]
            smooth_ratios.append(rho_k)
        
        print(f"  光滑比序列 ρ(k): {[f'{ρ:.4f}' for ρ in smooth_ratios]}")
        
        # 判断光滑比是否小于0.5
        smooth_test = np.all(np.array(smooth_ratios[1:]) < 0.5)
        if smooth_test:
            print("  ✓ 光滑比检验通过: 数据具有准指数规律")
        else:
            print("  ⚠ 光滑比检验警告: 数据可能不完全符合准指数规律")
        
        # 存储检验结果
        self.lambda_ratios = lambda_ratios
        self.smooth_ratios = smooth_ratios
        self.exp_lower = exp_lower
        self.exp_upper = exp_upper
        
    def _build_model(self):
        """建立GM(1,1)模型"""
        
        # 步骤1: 一次累加生成(1-AGO)
        X1 = np.cumsum(self.data)
        
        # 步骤2: 构造背景值序列
        Z1 = np.zeros(self.n-1)
        for i in range(1, self.n):
            Z1[i-1] = 0.5 * (X1[i] + X1[i-1])
        
        # 步骤3: 构造矩阵B和Y
        B = np.column_stack((-Z1, np.ones(self.n-1)))
        Y = self.data[1:].reshape(-1, 1)
        
        # 步骤4: 最小二乘法求解参数
        BTB_inv = np.linalg.inv(np.dot(B.T, B))
        theta = np.dot(np.dot(BTB_inv, B.T), Y)
        
        self.a = theta[0, 0]  # 发展系数
        self.b = theta[1, 0]  # 灰色作用量
        
        # 步骤5: 计算时间响应函数
        self.X1_fit = np.zeros(self.n)
        for k in range(self.n):
            self.X1_fit[k] = (self.data[0] - self.b/self.a) * np.exp(-self.a*k) + self.b/self.a
        
        # 步骤6: 还原拟合值
        self.X0_fit = np.zeros(self.n)
        self.X0_fit[0] = self.data[0]
        for k in range(1, self.n):
            self.X0_fit[k] = self.X1_fit[k] - self.X1_fit[k-1]
        
        print(f"\n2. 模型参数估计")
        print("-"*40)
        print(f"  发展系数 a = {self.a:.6f}")
        print(f"  灰色作用量 b = {self.b:.6f}")
        print(f"  时间响应函数: x̂¹(k+1) = ({self.data[0]:.2f} - {self.b/self.a:.2f})·e^{{-{abs(self.a):.4f}k}} + {self.b/self.a:.2f}")
        
    def _residual_test(self):
        """残差检验"""
        print(f"\n3. 残差检验")
        print("-"*40)
        
        # 计算绝对残差
        self.absolute_residuals = self.data - self.X0_fit
        
        # 计算相对残差
        self.relative_residuals = np.abs(self.absolute_residuals) / self.data * 100
        
        # 计算平均相对误差
        self.avg_relative_error = np.mean(self.relative_residuals)
        
        # 逐点输出残差
        print("  点号 | 实际值 | 拟合值 | 绝对残差 | 相对残差(%)")
        print("  " + "-"*45)
        for i in range(self.n):
            print(f"  {i+1:2d}   | {self.data[i]:6.2f} | {self.X0_fit[i]:6.2f} | {self.absolute_residuals[i]:+7.3f} | {self.relative_residuals[i]:7.3f}")
        
        print(f"\n  平均相对误差: {self.avg_relative_error:.4f}%")
        
        # 误差等级判断
        if self.avg_relative_error < 1:
            print("  ✓ 模型精度等级: 优秀 (平均相对误差 < 1%)")
        elif self.avg_relative_error < 5:
            print("  ✓ 模型精度等级: 良好 (1% ≤ 平均相对误差 < 5%)")
        elif self.avg_relative_error < 10:
            print("  ⚠ 模型精度等级: 合格 (5% ≤ 平均相对误差 < 10%)")
        else:
            print("  ⚠ 模型精度等级: 不合格 (平均相对误差 ≥ 10%)")
    
    def _posterior_test(self):
        """后验差检验 (C和P检验)"""
        print(f"\n4. 后验差检验")
        print("-"*40)
        
        # 计算原始序列的均值和方差
        x_mean = np.mean(self.data)
        S1_squared = np.mean((self.data - x_mean) ** 2)
        S1 = np.sqrt(S1_squared)
        
        # 计算残差序列的均值和方差
        epsilon = self.absolute_residuals
        epsilon_mean = np.mean(epsilon)
        S2_squared = np.mean((epsilon - epsilon_mean) ** 2)
        S2 = np.sqrt(S2_squared)
        
        # 计算后验差比值C
        C = S2 / S1
        
        # 计算小误差概率P
        threshold = 0.6745 * S1
        count_within = np.sum(np.abs(epsilon - epsilon_mean) < threshold)
        P = count_within / self.n
        
        print(f"  原始序列均值: {x_mean:.4f}")
        print(f"  原始序列标准差 S1: {S1:.4f}")
        print(f"  残差序列均值: {epsilon_mean:.4f}")
        print(f"  残差序列标准差 S2: {S2:.4f}")
        print(f"  后验差比值 C = S2/S1 = {C:.4f}")
        print(f"  小误差概率 P = {P:.4f}")
        
        # 模型精度等级判断
        if C < 0.35 and P > 0.95:
            print("  ✓ 模型精度等级: 优秀 (C < 0.35, P > 0.95)")
            self.model_grade = "优秀"
        elif C < 0.5 and P > 0.8:
            print("  ✓ 模型精度等级: 良好 (C < 0.5, P > 0.8)")
            self.model_grade = "良好"
        elif C < 0.65 and P > 0.7:
            print("  ⚠ 模型精度等级: 合格 (C < 0.65, P > 0.7)")
            self.model_grade = "合格"
        else:
            print("  ⚠ 模型精度等级: 不合格")
            self.model_grade = "不合格"
        
        # 存储检验结果
        self.C_value = C
        self.P_value = P
        self.S1 = S1
        self.S2 = S2
    
    def _comprehensive_evaluation(self):
        """综合评估"""
        print(f"\n5. 综合评估")
        print("-"*40)
        
        print(f"  模型名称: {self.model_name}")
        print(f"  数据长度: {self.n}")
        print(f"  级比检验: {'通过' if self.lambda_test_passed else '警告'}")
        print(f"  平均相对误差: {self.avg_relative_error:.4f}%")
        print(f"  后验差比值 C: {self.C_value:.4f}")
        print(f"  小误差概率 P: {self.P_value:.4f}")
        print(f"  综合精度等级: {self.model_grade}")
        
        if self.model_grade in ["优秀", "良好"]:
            print(f"\n  ✓ 模型检验通过，可用于预测")
            self.model_valid = True
        else:
            print(f"\n  ⚠ 模型检验未完全通过，预测结果需谨慎使用")
            self.model_valid = False
    
    def predict(self, future_years=6):
        """预测未来值"""
        if not hasattr(self, 'model_valid') or not self.model_valid:
            print("警告: 模型未通过检验，预测结果可能不可靠")
        
        total_years = self.n + future_years
        
        # 计算累加序列预测值
        X1_pred = np.zeros(total_years)
        for k in range(total_years):
            X1_pred[k] = (self.data[0] - self.b/self.a) * np.exp(-self.a*k) + self.b/self.a
        
        # 还原为原始序列
        X0_pred = np.zeros(total_years)
        X0_pred[0] = self.data[0]
        for k in range(1, total_years):
            X0_pred[k] = X1_pred[k] - X1_pred[k-1]
        
        self.history_fit = X0_pred[:self.n]
        self.future_raw = X0_pred[self.n:]
        self.future_years_range = future_years
        
        print(f"\n6. 预测结果")
        print("-"*40)
        print("  未来年份 | 预测值(千人)")
        print("  " + "-"*20)
        for i, val in enumerate(self.future_raw):
            print(f"  202{5+i}    | {val:.2f}")
        
        return self.future_raw
    
    def create_detailed_test_report(self):
        """创建详细检验报告"""
        report = {
            'model_name': self.model_name,
            'data_length': self.n,
            'development_coefficient': self.a,
            'grey_action_quantity': self.b,
            'lambda_test_passed': self.lambda_test_passed,
            'lambda_ratios': self.lambda_ratios.tolist(),
            'lambda_interval': (float(self.exp_lower), float(self.exp_upper)),
            'smooth_ratios': self.smooth_ratios,
            'absolute_residuals': self.absolute_residuals.tolist(),
            'relative_residuals': self.relative_residuals.tolist(),
            'avg_relative_error': self.avg_relative_error,
            'C_value': self.C_value,
            'P_value': self.P_value,
            'model_grade': self.model_grade,
            'model_valid': self.model_valid,
            'predictions': self.future_raw.tolist() if hasattr(self, 'future_raw') else []
        }
        
        return report


# ==================== 2. 可视化检验结果 ====================
class ModelTestVisualization:
    """模型检验结果可视化"""
    
    def __init__(self, model, years, employment_data):
        """
        model: EnhancedGreyForecastModel 实例
        years: 年份数组
        employment_data: 就业数据
        """
        self.model = model
        self.years = years
        self.data = employment_data
        
        # 设置图形风格
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
    
    def create_comprehensive_test_plots(self):
        """创建综合检验图表"""
        fig = plt.figure(figsize=(20, 16))
        
        # 1. 级比检验图
        self._plot_lambda_test(plt.subplot(3, 3, 1))
        
        # 2. 光滑比检验图
        self._plot_smooth_test(plt.subplot(3, 3, 2))
        
        # 3. 数据拟合对比图
        self._plot_fit_comparison(plt.subplot(3, 3, 3))
        
        # 4. 残差分析图
        self._plot_residual_analysis(plt.subplot(3, 3, 4))
        
        # 5. 相对误差图
        self._plot_relative_error(plt.subplot(3, 3, 5))
        
        # 6. 残差分布图
        self._plot_residual_distribution(plt.subplot(3, 3, 6))
        
        # 7. 后验差检验图
        self._plot_posterior_test(plt.subplot(3, 3, 7))
        
        # 8. 模型诊断Q-Q图
        self._plot_qq_diagnostic(plt.subplot(3, 3, 8))
        
        # 9. 综合评估表
        self._plot_summary_table(plt.subplot(3, 3, 9))
        
        plt.suptitle('灰色预测模型GM(1,1)完整检验报告\n厨师职业就业数据分析', 
                    fontsize=20, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('Cook_GM11_Model_Test_Report.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def _plot_lambda_test(self, ax):
        """绘制级比检验图"""
        # 准备数据
        lambda_points = np.arange(2, self.model.n+1)  # k=2,3,...,n
        lambda_ratios = self.model.lambda_ratios
        
        # 绘制级比点
        ax.scatter(lambda_points, lambda_ratios, s=100, color='blue', 
                  label='级比 λ(k)', alpha=0.7, edgecolor='black')
        
        # 绘制可容覆盖区间
        ax.axhline(y=self.model.exp_upper, color='red', linestyle='--', 
                  linewidth=2, alpha=0.7, label=f'上界: {self.model.exp_upper:.4f}')
        ax.axhline(y=self.model.exp_lower, color='green', linestyle='--', 
                  linewidth=2, alpha=0.7, label=f'下界: {self.model.exp_lower:.4f}')
        
        # 填充可容覆盖区间
        ax.fill_between(lambda_points, self.model.exp_lower, self.model.exp_upper,
                       alpha=0.2, color='yellow', label='可容覆盖区间')
        
        # 连接级比点
        ax.plot(lambda_points, lambda_ratios, 'b-', alpha=0.3)
        
        ax.set_xlabel('点号 k', fontsize=12, fontweight='bold')
        ax.set_ylabel('级比 λ(k) = x⁰(k-1)/x⁰(k)', fontsize=12, fontweight='bold')
        ax.set_title('级比检验 (Lambda Test)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 添加标注
        for i, (x, y) in enumerate(zip(lambda_points, lambda_ratios)):
            ax.text(x, y+0.02, f'{y:.3f}', ha='center', fontsize=9, fontweight='bold')
        
        # 添加检验结论
        if self.model.lambda_test_passed:
            ax.text(0.5, 0.05, '✓ 检验通过: 数据适合GM(1,1)建模', 
                   transform=ax.transAxes, ha='center', fontsize=11, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
    
    def _plot_smooth_test(self, ax):
        """绘制光滑比检验图"""
        # 准备数据
        smooth_points = np.arange(2, self.model.n+1)  # k=2,3,...,n
        smooth_ratios = self.model.smooth_ratios[1:]  # 从k=2开始
        
        # 绘制光滑比点
        ax.scatter(smooth_points, smooth_ratios, s=100, color='purple', 
                  label='光滑比 ρ(k)', alpha=0.7, edgecolor='black')
        
        # 绘制参考线
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, 
                  alpha=0.7, label='参考线: 0.5')
        
        # 连接光滑比点
        ax.plot(smooth_points, smooth_ratios, 'purple-', alpha=0.3)
        
        ax.set_xlabel('点号 k', fontsize=12, fontweight='bold')
        ax.set_ylabel('光滑比 ρ(k) = x⁰(k)/X¹(k-1)', fontsize=12, fontweight='bold')
        ax.set_title('光滑比检验 (Smooth Ratio Test)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 添加标注
        for i, (x, y) in enumerate(zip(smooth_points, smooth_ratios)):
            ax.text(x, y+0.02, f'{y:.3f}', ha='center', fontsize=9, fontweight='bold')
        
        # 判断光滑比是否小于0.5
        if np.all(smooth_ratios < 0.5):
            ax.text(0.5, 0.05, '✓ 检验通过: 数据具有准指数规律', 
                   transform=ax.transAxes, ha='center', fontsize=11, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
    
    def _plot_fit_comparison(self, ax):
        """绘制数据拟合对比图"""
        # 绘制实际数据
        ax.plot(self.years, self.data, 'bo-', label='实际值', 
               linewidth=3, markersize=10, alpha=0.8)
        
        # 绘制拟合值
        ax.plot(self.years, self.model.X0_fit, 'r--', label='GM(1,1)拟合值', 
               linewidth=2.5, alpha=0.7)
        
        # 添加误差线
        for i, (actual, fitted) in enumerate(zip(self.data, self.model.X0_fit)):
            ax.plot([self.years[i], self.years[i]], [actual, fitted], 
                   'gray', linestyle=':', alpha=0.5, linewidth=1)
        
        ax.set_xlabel('年份', fontsize=12, fontweight='bold')
        ax.set_ylabel('就业人数 (千人)', fontsize=12, fontweight='bold')
        ax.set_title('数据拟合对比', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 添加误差标注
        for i, (actual, fitted) in enumerate(zip(self.data, self.model.X0_fit)):
            error_pct = abs(actual - fitted) / actual * 100
            ax.text(self.years[i], max(actual, fitted) + 0.5, 
                   f'{error_pct:.1f}%', ha='center', fontsize=9, fontweight='bold')
        
        # 添加平均误差
        ax.text(0.02, 0.98, f'平均相对误差: {self.model.avg_relative_error:.2f}%', 
               transform=ax.transAxes, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    def _plot_residual_analysis(self, ax):
        """绘制残差分析图"""
        residuals = self.model.absolute_residuals
        
        # 绘制残差柱状图
        bars = ax.bar(self.years, residuals, alpha=0.7, color='orange', 
                     edgecolor='darkorange', linewidth=2)
        
        # 添加零参考线
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        
        # 添加残差值标注
        for bar, res in zip(bars, residuals):
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            offset = 0.1 if height >= 0 else -0.3
            ax.text(bar.get_x() + bar.get_width()/2, height + offset, 
                   f'{res:+.3f}', ha='center', va=va, fontsize=9, fontweight='bold')
        
        ax.set_xlabel('年份', fontsize=12, fontweight='bold')
        ax.set_ylabel('绝对残差 (实际值 - 拟合值)', fontsize=12, fontweight='bold')
        ax.set_title('残差分析图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 添加残差统计
        residual_mean = np.mean(residuals)
        residual_std = np.std(residuals)
        ax.text(0.02, 0.98, f'残差均值: {residual_mean:.3f}\n残差标准差: {residual_std:.3f}', 
               transform=ax.transAxes, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    
    def _plot_relative_error(self, ax):
        """绘制相对误差图"""
        relative_errors = self.model.relative_residuals
        
        # 绘制相对误差柱状图
        bars = ax.bar(self.years, relative_errors, alpha=0.7, color='red', 
                     edgecolor='darkred', linewidth=2)
        
        # 添加参考线
        ax.axhline(y=self.model.avg_relative_error, color='blue', 
                  linestyle='--', linewidth=2, alpha=0.7, 
                  label=f'平均值: {self.model.avg_relative_error:.2f}%')
        
        # 添加误差等级线
        ax.axhline(y=1, color='green', linestyle=':', linewidth=1.5, alpha=0.5, label='优秀线: 1%')
        ax.axhline(y=5, color='orange', linestyle=':', linewidth=1.5, alpha=0.5, label='良好线: 5%')
        ax.axhline(y=10, color='red', linestyle=':', linewidth=1.5, alpha=0.5, label='合格线: 10%')
        
        # 添加相对误差值标注
        for bar, err in zip(bars, relative_errors):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                   f'{err:.2f}%', ha='center', fontsize=9, fontweight='bold')
        
        ax.set_xlabel('年份', fontsize=12, fontweight='bold')
        ax.set_ylabel('相对误差 (%)', fontsize=12, fontweight='bold')
        ax.set_title('相对误差分析', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # 添加精度等级判断
        if self.model.avg_relative_error < 1:
            grade_text = '精度等级: 优秀'
            color = 'green'
        elif self.model.avg_relative_error < 5:
            grade_text = '精度等级: 良好'
            color = 'orange'
        elif self.model.avg_relative_error < 10:
            grade_text = '精度等级: 合格'
            color = 'red'
        else:
            grade_text = '精度等级: 不合格'
            color = 'darkred'
        
        ax.text(0.5, 0.05, grade_text, transform=ax.transAxes, ha='center', 
               fontsize=11, fontweight='bold', color=color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    def _plot_residual_distribution(self, ax):
        """绘制残差分布图"""
        residuals = self.model.absolute_residuals
        
        # 绘制直方图
        ax.hist(residuals, bins=5, alpha=0.7, color='skyblue', 
               edgecolor='navy', density=True, label='残差分布')
        
        # 绘制核密度估计
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(residuals)
        x_range = np.linspace(min(residuals), max(residuals), 100)
        ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='核密度估计')
        
        # 绘制正态分布参考线
        from scipy.stats import norm
        mu, std = np.mean(residuals), np.std(residuals)
        x_norm = np.linspace(mu - 3*std, mu + 3*std, 100)
        ax.plot(x_norm, norm.pdf(x_norm, mu, std), 'g--', linewidth=2, 
               label=f'正态分布 N({mu:.2f}, {std:.2f}²)')
        
        # 添加统计信息
        ax.axvline(x=mu, color='black', linestyle='-', linewidth=1.5, alpha=0.7, label=f'均值: {mu:.3f}')
        ax.axvline(x=mu+std, color='gray', linestyle=':', linewidth=1, alpha=0.5, label=f'±1标准差')
        ax.axvline(x=mu-std, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('残差值', fontsize=12, fontweight='bold')
        ax.set_ylabel('概率密度', fontsize=12, fontweight='bold')
        ax.set_title('残差分布分析', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # 添加正态性检验结果
        from scipy.stats import shapiro
        stat, p_value = shapiro(residuals)
        normality_text = f'Shapiro-Wilk正态性检验:\n统计量={stat:.4f}, p值={p_value:.4f}'
        
        if p_value > 0.05:
            normality_text += '\n✓ 残差服从正态分布 (p > 0.05)'
            norm_color = 'green'
        else:
            normality_text += '\n⚠ 残差不服从正态分布 (p ≤ 0.05)'
            norm_color = 'red'
        
        ax.text(0.02, 0.98, normality_text, transform=ax.transAxes, 
               fontsize=9, fontweight='bold', color=norm_color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    def _plot_posterior_test(self, ax):
        """绘制后验差检验图"""
        # 创建散点图：原始数据标准差 vs 残差标准差
        ax.scatter([self.model.S1], [self.model.S2], s=200, color='blue', 
                  alpha=0.7, edgecolor='black', label='模型点')
        
        # 绘制C值等值线
        C_values = [0.35, 0.50, 0.65]
        colors = ['green', 'orange', 'red']
        labels = ['优秀 (C<0.35)', '良好 (C<0.50)', '合格 (C<0.65)']
        
        for C_val, color, label in zip(C_values, colors, labels):
            x_line = np.linspace(0, self.model.S1*3, 100)
            y_line = C_val * x_line
            ax.plot(x_line, y_line, '--', color=color, alpha=0.5, linewidth=2, label=label)
        
        # 绘制实际C值线
        x_actual = np.linspace(0, self.model.S1*3, 100)
        y_actual = self.model.C_value * x_actual
        ax.plot(x_actual, y_actual, 'b-', linewidth=3, alpha=0.7, 
               label=f'模型C值线 (C={self.model.C_value:.3f})')
        
        ax.set_xlabel('原始序列标准差 S1', fontsize=12, fontweight='bold')
        ax.set_ylabel('残差序列标准差 S2', fontsize=12, fontweight='bold')
        ax.set_title('后验差比值C检验', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # 设置坐标轴范围
        ax.set_xlim(0, self.model.S1*2.5)
        ax.set_ylim(0, self.model.S2*2.5)
        
        # 添加模型点标注
        ax.text(self.model.S1*1.05, self.model.S2, 
               f'模型点: S1={self.model.S1:.3f}, S2={self.model.S2:.3f}\nC={self.model.C_value:.3f}', 
               fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        
        # 添加小误差概率P
        p_text = f'小误差概率 P = {self.model.P_value:.3f}\n'
        if self.model.P_value > 0.95:
            p_text += 'P > 0.95: 优秀'
            p_color = 'green'
        elif self.model.P_value > 0.8:
            p_text += '0.8 < P ≤ 0.95: 良好'
            p_color = 'orange'
        elif self.model.P_value > 0.7:
            p_text += '0.7 < P ≤ 0.8: 合格'
            p_color = 'red'
        else:
            p_text += 'P ≤ 0.7: 不合格'
            p_color = 'darkred'
        
        ax.text(0.02, 0.98, p_text, transform=ax.transAxes, fontsize=10, 
               fontweight='bold', color=p_color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    def _plot_qq_diagnostic(self, ax):
        """绘制Q-Q诊断图"""
        residuals = self.model.absolute_residuals
        
        # 计算理论分位数和样本分位数
        from scipy.stats import probplot
        (osm, osr), (slope, intercept, r) = probplot(residuals, dist="norm", plot=ax)
        
        # 设置样式
        ax.get_lines()[0].set_marker('o')
        ax.get_lines()[0].set_markerfacecolor('blue')
        ax.get_lines()[0].set_markeredgecolor('navy')
        ax.get_lines()[0].set_markersize(8)
        ax.get_lines()[0].set_alpha(0.7)
        
        ax.get_lines()[1].set_color('red')
        ax.get_lines()[1].set_linewidth(2)
        ax.get_lines()[1].set_linestyle('--')
        
        ax.set_xlabel('理论分位数', fontsize=12, fontweight='bold')
        ax.set_ylabel('样本分位数', fontsize=12, fontweight='bold')
        ax.set_title('Q-Q图: 残差正态性诊断', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 添加参考线
        ax.axhline(y=0, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.axvline(x=0, color='black', linestyle=':', linewidth=1, alpha=0.5)
        
        # 添加R²值
        r_squared = r**2
        ax.text(0.02, 0.98, f'R² = {r_squared:.4f}', transform=ax.transAxes, 
               fontsize=11, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        # 正态性判断
        if r_squared > 0.95:
            normality = '高度正态'
            color = 'green'
        elif r_squared > 0.90:
            normality = '基本正态'
            color = 'orange'
        else:
            normality = '非正态'
            color = 'red'
        
        ax.text(0.02, 0.88, f'正态性: {normality}', transform=ax.transAxes, 
               fontsize=11, fontweight='bold', color=color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    def _plot_summary_table(self, ax):
        """绘制综合评估表"""
        ax.axis('off')
        
        # 准备表格数据
        summary_data = [
            ['检验项目', '结果', '评价'],
            ['模型名称', f'{self.model.model_name}', ''],
            ['数据长度', f'{self.model.n}', ''],
            ['发展系数 a', f'{self.model.a:.6f}', ''],
            ['灰色作用量 b', f'{self.model.b:.6f}', ''],
            ['级比检验', '通过' if self.model.lambda_test_passed else '警告', 
             '✓ 适合建模' if self.model.lambda_test_passed else '⚠ 需谨慎'],
            ['平均相对误差', f'{self.model.avg_relative_error:.4f}%', 
             self._get_grade_text(self.model.avg_relative_error)],
            ['后验差比值 C', f'{self.model.C_value:.4f}', 
             self._get_c_grade_text(self.model.C_value)],
            ['小误差概率 P', f'{self.model.P_value:.4f}', 
             self._get_p_grade_text(self.model.P_value)],
            ['综合精度等级', f'{self.model.model_grade}', ''],
            ['模型有效性', '有效' if self.model.model_valid else '需谨慎', 
             '✓ 可用于预测' if self.model.model_valid else '⚠ 谨慎使用']
        ]
        
        # 创建表格
        table = ax.table(cellText=summary_data, 
                        cellLoc='center',
                        colWidths=[0.3, 0.3, 0.4],
                        loc='center',
                        bbox=[0.1, 0.1, 0.8, 0.8])
        
        # 设置表格样式
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # 设置标题行样式
        for i in range(3):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # 设置其他行样式
        for i in range(1, len(summary_data)):
            for j in range(3):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        # 添加标题
        ax.text(0.5, 0.95, 'GM(1,1)模型综合评估表', 
               transform=ax.transAxes, ha='center', fontsize=14, fontweight='bold')
        
        # 添加最终结论
        conclusion = "结论: " + ("模型通过全部检验，可用于可靠预测" 
                               if self.model.model_valid 
                               else "模型未完全通过检验，预测结果需谨慎使用")
        ax.text(0.5, 0.02, conclusion, transform=ax.transAxes, 
               ha='center', fontsize=11, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", 
                        facecolor="lightgreen" if self.model.model_valid else "lightyellow", 
                        alpha=0.7))
    
    def _get_grade_text(self, avg_error):
        """获取误差等级文本"""
        if avg_error < 1:
            return '优秀 (<1%)'
        elif avg_error < 5:
            return '良好 (1-5%)'
        elif avg_error < 10:
            return '合格 (5-10%)'
        else:
            return '不合格 (≥10%)'
    
    def _get_c_grade_text(self, c_value):
        """获取C值等级文本"""
        if c_value < 0.35:
            return '优秀 (<0.35)'
        elif c_value < 0.5:
            return '良好 (0.35-0.5)'
        elif c_value < 0.65:
            return '合格 (0.5-0.65)'
        else:
            return '不合格 (≥0.65)'
    
    def _get_p_grade_text(self, p_value):
        """获取P值等级文本"""
        if p_value > 0.95:
            return '优秀 (>0.95)'
        elif p_value > 0.8:
            return '良好 (0.8-0.95)'
        elif p_value > 0.7:
            return '合格 (0.7-0.8)'
        else:
            return '不合格 (≤0.7)'


# ==================== 3. 主程序 ====================
def main_enhanced_model():
    """增强模型主程序"""
    
    print("="*80)
    print("厨师职业就业预测模型 - 增强版 (完整检验)")
    print("="*80)
    
    # 1. 数据准备
    print("\n📊 阶段1: 数据准备")
    cook_data = [29.53, 31.63, 33.94, 36.06, 37.73]  # 2020-2024年数据
    years = np.array([2020, 2021, 2022, 2023, 2024])
    
    print(f"  数据年份: {list(years)}")
    print(f"  就业数据: {cook_data} (千人)")
    
    # 2. 建立增强灰色预测模型
    print("\n🔬 阶段2: 建立增强灰色预测模型")
    enhanced_model = EnhancedGreyForecastModel(cook_data)
    enhanced_model.fit()
    
    # 3. 预测未来值
    print("\n🔮 阶段3: 未来预测")
    future_predictions = enhanced_model.predict(future_years=6)
    
    # 4. 生成详细检验报告
    print("\n📈 阶段4: 生成检验报告")
    report = enhanced_model.create_detailed_test_report()
    
    # 5. 可视化检验结果
    print("\n🎨 阶段5: 生成可视化检验图表")
    visualizer = ModelTestVisualization(enhanced_model, years, cook_data)
    fig = visualizer.create_comprehensive_test_plots()
    
    # 6. 保存检验报告
    print("\n💾 阶段6: 保存结果")
    
    # 保存详细报告到CSV
    report_df = pd.DataFrame([report])
    report_df.to_csv('Cook_GM11_Model_Test_Report.csv', index=False)
    print("  ✓ 详细检验报告已保存到: Cook_GM11_Model_Test_Report.csv")
    
    # 保存预测结果
    future_years = np.arange(2025, 2031)
    predictions_df = pd.DataFrame({
        'Year': future_years,
        'Prediction': future_predictions,
        'Data_Source': 'GM(1,1)_Enhanced'
    })
    predictions_df.to_csv('Cook_Employment_Predictions.csv', index=False)
    print("  ✓ 预测结果已保存到: Cook_Employment_Predictions.csv")
    
    # 7. 关键结论
    print("\n" + "="*80)
    print("📋 关键结论")
    print("="*80)
    
    print(f"1. 模型检验结果:")
    print(f"   • 级比检验: {'通过' if report['lambda_test_passed'] else '警告'}")
    print(f"   • 平均相对误差: {report['avg_relative_error']:.4f}% ({report['model_grade']})")
    print(f"   • 后验差比值 C: {report['C_value']:.4f}")
    print(f"   • 小误差概率 P: {report['P_value']:.4f}")
    print(f"   • 综合评估: 模型{'有效' if report['model_valid'] else '需谨慎使用'}")
    
    print(f"\n2. 预测结果 (2025-2030年):")
    for i, pred in enumerate(report['predictions']):
        print(f"   202{5+i}: {pred:.2f} 千人")
    
    print(f"\n3. 教育应用建议:")
    if report['model_valid']:
        print("   ✓ 模型通过检验，预测结果可靠")
        print("   ✓ 可用于教育规划决策支持")
    else:
        print("   ⚠ 模型未完全通过检验，建议:")
        print("   • 结合其他预测方法")
        print("   • 谨慎使用预测结果")
        print("   • 定期更新数据和重新建模")
    
    print("\n" + "="*80)
    print("分析完成！完整检验报告和可视化图表已生成。")
    print("="*80)
    
    return enhanced_model, report


# 运行增强模型
if __name__ == "__main__":
    enhanced_model, report = main_enhanced_model()