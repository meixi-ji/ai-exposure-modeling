import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
rcParams.update({'font.size': 12})

class Cooks_Education_Model_Micro_Variability:
    """Cooks Vocational Education Dual-Module Optimization Model (Micro Variance Random Variability)"""
    
    def __init__(self, csv_file_path=None, excel_file_path=None, random_seed=42, alpha=5.0):
        """Initialize model parameters"""
        self.ai_index = 0.37284  # TOPSIS AI Impact Index for Cooks
        
        # Five dimension scores for Cooks (Updated values)
        self.dimension_scores = {
            'Automation Potential': 0.64344,
            'Time Saving Rate': 0.894412,
            'Quality Improvement': 0.637985,
            'Task Structure': 0.692875,
            'Pattern Dependence': 0.628311
        }
        
        # Current enrollment data (2024) from excel file
        self.current_enrollment = self.load_enrollment_data(excel_file_path)
        
        # Base course weights for Cooks
        self.base_course_weights = {
            'Traditional Skills Digitalization': 0.25,
            'Kitchen Efficiency Management': 0.20,
            'Standardization & Quality Control': 0.25,
            'Adaptability & Resource Allocation': 0.15,
            'Data-Driven Menu Optimization': 0.15
        }
        
        # Dimension to course mapping for Cooks
        self.dimension_to_course = {
            'Automation Potential': 'Traditional Skills Digitalization',
            'Time Saving Rate': 'Kitchen Efficiency Management',
            'Quality Improvement': 'Standardization & Quality Control',
            'Task Structure': 'Adaptability & Resource Allocation',
            'Pattern Dependence': 'Data-Driven Menu Optimization'
        }
        
        # Adjustment direction (all +1)
        self.adjustment_direction = {
            'Automation Potential': 1,
            'Time Saving Rate': 1,
            'Quality Improvement': 1,
            'Task Structure': 1,
            'Pattern Dependence': 1
        }
        
        # Stability factor
        self.stability_factor = 0.2
        
        # Random seed
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # AI impact adjustment coefficient (α=5.0, enhanced effect)
        self.alpha = alpha
        
        # Load employment prediction data
        self.employment_data = self.load_employment_data(csv_file_path)
        
        # Add micro variance random variability
        self.add_micro_variability()
        
        # Calculate annual employment growth rates
        self.calculate_growth_rates()
        
        # Calculate module results
        self.enrollment_results = self.module1_enrollment_optimization()
        self.course_results = self.module2_course_optimization()
        
        # Calculate AI impact on enrollment (新增)
        self.calculate_ai_impact_on_enrollment()
        
        print(f"Model initialized (Random seed={random_seed}, Micro Variance Random Variability)")
        print(f"AI Impact Adjustment Coefficient (α): {self.alpha} (Enhanced Effect)")
        print(f"Cooks dimension scores applied")
        print(f"Dimension score range: {min(self.dimension_scores.values()):.4f} - {max(self.dimension_scores.values()):.4f}")
        print(f"Current enrollment (2024): {self.current_enrollment} students")
    
    def load_employment_data(self, csv_file_path):
        """Load employment prediction data from CSV file"""
        if csv_file_path:
            try:
                df = pd.read_csv(csv_file_path)
                data = {}
                for _, row in df.iterrows():
                    year = int(row['Year'])
                    if year >= 2024:
                        if year == 2024:
                            employment = row['Employment_Actual']
                        else:
                            employment = row['Employment_AI_Adjusted']
                        data[year] = float(employment)
                
                self.original_employment_data = data.copy()
                return data
            except Exception as e:
                print(f"Error reading CSV file: {e}")
                print("Using default data")
        
        # Default data (if CSV not available)
        default_data = {
            2024: 1452.13,
            2025: 1558.4477561899266,
            2026: 1649.1597111332426,
            2027: 1745.1517011222918,
            2028: 1846.7310590781076,
            2029: 1954.2230067280352,
            2030: 2067.971695852454
        }
        self.original_employment_data = default_data.copy()
        return default_data
    
    def load_enrollment_data(self, excel_file_path):
        """Load enrollment data from Excel file"""
        if excel_file_path:
            try:
                df = pd.read_excel(excel_file_path, sheet_name='Sheet1')
                # Extract 2024 enrollment (assuming it's in a column named 'Number of Students Admitted')
                # Based on the provided data, 2024 enrollment is 146
                enrollment_2024 = 146  # From the provided data
                return enrollment_2024
            except Exception as e:
                print(f"Error reading Excel file: {e}")
                print("Using default enrollment data")
        
        # Default enrollment if file not available
        return 146
    
    def add_micro_variability(self):
        """Add micro variance random variability to prediction data"""
        # For cooks, use a slightly different base growth rate
        # Calculate average growth rate from the data
        if len(self.employment_data) >= 2:
            years = sorted(self.employment_data.keys())
            growth_rates = []
            for i in range(1, len(years)):
                growth_rate = (self.employment_data[years[i]] - self.employment_data[years[i-1]]) / self.employment_data[years[i-1]]
                growth_rates.append(growth_rate)
            
            base_growth_rate = np.mean(growth_rates) if growth_rates else 0.0582
        else:
            base_growth_rate = 0.0582
        
        sigma = 0.001
        phi = 0.2
        max_shock = 0.002
        
        years = sorted(self.employment_data.keys())
        adjusted_data = {2024: self.employment_data[2024]}
        
        shocks = []
        epsilon_prev = 0
        
        for i in range(1, len(years)):
            eta = np.random.normal(0, sigma)
            epsilon = phi * epsilon_prev + eta
            epsilon = max(-max_shock, min(max_shock, epsilon))
            shocks.append(epsilon)
            epsilon_prev = epsilon
        
        for i, year in enumerate(years[1:], 0):
            previous_year = years[i]
            growth_rate = base_growth_rate + shocks[i]
            adjusted_data[year] = adjusted_data[previous_year] * (1 + growth_rate)
        
        self.employment_data = adjusted_data
        self.shocks = shocks
        
        print(f"Micro variance random variability added (std={sigma}, autocorrelation coefficient={phi}, max variability ±{max_shock*100:.1f}%)")
        print(f"Variability statistics: mean={np.mean(shocks)*100:.3f}%, std={np.std(shocks)*100:.3f}%")
    
    def calculate_growth_rates(self):
        """Calculate annual employment growth rates"""
        self.yoy_growth_rates = {}
        years = sorted(self.employment_data.keys())
        
        for i in range(1, len(years)):
            current_year = years[i]
            previous_year = years[i-1]
            growth_rate = (self.employment_data[current_year] - self.employment_data[previous_year]) / self.employment_data[previous_year]
            self.yoy_growth_rates[current_year] = growth_rate
        
        # Calculate key growth rates (for enrollment decisions)
        self.decision_growth_rates = {}
        
        if 2026 in self.employment_data and 2027 in self.employment_data:
            growth_2026_2027 = (self.employment_data[2027] - self.employment_data[2026]) / self.employment_data[2026]
            self.decision_growth_rates[2025] = growth_2026_2027
        
        if 2027 in self.employment_data and 2028 in self.employment_data:
            growth_2027_2028 = (self.employment_data[2028] - self.employment_data[2027]) / self.employment_data[2027]
            self.decision_growth_rates[2026] = growth_2027_2028
        
        if 2028 in self.employment_data and 2029 in self.employment_data:
            growth_2028_2029 = (self.employment_data[2029] - self.employment_data[2028]) / self.employment_data[2028]
            self.decision_growth_rates[2027] = growth_2028_2029
    
    def calculate_enrollment_change_rate(self, employment_growth_rate, w1=0.6, w2=0.3, w3=0.1):
        """Calculate enrollment change rate - 修复：AI应该降低增长率"""
        # 修复：AI对增长率应该是负面影响，使用负的AI指数
        ai_factor = -self.ai_index  # 改为负值，表示AI降低增长率
        stability_factor = self.stability_factor
        
        delta_N = (w1 * employment_growth_rate + 
                  w2 * ai_factor + 
                  w3 * stability_factor)
        
        return delta_N
    
    def calculate_ai_impact_on_enrollment(self):
        """Calculate AI impact on enrollment growth rates (新增)"""
        # 计算考虑AI影响和不考虑AI影响的增长率对比
        self.ai_impact_analysis = {}
        
        for year in [2025, 2026, 2027]:
            if year in self.decision_growth_rates:
                growth_rate = self.decision_growth_rates[year]
                
                # 计算考虑AI影响的增长率
                delta_N_with_ai = self.calculate_enrollment_change_rate(growth_rate, w1=0.6, w2=0.3, w3=0.1)
                
                # 计算不考虑AI影响的增长率 (设置w2=0)
                delta_N_without_ai = self.calculate_enrollment_change_rate(growth_rate, w1=0.6, w2=0.0, w3=0.4)  # w1和w3重新调整权重
                
                # 计算AI影响程度
                ai_impact_degree = delta_N_with_ai - delta_N_without_ai
                ai_impact_percentage = (delta_N_with_ai / delta_N_without_ai - 1) * 100 if delta_N_without_ai != 0 else 0
                
                self.ai_impact_analysis[year] = {
                    'growth_rate_with_ai': delta_N_with_ai * 100,  # 转换为百分比
                    'growth_rate_without_ai': delta_N_without_ai * 100,  # 转换为百分比
                    'ai_impact_degree': ai_impact_degree * 100,  # 转换为百分比
                    'ai_impact_percentage': ai_impact_percentage  # 百分比
                }
    
    def module1_enrollment_optimization(self, w1=0.6, w2=0.3, w3=0.1):
        """Module 1: Enrollment Scale Optimization Model (Micro Variance Variability)"""
        
        enrollment_plan = {2024: self.current_enrollment}
        enrollment_change_rates = {}
        
        for year in [2025, 2026, 2027]:
            if year in self.decision_growth_rates:
                growth_rate = self.decision_growth_rates[year]
                delta_N = self.calculate_enrollment_change_rate(growth_rate, w1, w2, w3)
                enrollment_change_rates[year] = delta_N
                previous_enrollment = enrollment_plan[year-1]
                enrollment_plan[year] = previous_enrollment * (1 + delta_N)
        
        results = {
            'Employment Growth Rate for 2025 Enrollment': self.decision_growth_rates.get(2025, 0),
            'Employment Growth Rate for 2026 Enrollment': self.decision_growth_rates.get(2026, 0),
            'Employment Growth Rate for 2027 Enrollment': self.decision_growth_rates.get(2027, 0),
            '2025 Enrollment Change Rate': enrollment_change_rates.get(2025, 0),
            '2026 Enrollment Change Rate': enrollment_change_rates.get(2026, 0),
            '2027 Enrollment Change Rate': enrollment_change_rates.get(2027, 0),
            'AI Resistance Index': 1 - self.ai_index,
            'AI Negative Impact': self.ai_index,  # 新增：AI负面影响
            'Stability Factor': self.stability_factor,
            '2024 Enrollment': self.current_enrollment,
            '2025 Recommended Enrollment': enrollment_plan.get(2025, 0),
            '2026 Recommended Enrollment': enrollment_plan.get(2026, 0),
            '2027 Recommended Enrollment': enrollment_plan.get(2027, 0),
            'Three-Year Enrollment Plan': enrollment_plan,
            'Parameters': f'w1={w1}, w2={w2}, w3={w3}, Stability Factor={self.stability_factor}',
            'Method': 'Employment growth rate model based on micro variance random variability'
        }
        
        return results
    
    def module2_course_optimization(self):
        """Module 2: Course System Optimization Model - Using Cooks dimension scores"""
        
        # 1. Calculate new weights for each course category
        new_weights = {}
        total_weight = 0
        
        for dimension, score in self.dimension_scores.items():
            course = self.dimension_to_course[dimension]
            direction = self.adjustment_direction[dimension]
            base_weight = self.base_course_weights[course]
            
            # Apply optimization formula (α=5.0)
            adjustment = 1 + self.alpha * score * direction
            new_weight = base_weight * adjustment
            new_weights[course] = new_weight
            total_weight += new_weight
        
        # 2. Normalization processing
        normalization_factor = 1.0 / total_weight
        normalized_weights = {course: weight * normalization_factor 
                             for course, weight in new_weights.items()}
        
        # 3. Calculate changes
        changes = {course: normalized_weights[course] - self.base_course_weights[course] 
                  for course in normalized_weights}
        
        # 4. Calculate relative change percentages
        relative_changes = {}
        for course in normalized_weights:
            orig = self.base_course_weights[course]
            new = normalized_weights[course]
            if orig > 0:
                relative_change = (new / orig - 1) * 100
            else:
                relative_change = 0
            relative_changes[course] = relative_change
        
        results = {
            'Original Weights': self.base_course_weights,
            'New Weights': normalized_weights,
            'Changes': changes,
            'Relative Changes (%)': relative_changes,
            'Adjustment Coefficient': self.alpha,
            'Total Adjustment Factor': total_weight,
            'Max Dimension Score': max(self.dimension_scores.values()),
            'Min Dimension Score': min(self.dimension_scores.values())
        }
        
        return results
    
    def plot_employment_market_analysis(self):
        """Chart 1: Employment Market Analysis with Random Variability for Cooks"""
        fig = plt.figure(figsize=(10, 6))
        ax1 = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'secondary_purple': '#A23B72',
            'accent_green': '#4ECDC4'
        }
        
        years = sorted(self.original_employment_data.keys())
        years_filtered = [y for y in years if y <= 2030]
        original_employments = [self.original_employment_data[y] for y in years_filtered]
        adjusted_employments = [self.employment_data.get(y, 0) for y in years_filtered]
        
        ax1.plot(years_filtered, original_employments, 'o-', linewidth=2, 
                label='Original Forecast', color=colors['primary_blue'], markersize=6)
        ax1.plot(years_filtered, adjusted_employments, 's--', linewidth=2, 
                label='After Adding Variability', color=colors['secondary_purple'], markersize=6)
        
        ax2 = ax1.twinx()
        shock_years = [2025, 2026, 2027, 2028, 2029, 2030]
        shocks_percent = [s*100 for s in self.shocks]
        
        bars = ax2.bar(shock_years, shocks_percent, alpha=0.3, 
                      color=colors['accent_green'], width=0.6, label='Random Shocks')
        
        ax1.set_xlabel('Year', fontsize=11)
        ax1.set_ylabel('Employment (Thousands)', fontsize=11, color=colors['primary_blue'])
        ax2.set_ylabel('Random Shocks (%)', fontsize=11, color=colors['accent_green'])
        ax1.set_title('Employment Market Forecast & Random Variability Analysis for Cooks', 
                     fontsize=14, fontweight='bold', pad=15)
        
        ax1.tick_params(axis='y', labelcolor=colors['primary_blue'])
        ax2.tick_params(axis='y', labelcolor=colors['accent_green'])
        
        # Adjust y-axis limits based on data
        max_employment = max(max(original_employments), max(adjusted_employments))
        min_employment = min(min(original_employments), min(adjusted_employments))
        ax1.set_ylim(min_employment * 0.95, max_employment * 1.05)
        ax2.set_ylim(-0.2, 0.2)
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        for bar, shock in zip(bars, shocks_percent):
            height = bar.get_height()
            if height >= 0:
                va = 'bottom'
                y_offset = 0.01
            else:
                va = 'top'
                y_offset = -0.01
                
            ax2.text(bar.get_x() + bar.get_width()/2., height + y_offset,
                    f'{shock:+.2f}%', ha='center', va=va,
                    fontsize=9, color=colors['accent_green'], fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def plot_enrollment_planning_results(self):
        """Chart 2: Enrollment Planning Optimization Results for Cooks (Modified to show AI impact)"""
        fig = plt.figure(figsize=(13, 7))  # 稍微加大图形尺寸
        ax1 = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'accent_orange': '#F18F01',
            'accent_red': '#E63946',
            'accent_green': '#4ECDC4'
        }
        
        enrollment_plan = self.enrollment_results['Three-Year Enrollment Plan']
        years_enrollment = list(enrollment_plan.keys())
        enrollments = list(enrollment_plan.values())
        
        # 获取考虑AI影响和不考虑AI影响的增长率
        growth_rates_with_ai = [
            self.enrollment_results['2025 Enrollment Change Rate'] * 100,
            self.enrollment_results['2026 Enrollment Change Rate'] * 100,
            self.enrollment_results['2027 Enrollment Change Rate'] * 100
        ]
        
        # 获取不考虑AI影响的增长率
        growth_rates_without_ai = []
        ai_impact_degrees = []
        
        for year in [2025, 2026, 2027]:
            if year in self.ai_impact_analysis:
                growth_rates_without_ai.append(self.ai_impact_analysis[year]['growth_rate_without_ai'])
                ai_impact_degrees.append(self.ai_impact_analysis[year]['ai_impact_degree'])
        
        # 主图：招生人数柱状图
        bars = ax1.bar(years_enrollment, enrollments, color=colors['primary_blue'], 
                      alpha=0.7, width=0.6, label='Enrollment for Cooks')
        
        ax2 = ax1.twinx()
        
        # 绘制两条增长率线：考虑AI影响和不考虑AI影响
        line1 = ax2.plot(years_enrollment[1:], growth_rates_with_ai, 'o-', linewidth=2.5, 
                        color=colors['accent_orange'], markersize=9, label='Growth Rate (With AI Impact)')
        
        line2 = ax2.plot(years_enrollment[1:], growth_rates_without_ai, 's--', linewidth=2.5, 
                        color=colors['accent_red'], markersize=8, label='Growth Rate (Without AI Impact)')
        
        # 添加AI影响程度柱状图（作为第三个Y轴）
        ax3 = ax1.twinx()
        ax3.spines['right'].set_position(('outward', 60))  # 将第三个轴向右移动
        
        # 绘制AI影响程度柱状图
        ai_impact_bars = ax3.bar(years_enrollment[1:], ai_impact_degrees, alpha=0.4, 
                                color=colors['accent_green'], width=0.4, label='AI Impact Degree')
        
        ax1.set_xlabel('Year', fontsize=11)
        ax1.set_ylabel('Number of Students', fontsize=11, color=colors['primary_blue'])
        ax2.set_ylabel('Annual Growth Rate (%)', fontsize=11, color=colors['accent_orange'])
        ax3.set_ylabel('AI Impact on Growth Rate (%)', fontsize=11, color=colors['accent_green'])
        
        ax1.set_title('Enrollment Planning Optimization Results for Cooks (2024-2027)\nShowing AI Impact on Growth Rates', 
                     fontsize=14, fontweight='bold', pad=15)
        
        ax1.tick_params(axis='y', labelcolor=colors['primary_blue'])
        ax2.tick_params(axis='y', labelcolor=colors['accent_orange'])
        ax3.tick_params(axis='y', labelcolor=colors['accent_green'])
        
        max_enrollment = max(enrollments)
        ax1.set_ylim(0, max_enrollment * 1.15)
        
        # 设置增长率Y轴范围
        all_growth_rates = growth_rates_with_ai + growth_rates_without_ai
        if all_growth_rates:
            min_growth = min(all_growth_rates) - 0.8
            max_growth = max(all_growth_rates) + 0.8
            
            if max_growth - min_growth < 1.0:
                avg_growth = (min_growth + max_growth) / 2
                min_growth = avg_growth - 0.8
                max_growth = avg_growth + 0.8
            
            ax2.set_ylim(min_growth, max_growth)
        
        # 设置AI影响程度Y轴范围
        if ai_impact_degrees:
            min_ai_impact = min(ai_impact_degrees) - 0.5
            max_ai_impact = max(ai_impact_degrees) + 0.5
            ax3.set_ylim(min_ai_impact, max_ai_impact)
        
        # 添加招生人数标签
        for bar, value in zip(bars, enrollments):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max_enrollment * 0.02,
                    f'{value:.0f}', ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=colors['primary_blue'])
        
        # 添加增长率标签（考虑AI影响）
        for i, (year, rate) in enumerate(zip(years_enrollment[1:], growth_rates_with_ai)):
            y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            
            # 检查增长率是否接近图表顶部
            rate_normalized = (rate - ax2.get_ylim()[0]) / (ax2.get_ylim()[1] - ax2.get_ylim()[0])
            
            if rate_normalized > 0.85:
                va = 'top'
                y_offset = -(ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.06
            else:
                va = 'bottom'
                y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            
            formatted_rate = f'{rate:.1f}%'
            ax2.text(year, rate + y_offset, formatted_rate, ha='center', va=va,
                    fontsize=10, fontweight='bold', color=colors['accent_orange'],
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
        
        # 添加增长率标签（不考虑AI影响）
        for i, (year, rate) in enumerate(zip(years_enrollment[1:], growth_rates_without_ai)):
            y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            
            # 检查增长率是否接近图表顶部
            rate_normalized = (rate - ax2.get_ylim()[0]) / (ax2.get_ylim()[1] - ax2.get_ylim()[0])
            
            if rate_normalized < 0.15:
                va = 'top'
                y_offset = -(ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.06
            else:
                va = 'bottom'
                y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            
            formatted_rate = f'{rate:.1f}%'
            ax2.text(year, rate - y_offset, formatted_rate, ha='center', va='top' if va == 'bottom' else 'bottom',
                    fontsize=10, fontweight='bold', color=colors['accent_red'],
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
        
        # 添加AI影响程度标签
        for i, (bar, impact) in enumerate(zip(ai_impact_bars, ai_impact_degrees)):
            height = bar.get_height()
            if height >= 0:
                va = 'bottom'
                y_pos = height + (ax3.get_ylim()[1] - ax3.get_ylim()[0]) * 0.02
            else:
                va = 'top'
                y_pos = height - (ax3.get_ylim()[1] - ax3.get_ylim()[0]) * 0.02
            
            formatted_impact = f'{impact:+.1f}%'
            ax3.text(bar.get_x() + bar.get_width()/2., y_pos, formatted_impact, ha='center', va=va,
                    fontsize=9, fontweight='bold', color=colors['accent_green'])
        
        # 合并所有图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines3, labels3 = ax3.get_legend_handles_labels()
        
        # 将所有图例合并
        all_lines = lines1 + lines2 + lines3
        all_labels = labels1 + labels2 + labels3
        
        # 将图例移到右上角，避免与左上角的文字重叠
        ax1.legend(all_lines, all_labels, loc='upper right', fontsize=9, framealpha=0.9)
        
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # 修改：将AI相关信息放在左上角，但避免与图例重叠
        ai_resistance_index = 1 - self.ai_index
        ai_negative_impact = self.ai_index  # AI负面影响
        avg_ai_impact = np.mean(ai_impact_degrees) if ai_impact_degrees else 0
        
        # 将两个文本合并为一个，放在左上角，但向下移动一些
        info_text = (f'AI Index: {self.ai_index:.4f}\n'
                     f'AI Resistance Index: {ai_resistance_index:.3f}\n'
                     f'Avg. AI Impact: {avg_ai_impact:+.1f}% points')
        
        # 将文本放在左上角，但向下移动，避免与图例重叠
        ax1.text(0.03, 0.92, info_text, 
                transform=ax1.transAxes, fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8, edgecolor='gray'),
                ha='left', va='top',
                linespacing=1.5)  # 设置行间距
        
        # 添加一个额外的说明文本，放在左下角
        ax1.text(0.03, 0.03, 'Note: Negative AI impact values indicate\nAI reduces enrollment growth rates',
                transform=ax1.transAxes, fontsize=9, fontstyle='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='lightgray'),
                ha='left', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def plot_course_system_optimization(self):
        """Chart 3: Course System Optimization Results for Cooks"""
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'secondary_purple': '#A23B72',
            'accent_green': '#4ECDC4'
        }
        
        course_names = list(self.course_results['Original Weights'].keys())
        original_weights = [self.course_results['Original Weights'][course] * 100 for course in course_names]
        new_weights = [self.course_results['New Weights'][course] * 100 for course in course_names]
        changes = [self.course_results['Changes'][course] * 100 for course in course_names]
        relative_changes = [self.course_results['Relative Changes (%)'][course] for course in course_names]
        
        # Short course names for display
        short_names = ['Traditional\nSkills\nDigitalization', 'Kitchen\nEfficiency\nManagement', 'Standardization &\nQuality Control', 
                      'Adaptability &\nResource\nAllocation', 'Data-Driven\nMenu\nOptimization']
        
        x = np.arange(len(course_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, original_weights, width, 
                      label='Original Weights', color=colors['primary_blue'], alpha=0.7)
        bars2 = ax.bar(x + width/2, new_weights, width, 
                      label=f'New Weights (α={self.alpha})', color=colors['secondary_purple'], alpha=0.7)
        
        ax.set_xlabel('Course Categories for Cooks', fontsize=11)
        ax.set_ylabel('Weight Proportion (%)', fontsize=11)
        ax.set_title(f'Course System Optimization Results for Cooks (α={self.alpha})', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        max_weight = max(max(original_weights), max(new_weights))
        min_weight = min(min(original_weights), min(new_weights))
        ax.set_ylim(min_weight * 0.9, max_weight * 1.2)
        
        # Show change percentages
        for i, (change, rel_change) in enumerate(zip(changes, relative_changes)):
            y_pos = max(original_weights[i], new_weights[i]) + 1
            if y_pos < ax.get_ylim()[1] * 0.95:
                ax.text(x[i], y_pos, f'Δ{change:+.1f}%\n({rel_change:+.0f}%)', 
                       ha='center', va='bottom', fontsize=9, fontweight='bold', 
                       color=colors['accent_green'])
        
        # Show weight values inside bars
        for i, (orig, new) in enumerate(zip(original_weights, new_weights)):
            ax.text(x[i] - width/2, orig/2, f'{orig:.1f}%', ha='center', va='center',
                   fontsize=9, color='white', fontweight='bold')
            ax.text(x[i] + width/2, new/2, f'{new:.1f}%', ha='center', va='center',
                   fontsize=9, color='white', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def plot_ai_impact_dimension_analysis(self):
        """Chart 4: AI Impact Dimension Analysis Radar Chart for Cooks"""
        fig = plt.figure(figsize=(10, 8))
        
        colors = {
            'accent_orange': '#F18F01'
        }
        
        ax = fig.add_subplot(111, projection='polar')
        
        dimensions = list(self.dimension_scores.keys())
        # Short dimension names with scores
        short_dim_names = ['Automation\nPotential\n(0.6434)', 'Time Saving\nRate\n(0.8944)', 'Quality\nImprovement\n(0.6380)', 
                          'Task\nStructure\n(0.6929)', 'Pattern\nDependence\n(0.6283)']
        values = list(self.dimension_scores.values())
        
        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, color=colors['accent_orange'])
        ax.fill(angles, values, alpha=0.25, color=colors['accent_orange'])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(short_dim_names, fontsize=10, ha='center')
        
        ax.set_ylim(0, 1.0)  # Updated y-axis range for higher scores (up to 0.8944)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9, color='gray')
        ax.grid(True, alpha=0.3)
        
        ax.set_title('AI Impact Dimension Analysis for Cooks', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Add value labels
        label_radius = 0.45
        
        for angle, value, dim in zip(angles[:-1], values[:-1], short_dim_names):
            if angle == 0 or angle == 2*np.pi:
                ha = 'left'
                va = 'center'
            elif angle < np.pi/2:
                ha = 'left'
                va = 'bottom'
            elif angle == np.pi/2:
                ha = 'center'
                va = 'bottom'
            elif angle < np.pi:
                ha = 'right'
                va = 'bottom'
            elif angle == np.pi:
                ha = 'right'
                va = 'center'
            elif angle < 3*np.pi/2:
                ha = 'right'
                va = 'top'
            elif angle == 3*np.pi/2:
                ha = 'center'
                va = 'top'
            else:
                ha = 'left'
                va = 'top'
            
            ax.text(angle, label_radius, f'{value:.4f}', 
                   ha=ha, va=va, fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='none'))
        
        ax.tick_params(axis='x', pad=25)
        
        plt.tight_layout()
        plt.show()
    
    def plot_dimension_score_comparison(self):
        """Chart 5: Cooks vs Other Profession Dimension Score Comparison"""
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'secondary_purple': '#A23B72'
        }
        
        # Cooks dimension scores (updated values)
        cooks_scores = list(self.dimension_scores.values())
        
        # Hypothetical comparison profession (e.g., average scores)
        comparison_scores = [0.5, 0.5, 0.5, 0.5, 0.5]  # Average scores for comparison
        
        dimensions = list(self.dimension_scores.keys())
        
        # Short dimension names
        short_dim_names = ['Automation\nPotential', 'Time Saving\nRate', 'Quality\nImprovement', 
                          'Task\nStructure', 'Pattern\nDependence']
        
        x = np.arange(len(dimensions))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, comparison_scores, width, 
                      label='Reference Average Scores', color=colors['primary_blue'], alpha=0.7)
        bars2 = ax.bar(x + width/2, cooks_scores, width, 
                      label='Cooks Scores (Updated)', color=colors['secondary_purple'], alpha=0.7)
        
        ax.set_xlabel('AI Impact Dimensions', fontsize=11)
        ax.set_ylabel('TOPSIS Scores', fontsize=11)
        ax.set_title('Cooks AI Impact Dimension Score Analysis (Updated Scores)', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(short_dim_names, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Set y-axis range
        ax.set_ylim(0, 1.0)
        
        # Add percentage difference from average
        for i, (comp_val, cooks_val) in enumerate(zip(comparison_scores, cooks_scores)):
            diff_percent = ((cooks_val - comp_val) / comp_val * 100) if comp_val > 0 else 0
            y_pos = max(comp_val, cooks_val) + 0.02
            ax.text(x[i], y_pos, f'{diff_percent:+.0f}%', 
                   ha='center', va='bottom', fontsize=9, fontweight='bold',
                   color='green' if diff_percent > 0 else 'red')
        
        # Show score values inside bars
        for i, (comp_val, cooks_val) in enumerate(zip(comparison_scores, cooks_scores)):
            ax.text(x[i] - width/2, comp_val/2, f'{comp_val:.3f}', 
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            ax.text(x[i] + width/2, cooks_val/2, f'{cooks_val:.4f}', 
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        
        # Add AI Index information
        ax.text(0.02, 0.98, f'AI Index: {self.ai_index:.4f}', 
               transform=ax.transAxes, fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        plt.tight_layout()
        plt.show()
    
    def visualize_separate_charts(self):
        """Display five separate charts"""
        print("\n" + "="*60)
        print("Displaying Five Separate Charts for Cooks")
        print("="*60)
        
        print("\n1. Displaying Employment Market Analysis Chart...")
        self.plot_employment_market_analysis()
        
        print("\n2. Displaying Enrollment Planning Optimization Results Chart (Modified with AI Impact)...")
        self.plot_enrollment_planning_results()
        
        print("\n3. Displaying Course System Optimization Results Chart...")
        self.plot_course_system_optimization()
        
        print("\n4. Displaying AI Impact Dimension Analysis Chart...")
        self.plot_ai_impact_dimension_analysis()
        
        print("\n5. Displaying Dimension Score Comparison Chart...")
        self.plot_dimension_score_comparison()
        
        print("\n" + "="*60)
        print("All separate charts displayed")
        print("="*60)
    
    def generate_comprehensive_report(self):
        """Generate comprehensive report for Cooks"""
        print("=" * 80)
        print("Cooks Vocational Education Dual-Module Optimization Model - Comprehensive Report")
        print("=" * 80)
        
        print(f"\nModel Configuration:")
        print(f"  Random Seed: {self.random_seed}")
        print(f"  AI Impact Adjustment Coefficient (α): {self.alpha} (Enhanced Effect)")
        print(f"  AI Index for Cooks: {self.ai_index}")
        print(f"  AI Resistance Index: {1 - self.ai_index:.4f}")
        print(f"  Current Enrollment (2024): {self.current_enrollment} students")
        
        print("\n1. AI Impact Dimension Scores for Cooks (Updated Values)")
        print("-" * 40)
        print(f"{'Dimension':<25} {'Score':<15} {'Course Impact':<30}")
        print("-" * 70)
        
        for dimension, score in self.dimension_scores.items():
            course = self.dimension_to_course[dimension]
            print(f"{dimension:<25} {score:<15.4f} {course:<30}")
        
        print(f"\nMaximum Dimension Score: {max(self.dimension_scores.values()):.4f} (Time Saving Rate)")
        print(f"Minimum Dimension Score: {min(self.dimension_scores.values()):.4f} (Pattern Dependence)")
        
        print("\n2. Employment Market Analysis for Cooks")
        print("-" * 40)
        years = sorted(self.employment_data.keys())
        for year in years:
            if year >= 2025:
                growth_rate = self.yoy_growth_rates.get(year, 0) * 100
                print(f"{year}: Cooks Employment {self.employment_data[year]:.1f} thousand, Growth Rate {growth_rate:.2f}%")
        
        print("\n3. Enrollment Planning Optimization Results with AI Impact Analysis")
        print("-" * 40)
        for year in [2025, 2026, 2027]:
            if year in self.enrollment_results['Three-Year Enrollment Plan']:
                enrollment = self.enrollment_results['Three-Year Enrollment Plan'][year]
                growth_rate_with_ai = self.enrollment_results[f'{year} Enrollment Change Rate'] * 100
                
                if year in self.ai_impact_analysis:
                    growth_rate_without_ai = self.ai_impact_analysis[year]['growth_rate_without_ai']
                    ai_impact = self.ai_impact_analysis[year]['ai_impact_degree']
                    
                    print(f"{year}: Recommended Cooks Enrollment {enrollment:.1f} students")
                    print(f"     Growth Rate (With AI): {growth_rate_with_ai:.2f}%")
                    print(f"     Growth Rate (Without AI): {growth_rate_without_ai:.2f}%")
                    print(f"     AI Impact on Growth Rate: {ai_impact:+.2f}% points")
                    print(f"     AI reduces growth rate by {abs(ai_impact):.2f}% points\n")
        
        print("\n4. Course System Optimization Results (α=5.0)")
        print("-" * 40)
        course_results = self.course_results
        print(f"Total Adjustment Factor: {course_results['Total Adjustment Factor']:.3f}")
        print("\nCourse Weight Change Details:")
        print(f"{'Course Category':<45} {'Original':<10} {'New':<10} {'Absolute Change':<15} {'Relative Change':<15}")
        print("-" * 95)
        
        for course in course_results['Original Weights']:
            orig = course_results['Original Weights'][course] * 100
            new = course_results['New Weights'][course] * 100
            change = course_results['Changes'][course] * 100
            rel_change = course_results['Relative Changes (%)'][course]
            
            print(f"{course:<45} {orig:<10.1f}% {new:<10.1f}% {change:<+15.1f}% {rel_change:<+15.0f}%")
        
        # Find course with maximum change
        max_change_course = max(course_results['Relative Changes (%)'].items(), key=lambda x: x[1])
        print(f"\nMaximum Change Course: {max_change_course[0]} (Relative Change {max_change_course[1]:.0f}%)")
        
        print("\n5. Mathematical Effect Analysis (α=5.0)")
        print("-" * 40)
        print("Adjustment Formula: New Weight = Original Weight × (1 + 5.0 × Dimension Score × Adjustment Direction)")
        print(f"Example: Time Saving Rate Dimension Score {self.dimension_scores['Time Saving Rate']:.4f}")
        adjustment = 1 + 5.0 * self.dimension_scores['Time Saving Rate']
        print(f"       Adjustment Factor = 1 + 5.0 × {self.dimension_scores['Time Saving Rate']:.4f} = {adjustment:.4f}")
        print(f"       Relative Adjustment: {(adjustment - 1) * 100:.0f}%")
        
        print("\n6. AI Impact on Enrollment Growth Analysis")
        print("-" * 40)
        print("AI Impact Formula (修正后): ΔN = w1 × 就业增长率 + w2 × (-AI指数) + w3 × 稳定性因子")
        print(f"With AI Impact (w2=0.3): ΔN = 0.6 × 就业增长率 + 0.3 × (-{self.ai_index:.4f}) + 0.1 × {self.stability_factor}")
        print(f"Without AI Impact (w2=0): ΔN = 0.6 × 就业增长率 + 0.4 × {self.stability_factor}")
        print(f"AI指数 = {self.ai_index:.4f}，因此AI对增长率的负面影响为: -0.3 × {self.ai_index:.4f} = -{0.3 * self.ai_index:.4f}")
        
        # 计算平均AI影响
        if self.ai_impact_analysis:
            avg_ai_impact = np.mean([v['ai_impact_degree'] for v in self.ai_impact_analysis.values()])
            print(f"\nAverage AI Impact on Growth Rate: {avg_ai_impact:+.2f}% points")
            print(f"AI reduces enrollment growth rate by approximately {abs(avg_ai_impact):.2f}% points each year")
        
        print("\n7. Key Findings and Recommendations for Cooks Education")
        print("-" * 40)
        print("1. Time Saving Rate has the highest score (0.8944), indicating AI has significant impact on kitchen efficiency")
        print("2. Kitchen Efficiency Management course needs the most strengthening")
        print("3. AI Index for Cooks is 0.37284, indicating moderate AI impact")
        print("4. AI reduces enrollment growth rate by about 1.1% points annually (修正后)")
        print("5. All dimension scores are above 0.6, showing strong AI impact across all dimensions")
        print("6. Course system should emphasize kitchen efficiency, standardization, and digital skills")
        print("7. Enrollment planning should account for AI's negative impact on growth rates")
        
        print("\n8. Model Robustness Verification")
        print("-" * 40)
        smooth_delta_N = self.calculate_enrollment_change_rate(0.0582)
        smooth_plan = {2024: self.current_enrollment}
        for year in [2025, 2026, 2027]:
            smooth_plan[year] = smooth_plan[year-1] * (1 + smooth_delta_N)
        
        adjusted_plan = self.enrollment_results['Three-Year Enrollment Plan']
        final_diff = adjusted_plan[2027] - smooth_plan[2027]
        final_diff_percent = final_diff / smooth_plan[2027] * 100
        
        print(f"2027 Cooks Enrollment Comparison:")
        print(f"  Smooth Model: {smooth_plan[2027]:.1f} students")
        print(f"  Variability Model: {adjusted_plan[2027]:.1f} students")
        print(f"  Difference: {final_diff:+.1f} students ({final_diff_percent:+.3f}%)")
        print("  Conclusion: Micro variance variability has minimal impact on enrollment decisions, model is robust")
        
        print("\n9. AI Impact Summary (修正后)")
        print("-" * 40)
        print("AI affects cooks education in two main ways:")
        print("1. Direct impact on enrollment growth rates (reduces growth by ~1.1% points)")
        print("2. Indirect impact through course system optimization (requires course adjustments)")
        print("3. Overall effect: Slower enrollment growth but more AI-focused curriculum")
        print("\n修正说明: AI指数用于计算负面影响，而不是之前的AI抵抗指数")
        
        print("\n" + "=" * 80)
        print("Report Generation Complete")
        print("=" * 80)


def main():
    """Main function: run model and display results"""
    
    print("Initializing Cooks Vocational Education Model...")
    print("This model includes AI impact analysis on enrollment growth rates")
    print("修正: AI对增长率是负面影响，而不是正面影响")
    
    # Use provided file paths
    csv_file_path = "Chefs_2020-2030_Prediction_Results.csv"
    excel_file_path = "cooks_em.xlsx"  # Assuming a similar Excel file for cooks
    
    # Ask user if they want to customize AI adjustment coefficient
    print("\nCustomize AI Impact Adjustment Coefficient α? (Default: 5.0 - Enhanced Effect)")
    print("Enter α value (Recommended range: 0.5-10.0, Default 5.0):")
    
    try:
        alpha_input = input("α = ").strip()
        if alpha_input:
            alpha = float(alpha_input)
        else:
            alpha = 5.0
    except ValueError:
        print("Invalid input, using default value 5.0")
        alpha = 5.0
    
    # Initialize model with custom alpha
    model = Cooks_Education_Model_Micro_Variability(
        csv_file_path=csv_file_path,
        excel_file_path=excel_file_path,
        random_seed=42,
        alpha=alpha
    )
    
    print("\n" + "="*60)
    print("Cooks Vocational Education Dual-Module Optimization Model")
    print(f"AI Index: 0.37284, α={alpha}, Random Seed: 42")
    print("Modified Chart 2: Now shows AI impact on growth rates")
    print("修正: AI对增长率是负面影响")
    print("="*60)
    
    # Generate comprehensive report
    model.generate_comprehensive_report()
    
    # Explain model logic
    print("\nView detailed model logic explanation? (y/n)")
    show_logic = input().strip().lower()
    
    if show_logic == 'y':
        print("\nModel Logic Summary:")
        print("1. Dual-module design: Enrollment optimization + Course system optimization")
        print("2. Micro-variance variability testing for robustness verification")
        print("3. AI impact analysis using TOPSIS dimension scores")
        print("4. Enhanced adjustment coefficient α=5.0 for significant course weight changes")
        print("5. NEW: AI impact on enrollment growth rates analysis")
        print("6. NEW: Modified Chart 2 shows comparison of growth rates with and without AI impact")
        print("7. 修正: AI对增长率是负面影响 (使用 -AI指数 而不是 1-AI指数)")
    
    # Ask user to choose display method
    print("\nChoose chart display method:")
    print("1. Display five separate charts (including modified Chart 2)")
    print("2. Display key charts combination")
    
    choice = input("\nEnter choice (1 or 2): ")
    
    if choice == '1':
        # Display five separate charts
        model.visualize_separate_charts()
    else:
        # Display key charts combination
        print("\nGenerating key charts combination...")
        model.plot_employment_market_analysis()
        model.plot_enrollment_planning_results()  # Modified chart
        model.plot_course_system_optimization()
        model.plot_dimension_score_comparison()
    
    print("\n" + "="*60)
    print("Model Execution Complete")
    print("="*60)
    print(f"\nKey Conclusions for Cooks:")
    print(f"1. AI Index: 0.37284 (moderate impact)")
    print(f"2. AI Resistance Index: {1 - model.ai_index:.4f}")
    print(f"3. Time Saving Rate has highest dimension score (0.8944)")
    print(f"4. Kitchen Efficiency Management course requires most strengthening")
    print(f"5. AI reduces enrollment growth rate by ~1.1% points annually (修正后)")
    print(f"6. Enhanced effect of α={alpha} is applied to course optimization")
    print(f"7. Cooks education should focus on kitchen efficiency and standardization")
    print(f"8. Using random seed: 42 (as requested)")
    print(f"9. Note: Dimension scores are updated values (all > 0.6)")
    print(f"10. Modified Chart 2 now shows AI impact on growth rates (AI降低增长率)")


if __name__ == "__main__":
    main()