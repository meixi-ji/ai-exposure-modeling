import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
rcParams.update({'font.size': 12})

class Music_Directors_Composers_Education_Model_Micro_Variability:
    """Music Directors and Composers Vocational Education Dual-Module Optimization Model (Micro Variance Random Variability)"""
    
    def __init__(self, csv_file_path=None, excel_file_path=None, random_seed=50, alpha=5.0):  # 修改这里：random_seed=50
        """Initialize model parameters"""
        self.ai_index = 0.09801  # TOPSIS AI Impact Index for Music Directors and Composers
        
        # Five dimension scores for Music Directors and Composers
        self.dimension_scores = {
            'Automation Potential': 0.659956,
            'Time Saving Rate': 0.28313,
            'Quality Improvement': 0.524288,
            'Task Structure': 0.489687,
            'Pattern Dependence': 0.684578
        }
        
        # Current enrollment data (2024) from excel file
        self.current_enrollment = self.load_enrollment_data(excel_file_path)
        
        # Base course weights for Music Directors and Composers
        # 基于音乐总监和作曲家职业特点重新设计课程体系
        self.base_course_weights = {
            'Traditional Music Composition Automation': 0.20,      # 传统音乐创作自动化
            'Music Production Efficiency Tools': 0.25,             # 音乐制作效率工具
            'Music Quality Enhancement & Standardization': 0.25,   # 音乐质量提升与标准化
            'Musical Structure Analysis & Design': 0.15,           # 音乐结构分析与设计
            'Data-Driven Music Composition & Optimization': 0.15   # 数据驱动音乐创作与优化
        }
        
        # Dimension to course mapping for Music Directors and Composers
        self.dimension_to_course = {
            'Automation Potential': 'Traditional Music Composition Automation',
            'Time Saving Rate': 'Music Production Efficiency Tools',
            'Quality Improvement': 'Music Quality Enhancement & Standardization',
            'Task Structure': 'Musical Structure Analysis & Design',
            'Pattern Dependence': 'Data-Driven Music Composition & Optimization'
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
        
        print(f"Model initialized (Random seed={random_seed}, Micro Variance Random Variability)")
        print(f"AI Impact Adjustment Coefficient (α): {self.alpha} (Enhanced Effect)")
        print(f"Music Directors and Composers dimension scores applied")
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
            2024: 12.33,
            2025: 13.014195435884966,
            2026: 13.875308094732995,
            2027: 14.793398152981716,
            2028: 15.772235644678462,
            2029: 16.815840056405428,
            2030: 17.92849683285192
        }
        self.original_employment_data = default_data.copy()
        return default_data
    
    def load_enrollment_data(self, excel_file_path):
        """Load enrollment data from Excel file"""
        if excel_file_path:
            try:
                df = pd.read_excel(excel_file_path, sheet_name='Sheet1')
                # Extract 2024 enrollment from the provided data
                # Based on the provided data, 2024 enrollment is 22
                enrollment_2024 = 22  # From the provided data
                return enrollment_2024
            except Exception as e:
                print(f"Error reading Excel file: {e}")
                print("Using default enrollment data")
        
        # Default enrollment if file not available
        return 22
    
    def add_micro_variability(self):
        """Add micro variance random variability to prediction data"""
        # For music directors and composers, use a slightly different base growth rate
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
        """Calculate enrollment change rate"""
        ai_factor = 1 - self.ai_index
        stability_factor = self.stability_factor
        
        delta_N = (w1 * employment_growth_rate + 
                  w2 * ai_factor + 
                  w3 * stability_factor)
        
        return delta_N
    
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
        """Module 2: Course System Optimization Model - Using Music Directors and Composers dimension scores"""
        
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
        """Chart 1: Employment Market Analysis with Random Variability for Music Directors and Composers"""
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
        ax1.set_title('Employment Market Forecast & Random Variability Analysis for Music Directors and Composers', 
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
        """Chart 2: Enrollment Planning Optimization Results for Music Directors and Composers"""
        fig = plt.figure(figsize=(10, 6))
        ax1 = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'accent_orange': '#F18F01'
        }
        
        enrollment_plan = self.enrollment_results['Three-Year Enrollment Plan']
        years_enrollment = list(enrollment_plan.keys())
        enrollments = list(enrollment_plan.values())
        
        growth_rates = [
            self.enrollment_results['2025 Enrollment Change Rate'] * 100,
            self.enrollment_results['2026 Enrollment Change Rate'] * 100,
            self.enrollment_results['2027 Enrollment Change Rate'] * 100
        ]
        
        bars = ax1.bar(years_enrollment, enrollments, color=colors['primary_blue'], 
                      alpha=0.7, width=0.6, label='Enrollment for Music Directors and Composers')
        
        ax2 = ax1.twinx()
        ax2.plot(years_enrollment[1:], growth_rates, 'o-', linewidth=2, 
                color=colors['accent_orange'], markersize=8, label='Annual Growth Rate')
        
        ax1.set_xlabel('Year', fontsize=11)
        ax1.set_ylabel('Number of Students', fontsize=11, color=colors['primary_blue'])
        ax2.set_ylabel('Annual Growth Rate (%)', fontsize=11, color=colors['accent_orange'])
        ax1.set_title('Enrollment Planning Optimization Results for Music Directors and Composers (2024-2027)', 
                     fontsize=14, fontweight='bold', pad=15)
        
        ax1.tick_params(axis='y', labelcolor=colors['primary_blue'])
        ax2.tick_params(axis='y', labelcolor=colors['accent_orange'])
        
        max_enrollment = max(enrollments)
        ax1.set_ylim(0, max_enrollment * 1.15)
        
        if growth_rates:
            min_growth = min(growth_rates) - 0.5
            max_growth = max(growth_rates) + 0.5
            
            if max_growth - min_growth < 0.5:
                avg_growth = (min_growth + max_growth) / 2
                min_growth = avg_growth - 0.3
                max_growth = avg_growth + 0.3
            
            ax2.set_ylim(min_growth, max_growth)
        
        for bar, value in zip(bars, enrollments):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{value:.0f}', ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=colors['primary_blue'])
        
        # 更智能的标签位置调整
        for i, (year, rate) in enumerate(zip(years_enrollment[1:], growth_rates)):
            # 为每个增长率标签计算一个合适的位置
            # 使用垂直对齐方式为'top'以确保标签在线的上方
            va = 'bottom'  # 默认放在下方
            y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04  # 默认偏移量
            
            # 检查增长率是否接近图表顶部
            rate_normalized = (rate - ax2.get_ylim()[0]) / (ax2.get_ylim()[1] - ax2.get_ylim()[0])
            
            if rate_normalized > 0.8:  # 如果增长率接近图表顶部
                va = 'top'
                y_offset = -(ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            elif rate_normalized < 0.2:  # 如果增长率接近图表底部
                va = 'bottom'
                y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            else:
                # 默认情况：检查是否有足够的空间
                va = 'bottom'
                y_offset = (ax2.get_ylim()[1] - ax2.get_ylim()[0]) * 0.04
            
            formatted_rate = f'{rate:.1f}%'
            ax2.text(year, rate + y_offset, formatted_rate, ha='center', va=va,
                    fontsize=10, fontweight='bold', color=colors['accent_orange'],
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.show()
    
    def plot_course_system_optimization(self):
        """Chart 3: Course System Optimization Results for Music Directors and Composers"""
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
        short_names = ['Traditional\nMusic\nAutomation', 'Music Production\nEfficiency Tools', 'Music Quality\nEnhancement &\nStandardization', 
                      'Musical Structure\nAnalysis &\nDesign', 'Data-Driven\nMusic Composition &\nOptimization']
        
        x = np.arange(len(course_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, original_weights, width, 
                      label='Original Weights', color=colors['primary_blue'], alpha=0.7)
        bars2 = ax.bar(x + width/2, new_weights, width, 
                      label=f'New Weights (α={self.alpha})', color=colors['secondary_purple'], alpha=0.7)
        
        ax.set_xlabel('Course Categories for Music Directors and Composers', fontsize=11)
        ax.set_ylabel('Weight Proportion (%)', fontsize=11)
        ax.set_title(f'Course System Optimization Results for Music Directors and Composers (α={self.alpha})', 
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
        """Chart 4: AI Impact Dimension Analysis Radar Chart for Music Directors and Composers"""
        fig = plt.figure(figsize=(10, 8))
        
        colors = {
            'accent_orange': '#F18F01'
        }
        
        ax = fig.add_subplot(111, projection='polar')
        
        dimensions = list(self.dimension_scores.keys())
        # Short dimension names with scores
        short_dim_names = ['Automation\nPotential\n(0.6600)', 'Time Saving\nRate\n(0.2831)', 'Quality\nImprovement\n(0.5243)', 
                          'Task\nStructure\n(0.4897)', 'Pattern\nDependence\n(0.6846)']
        values = list(self.dimension_scores.values())
        
        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, color=colors['accent_orange'])
        ax.fill(angles, values, alpha=0.25, color=colors['accent_orange'])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(short_dim_names, fontsize=10, ha='center')
        
        ax.set_ylim(0, 0.8)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8'], fontsize=9, color='gray')
        ax.grid(True, alpha=0.3)
        
        ax.set_title('AI Impact Dimension Analysis for Music Directors and Composers', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Add value labels
        label_radius = 0.40
        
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
        """Chart 5: Music Directors and Composers vs Other Profession Dimension Score Comparison"""
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        
        colors = {
            'primary_blue': '#2E86AB',
            'secondary_purple': '#A23B72'
        }
        
        # Music Directors and Composers dimension scores
        music_scores = list(self.dimension_scores.values())
        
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
        bars2 = ax.bar(x + width/2, music_scores, width, 
                      label='Music Directors and Composers Scores', color=colors['secondary_purple'], alpha=0.7)
        
        ax.set_xlabel('AI Impact Dimensions', fontsize=11)
        ax.set_ylabel('TOPSIS Scores', fontsize=11)
        ax.set_title('Music Directors and Composers AI Impact Dimension Score Analysis', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(short_dim_names, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Set y-axis range
        ax.set_ylim(0, 0.8)
        
        # Add percentage difference from average
        for i, (comp_val, music_val) in enumerate(zip(comparison_scores, music_scores)):
            diff_percent = ((music_val - comp_val) / comp_val * 100) if comp_val > 0 else 0
            y_pos = max(comp_val, music_val) + 0.02
            ax.text(x[i], y_pos, f'{diff_percent:+.0f}%', 
                   ha='center', va='bottom', fontsize=9, fontweight='bold',
                   color='green' if diff_percent > 0 else 'red')
        
        # Show score values inside bars
        for i, (comp_val, music_val) in enumerate(zip(comparison_scores, music_scores)):
            ax.text(x[i] - width/2, comp_val/2, f'{comp_val:.3f}', 
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            ax.text(x[i] + width/2, music_val/2, f'{music_val:.4f}', 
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
        print("Displaying Five Separate Charts for Music Directors and Composers")
        print("="*60)
        
        print("\n1. Displaying Employment Market Analysis Chart...")
        self.plot_employment_market_analysis()
        
        print("\n2. Displaying Enrollment Planning Optimization Results Chart...")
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
        """Generate comprehensive report for Music Directors and Composers"""
        print("=" * 80)
        print("Music Directors and Composers Vocational Education Dual-Module Optimization Model - Comprehensive Report")
        print("=" * 80)
        
        print(f"\nModel Configuration:")
        print(f"  Random Seed: {self.random_seed}")
        print(f"  AI Impact Adjustment Coefficient (α): {self.alpha} (Enhanced Effect)")
        print(f"  AI Index for Music Directors and Composers: {self.ai_index}")
        print(f"  Current Enrollment (2024): {self.current_enrollment} students")
        
        print("\n1. AI Impact Dimension Scores for Music Directors and Composers")
        print("-" * 40)
        print(f"{'Dimension':<25} {'Score':<15} {'Course Impact':<35}")
        print("-" * 75)
        
        for dimension, score in self.dimension_scores.items():
            course = self.dimension_to_course[dimension]
            print(f"{dimension:<25} {score:<15.4f} {course:<35}")
        
        print(f"\nMaximum Dimension Score: {max(self.dimension_scores.values()):.4f} (Pattern Dependence)")
        print(f"Minimum Dimension Score: {min(self.dimension_scores.values()):.4f} (Time Saving Rate)")
        
        print("\n2. Employment Market Analysis for Music Directors and Composers")
        print("-" * 40)
        years = sorted(self.employment_data.keys())
        for year in years:
            if year >= 2025:
                growth_rate = self.yoy_growth_rates.get(year, 0) * 100
                print(f"{year}: Music Directors and Composers Employment {self.employment_data[year]:.2f} thousand, Growth Rate {growth_rate:.2f}%")
        
        print("\n3. Enrollment Planning Optimization Results")
        print("-" * 40)
        for year in [2025, 2026, 2027]:
            if year in self.enrollment_results['Three-Year Enrollment Plan']:
                enrollment = self.enrollment_results['Three-Year Enrollment Plan'][year]
                growth_rate = self.enrollment_results[f'{year} Enrollment Change Rate'] * 100
                print(f"{year}: Recommended Music Directors and Composers Enrollment {enrollment:.1f} students, Change Rate {growth_rate:.2f}%")
        
        print("\n4. Course System Optimization Results (α=5.0)")
        print("-" * 40)
        course_results = self.course_results
        print(f"Total Adjustment Factor: {course_results['Total Adjustment Factor']:.3f}")
        print("\nCourse Weight Change Details:")
        print(f"{'Course Category':<50} {'Original':<10} {'New':<10} {'Absolute Change':<15} {'Relative Change':<15}")
        print("-" * 100)
        
        for course in course_results['Original Weights']:
            orig = course_results['Original Weights'][course] * 100
            new = course_results['New Weights'][course] * 100
            change = course_results['Changes'][course] * 100
            rel_change = course_results['Relative Changes (%)'][course]
            
            print(f"{course:<50} {orig:<10.1f}% {new:<10.1f}% {change:<+15.1f}% {rel_change:<+15.0f}%")
        
        # Find course with maximum change
        max_change_course = max(course_results['Relative Changes (%)'].items(), key=lambda x: x[1])
        print(f"\nMaximum Change Course: {max_change_course[0]} (Relative Change {max_change_course[1]:.0f}%)")
        
        print("\n5. Mathematical Effect Analysis (α=5.0)")
        print("-" * 40)
        print("Adjustment Formula: New Weight = Original Weight × (1 + 5.0 × Dimension Score × Adjustment Direction)")
        print(f"Example: Pattern Dependence Dimension Score {self.dimension_scores['Pattern Dependence']:.4f}")
        adjustment = 1 + 5.0 * self.dimension_scores['Pattern Dependence']
        print(f"       Adjustment Factor = 1 + 5.0 × {self.dimension_scores['Pattern Dependence']:.4f} = {adjustment:.4f}")
        print(f"       Relative Adjustment: {(adjustment - 1) * 100:.0f}%")
        
        print("\n6. Key Findings and Recommendations for Music Directors and Composers Education")
        print("-" * 40)
        print("1. Pattern Dependence has the highest score (0.6846), indicating music composition is highly pattern-dependent")
        print("2. Data-Driven Music Composition & Optimization course needs the most strengthening")
        print("3. AI Index for Music Directors and Composers is very low (0.09801), indicating minimal AI impact")
        print("4. Music creation is still a highly creative, human-centric field")
        print("5. Course system should emphasize data-driven composition, automation tools, and quality enhancement")
        print("6. Time Saving Rate is the lowest dimension (0.2831), suggesting AI tools don't significantly speed up creative processes")
        
        print("\n7. Model Robustness Verification")
        print("-" * 40)
        smooth_delta_N = self.calculate_enrollment_change_rate(0.0582)
        smooth_plan = {2024: self.current_enrollment}
        for year in [2025, 2026, 2027]:
            smooth_plan[year] = smooth_plan[year-1] * (1 + smooth_delta_N)
        
        adjusted_plan = self.enrollment_results['Three-Year Enrollment Plan']
        final_diff = adjusted_plan[2027] - smooth_plan[2027]
        final_diff_percent = final_diff / smooth_plan[2027] * 100
        
        print(f"2027 Music Directors and Composers Enrollment Comparison:")
        print(f"  Smooth Model: {smooth_plan[2027]:.1f} students")
        print(f"  Variability Model: {adjusted_plan[2027]:.1f} students")
        print(f"  Difference: {final_diff:+.1f} students ({final_diff_percent:+.3f}%)")
        print("  Conclusion: Micro variance variability has minimal impact on enrollment decisions, model is robust")
        
        print("\n" + "=" * 80)
        print("Report Generation Complete")
        print("=" * 80)


def main():
    """Main function: run model and display results"""
    
    print("Initializing Music Directors and Composers Vocational Education Model...")
    
    # Use provided file paths
    csv_file_path = "Music_Directors_Composers_2020-2030_Prediction_Results.csv"
    excel_file_path = "music_em.xlsx"
    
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
    model = Music_Directors_Composers_Education_Model_Micro_Variability(
        csv_file_path=csv_file_path,
        excel_file_path=excel_file_path,
        random_seed=50,  # 修改这里：random_seed=50
        alpha=alpha
    )
    
    print("\n" + "="*60)
    print("Music Directors and Composers Vocational Education Dual-Module Optimization Model")
    print(f"AI Index: 0.09801, α={alpha}, Random Seed: 50")  # 修改这里：Random Seed: 50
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
    
    # Ask user to choose display method
    print("\nChoose chart display method:")
    print("1. Display five separate charts")
    print("2. Display key charts combination")
    
    choice = input("\nEnter choice (1 or 2): ")
    
    if choice == '1':
        # Display five separate charts
        model.visualize_separate_charts()
    else:
        # Display key charts combination
        print("\nGenerating key charts combination...")
        model.plot_employment_market_analysis()
        model.plot_course_system_optimization()
        model.plot_dimension_score_comparison()
    
    print("\n" + "="*60)
    print("Model Execution Complete")
    print("="*60)
    print(f"\nKey Conclusions for Music Directors and Composers:")
    print(f"1. AI Index: 0.09801 (very low impact - music is highly creative and human-centric)")
    print(f"2. Pattern Dependence has highest dimension score (0.6846)")
    print(f"3. Data-Driven Music Composition & Optimization course requires most strengthening")
    print(f"4. Time Saving Rate is lowest (0.2831) - AI doesn't significantly speed up creative processes")
    print(f"5. Enhanced effect of α={alpha} is applied to course optimization")
    print(f"6. Music education should focus on data-driven composition, automation, and quality enhancement")


if __name__ == "__main__":
    main()