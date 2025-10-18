import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pandas as pd
from matplotlib import rc

rc("font", family="AppleGothic")
plt.rcParams["axes.unicode_minus"] = False

# 실제 호놀룰루 건물 데이터 로드
def load_building_data():
    df = pd.read_csv('honolulu_building_data.csv')
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # 일별 데이터로 집계 (분석 단순화)
    daily_data = df.groupby(['year', 'month', 'day']).agg({
        'outdoor_temp': 'mean',
        'solar_irradiance': 'mean', 
        'power_consumption': 'sum',  # 일일 총 전력사용량
        'occupancy_rate': 'mean'
    }).reset_index()
    
    daily_data['day_of_year'] = pd.to_datetime(daily_data[['year', 'month', 'day']]).dt.dayofyear
    
    return daily_data

# 데이터 로드
print("호놀룰루 Pacific Business Center 데이터 로드 중...")
df = load_building_data()

days = df['day_of_year'].values
outdoor_temp = df['outdoor_temp'].values
power_consumption = df['power_consumption'].values
solar_irradiance = df['solar_irradiance'].values
occupancy_rate = df['occupancy_rate'].values

# 기본부하와 냉방부하 분리 (추정)
base_load_daily = 18.5 * 24 * occupancy_rate  # 일일 기본부하
cooling_load = power_consumption - base_load_daily

# 기본 선형 회귀 분석
X = outdoor_temp.reshape(-1, 1)
y = power_consumption
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

# 시각화 - R² 중심 분석
def show_correlation_analysis():
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    
    plt.figure(figsize=(15, 10))
    
    # 각 변수별 R² 계산
    X_temp = outdoor_temp.reshape(-1, 1)
    X_solar = solar_irradiance.reshape(-1, 1)
    X_occ = occupancy_rate.reshape(-1, 1)
    
    model_temp = LinearRegression().fit(X_temp, power_consumption)
    model_solar = LinearRegression().fit(X_solar, power_consumption)
    model_occ = LinearRegression().fit(X_occ, power_consumption)
    
    r2_temp = r2_score(power_consumption, model_temp.predict(X_temp))
    r2_solar = r2_score(power_consumption, model_solar.predict(X_solar))
    r2_occ = r2_score(power_consumption, model_occ.predict(X_occ))
    
    # 1. 온도 vs 전력 (R² 표시)
    plt.subplot(2, 3, 1)
    plt.scatter(outdoor_temp, power_consumption, alpha=0.6, color="orange")
    plt.plot(outdoor_temp, model_temp.predict(X_temp), color="red", linewidth=2)
    plt.xlabel("Outdoor Temperature (°C)")
    plt.ylabel("Daily Power (kWh)")
    plt.title(f"Temperature vs Power\nR² = {r2_temp:.3f} (24.1%)")
    plt.grid(True, alpha=0.3)
    
    # 2. 재실률 vs 전력 (최고 R²)
    plt.subplot(2, 3, 2)
    plt.scatter(occupancy_rate, power_consumption, alpha=0.6, color="purple")
    plt.plot(occupancy_rate, model_occ.predict(X_occ), color="red", linewidth=2)
    plt.xlabel("Occupancy Rate")
    plt.ylabel("Daily Power (kWh)")
    plt.title(f"Occupancy vs Power\nR² = {r2_occ:.3f} (69.3%) ★BEST")
    plt.grid(True, alpha=0.3)
    
    # 3. 일사량 vs 전력 (낮은 R²)
    plt.subplot(2, 3, 3)
    plt.scatter(solar_irradiance, power_consumption, alpha=0.6, color="gold")
    plt.plot(solar_irradiance, model_solar.predict(X_solar), color="red", linewidth=2)
    plt.xlabel("Solar Irradiance (W/m²)")
    plt.ylabel("Daily Power (kWh)")
    plt.title(f"Solar vs Power\nR² = {r2_solar:.3f} (21.1%)")
    plt.grid(True, alpha=0.3)
    
    # 4. R² 비교 막대그래프
    plt.subplot(2, 3, 4)
    factors = ['Temperature', 'Solar', 'Occupancy']
    r2_values = [r2_temp, r2_solar, r2_occ]
    colors = ['orange', 'gold', 'purple']
    bars = plt.bar(factors, r2_values, color=colors, alpha=0.7)
    plt.ylabel("R² Value")
    plt.title("Single Variable R² Comparison")
    plt.ylim(0, 0.8)
    for bar, r2 in zip(bars, r2_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{r2:.3f}', ha='center', va='bottom')
    plt.grid(True, alpha=0.3)
    
    # 5. 재실률별 온도 민감도
    plt.subplot(2, 3, 5)
    high_occ_mask = occupancy_rate > 0.4
    low_occ_mask = occupancy_rate < 0.2
    
    plt.scatter(outdoor_temp[high_occ_mask], power_consumption[high_occ_mask], 
               alpha=0.6, color="red", label="High Occupancy (>40%)")
    plt.scatter(outdoor_temp[low_occ_mask], power_consumption[low_occ_mask], 
               alpha=0.6, color="blue", label="Low Occupancy (<20%)")
    
    if np.sum(high_occ_mask) > 1:
        X_high = outdoor_temp[high_occ_mask].reshape(-1, 1)
        y_high = power_consumption[high_occ_mask]
        model_high = LinearRegression().fit(X_high, y_high)
        plt.plot(outdoor_temp[high_occ_mask], model_high.predict(X_high), 
                color="red", linewidth=2, alpha=0.8)
    
    if np.sum(low_occ_mask) > 1:
        X_low = outdoor_temp[low_occ_mask].reshape(-1, 1)
        y_low = power_consumption[low_occ_mask]
        model_low = LinearRegression().fit(X_low, y_low)
        plt.plot(outdoor_temp[low_occ_mask], model_low.predict(X_low), 
                color="blue", linewidth=2, alpha=0.8)
    
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Power (kWh)")
    plt.title("Temperature Sensitivity by Occupancy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. 다중변수 R² 비교
    plt.subplot(2, 3, 6)
    X_multi = np.column_stack([outdoor_temp, occupancy_rate])
    model_multi = LinearRegression().fit(X_multi, power_consumption)
    r2_multi = r2_score(power_consumption, model_multi.predict(X_multi))
    
    combinations = ['Temp Only', 'Occ Only', 'Temp+Occ']
    r2_combos = [r2_temp, r2_occ, r2_multi]
    colors_combo = ['orange', 'purple', 'green']
    
    bars = plt.bar(combinations, r2_combos, color=colors_combo, alpha=0.7)
    plt.ylabel("R² Value")
    plt.title("Multi-Variable R² Comparison")
    plt.ylim(0, 1.0)
    for bar, r2 in zip(bars, r2_combos):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{r2:.3f}', ha='center', va='bottom')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def show_occupancy_based_analysis():
    plt.figure(figsize=(15, 10))
    
    # 재실률 기준 데이터 분리
    high_occ_mask = occupancy_rate > 0.4  # 평일
    low_occ_mask = occupancy_rate < 0.2   # 주말
    
    # 1. 연간 재실률 패턴
    plt.subplot(2, 3, 1)
    plt.plot(days, occupancy_rate, color="purple", linewidth=1)
    plt.axhline(y=0.4, color="red", linestyle="--", alpha=0.7, label="High Occ (>40%)")
    plt.axhline(y=0.2, color="blue", linestyle="--", alpha=0.7, label="Low Occ (<20%)")
    plt.xlabel("Day of Year")
    plt.ylabel("Occupancy Rate")
    plt.title("Annual Occupancy Pattern")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. 재실률별 전력사용량 분포
    plt.subplot(2, 3, 2)
    plt.hist(power_consumption[high_occ_mask], bins=20, alpha=0.6, color="red", 
             label=f"High Occ (n={np.sum(high_occ_mask)})")
    plt.hist(power_consumption[low_occ_mask], bins=20, alpha=0.6, color="blue", 
             label=f"Low Occ (n={np.sum(low_occ_mask)})")
    plt.xlabel("Daily Power Consumption (kWh)")
    plt.ylabel("Frequency")
    plt.title("Power Distribution by Occupancy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. 재실률별 냉방부하
    plt.subplot(2, 3, 3)
    plt.scatter(occupancy_rate, cooling_load, alpha=0.6, color="red")
    plt.xlabel("Occupancy Rate")
    plt.ylabel("Cooling Load (kWh)")
    plt.title("Cooling Load vs Occupancy")
    plt.grid(True, alpha=0.3)
    
    # 4. 재실률별 평균 전력사용량
    plt.subplot(2, 3, 4)
    occ_ranges = ['<20%', '20-40%', '>40%']
    avg_powers = [
        power_consumption[occupancy_rate < 0.2].mean(),
        power_consumption[(occupancy_rate >= 0.2) & (occupancy_rate <= 0.4)].mean(),
        power_consumption[occupancy_rate > 0.4].mean()
    ]
    colors = ['blue', 'orange', 'red']
    bars = plt.bar(occ_ranges, avg_powers, color=colors, alpha=0.7)
    plt.ylabel("Average Power (kWh)")
    plt.title("Average Power by Occupancy Range")
    for bar, power in zip(bars, avg_powers):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                f'{power:.0f}', ha='center', va='bottom')
    plt.grid(True, alpha=0.3)
    
    # 5. 재실률과 온도의 상호작용
    plt.subplot(2, 3, 5)
    # 온도 구간별 재실률 영향
    temp_low = outdoor_temp < 25
    temp_high = outdoor_temp >= 25
    
    plt.scatter(occupancy_rate[temp_low], power_consumption[temp_low], 
               alpha=0.6, color="blue", label="Cool (<25°C)")
    plt.scatter(occupancy_rate[temp_high], power_consumption[temp_high], 
               alpha=0.6, color="red", label="Warm (≥25°C)")
    plt.xlabel("Occupancy Rate")
    plt.ylabel("Power Consumption (kWh)")
    plt.title("Occupancy-Power by Temperature")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. 월별 재실률과 전력사용량
    plt.subplot(2, 3, 6)
    monthly_occ = []
    monthly_power = []
    months = range(1, 13)
    
    for month in months:
        month_mask = (days >= (month-1)*30 + 1) & (days <= month*30)
        monthly_occ.append(occupancy_rate[month_mask].mean())
        monthly_power.append(power_consumption[month_mask].mean())
    
    plt.scatter(monthly_occ, monthly_power, s=100, alpha=0.7, color="green")
    for i, month in enumerate(months):
        plt.annotate(f'{month}', (monthly_occ[i], monthly_power[i]), 
                    xytext=(5, 5), textcoords='offset points')
    plt.xlabel("Monthly Avg Occupancy Rate")
    plt.ylabel("Monthly Avg Power (kWh)")
    plt.title("Monthly Occupancy vs Power")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# 분석 실행
print("=== 1. Correlation Analysis (R² Focus) ===")
show_correlation_analysis()

print("\n=== 2. Occupancy-Based Analysis ===")
show_occupancy_based_analysis()

print(f"\n=== Pacific Business Center Analysis Results ===")
print(f"Regression Analysis:")
print(f"R-squared: {r2:.3f}")
print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Equation: Power = {model.intercept_:.2f} + {model.coef_[0]:.2f} × Temperature")

print(f"\nData Summary:")
print(f"Average Outdoor Temperature: {outdoor_temp.mean():.1f}°C")
print(f"Average Daily Power Consumption: {power_consumption.mean():.1f} kWh")
print(f"Average Cooling Load: {cooling_load.mean():.1f} kWh")
print(f"Average Solar Irradiance: {solar_irradiance.mean():.1f} W/m²")
print(f"Average Occupancy Rate: {occupancy_rate.mean():.1%}")
print(f"Temperature Range: {outdoor_temp.min():.1f}°C ~ {outdoor_temp.max():.1f}°C")

# 계절별 분석
seasons = ['Winter (Dec-Feb)', 'Spring (Mar-May)', 'Summer (Jun-Aug)', 'Fall (Sep-Nov)']
season_months = [[12, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]

print(f"\nSeasonal Analysis:")
for i, (season, months) in enumerate(zip(seasons, season_months)):
    mask = df['month'].isin(months)
    season_data = df[mask]
    print(f"{season}: Avg Temp {season_data['outdoor_temp'].mean():.1f}°C, "
          f"Avg Power {season_data['power_consumption'].sum()/len(season_data):.1f}kWh")
