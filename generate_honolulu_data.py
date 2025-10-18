import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 호놀룰루 공항 사무용 건물 A (Pacific Business Center) 데이터 생성
def generate_honolulu_building_data():
    # 2023년 1년간 시간별 데이터 (8760시간)
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(8760)]
    
    data = []
    
    for i, dt in enumerate(dates):
        day_of_year = dt.timetuple().tm_yday
        hour = dt.hour
        is_weekend = dt.weekday() >= 5
        
        # 미국 공휴일 (간소화)
        holidays = [1, 16, 50, 144, 185, 247, 276, 317, 327, 359]  # 주요 공휴일 날짜
        is_holiday = day_of_year in holidays
        
        # 호놀룰루 외기온도 (실제 기후 데이터 기반)
        # 7-8월 최고, 1-2월 최저 (북반구 패턴)
        base_temp = 25.5 + 2.8 * np.sin(2 * np.pi * (day_of_year - 105) / 365)  # 7월 15일 최고점
        daily_variation = 3.5 * np.sin(2 * np.pi * (hour - 6) / 24)  # 오후 2시 최고
        outdoor_temp = base_temp + daily_variation + np.random.normal(0, 0.6)
        outdoor_temp = np.clip(outdoor_temp, 20, 32)
        
        # 일사량 (W/m²) - 위도 21.3°N 기준
        if 6 <= hour <= 18:  # 일출~일몰
            solar_angle = np.sin(np.pi * (hour - 6) / 12)
            seasonal_factor = 0.8 + 0.4 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            solar_irradiance = 900 * solar_angle * seasonal_factor + np.random.normal(0, 50)
            solar_irradiance = max(0, solar_irradiance)
        else:
            solar_irradiance = 0
        
        # 재실률 계산
        if is_weekend or is_holiday:
            if 8 <= hour <= 17:
                occupancy_rate = 0.15  # 주말/공휴일 최소 인원
            else:
                occupancy_rate = 0.05
        else:  # 평일
            if 7 <= hour <= 8:
                occupancy_rate = 0.3 + 0.4 * (hour - 7)  # 출근시간
            elif 9 <= hour <= 17:
                occupancy_rate = 0.85  # 근무시간
            elif 18 <= hour <= 20:
                occupancy_rate = 0.4 - 0.15 * (hour - 18)  # 퇴근시간
            else:
                occupancy_rate = 0.1  # 야간
        
        # 전력사용량 계산
        # 기본부하 (조명, 사무기기, 시스템)
        base_load_factor = 0.4 + 0.6 * occupancy_rate  # 최소 40% 유지
        base_load = 18.5 * base_load_factor  # kWh (시간당)
        
        # 냉방부하
        cooling_threshold = 24
        if outdoor_temp > cooling_threshold and occupancy_rate > 0.05:
            cooling_load = 2.8 * (outdoor_temp - cooling_threshold) ** 1.15 * occupancy_rate
        else:
            cooling_load = 0
        
        # 일사량에 의한 추가 냉방부하
        solar_cooling_load = solar_irradiance * 0.002 * occupancy_rate  # 일사 냉방부하
        
        total_power = base_load + cooling_load + solar_cooling_load + np.random.normal(0, 1.5)
        total_power = max(7.5, total_power)  # 최소 전력 상향 (서버, 보안시설)
        
        data.append({
            'datetime': dt,
            'year': dt.year,
            'month': dt.month,
            'day': dt.day,
            'hour': dt.hour,
            'day_of_week': dt.weekday(),
            'is_weekend': is_weekend,
            'is_holiday': is_holiday,
            'outdoor_temp': round(outdoor_temp, 1),
            'solar_irradiance': round(solar_irradiance, 1),
            'occupancy_rate': round(occupancy_rate, 2),
            'power_consumption': round(total_power, 1)
        })
    
    return pd.DataFrame(data)

# 데이터 생성 및 저장
print("호놀룰루 Pacific Business Center 데이터 생성 중...")
df = generate_honolulu_building_data()
df.to_csv('honolulu_building_data.csv', index=False)
print(f"데이터 생성 완료: {len(df)} 시간 데이터")
print(f"기간: {df['datetime'].min()} ~ {df['datetime'].max()}")
print("\n데이터 미리보기:")
print(df.head(10))
print("\n통계 요약:")
print(df[['outdoor_temp', 'solar_irradiance', 'occupancy_rate', 'power_consumption']].describe())
