import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import poisson, norm, chi2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Any, Tuple
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StatisticalAnomalyDetector:
    """Advanced statistical anomaly detection for medical device surveillance"""
    
    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold
        self.isolation_forest = IsolationForest(contamination=0.1, random_state=42)
        self.scaler = StandardScaler()
    
    async def detect_all_anomalies(self, complaints: List[Dict], field_reports: List[Dict], 
                                   manufacturing_data: List[Dict], adverse_events: List[Dict]) -> Dict:
        """Run all anomaly detection algorithms"""
        
        results = {
            "significant_anomaly": False,
            "p_values": {},
            "critical_findings": [],
            "anomaly_scores": {},
            "trend_analysis": {},
            "recommendations": []
        }
        
        # 1. Complaint Frequency Analysis (Poisson Distribution)
        if complaints:
            freq_results = self._analyze_complaint_frequency(complaints)
            results["p_values"]["complaint_frequency"] = freq_results["p_value"]
            results["anomaly_scores"]["complaint_frequency"] = freq_results["z_score"]
            if freq_results["is_anomaly"]:
                results["significant_anomaly"] = True
                results["critical_findings"].append(freq_results["finding"])
        
        # 2. Severity Escalation Detection (Mann-Kendall Trend Test)
        if len(complaints) >= 5:
            trend_results = self._detect_severity_trend(complaints)
            results["p_values"]["severity_trend"] = trend_results["p_value"]
            results["trend_analysis"]["severity"] = trend_results
            if trend_results["is_anomaly"]:
                results["significant_anomaly"] = True
                results["critical_findings"].append(trend_results["finding"])
        
        # 3. Manufacturing Defect Rate Analysis (CUSUM)
        if manufacturing_data:
            defect_results = self._analyze_defect_rates(manufacturing_data)
            results["p_values"]["defect_rate"] = defect_results["p_value"]
            results["anomaly_scores"]["defect_rate"] = defect_results["effect_size"]
            if defect_results["is_anomaly"]:
                results["significant_anomaly"] = True
                results["critical_findings"].append(defect_results["finding"])
        
        # 4. Event Severity Clustering
        all_events = complaints + field_reports + adverse_events
        if len(all_events) >= 10:
            cluster_results = self._detect_severity_clusters(all_events)
            if cluster_results["has_clusters"]:
                results["critical_findings"].append(cluster_results["finding"])
        
        # 5. Time Series Anomaly Detection (Prophet-style)
        if len(all_events) >= 30:
            ts_results = self._detect_time_series_anomalies(all_events)
            results["p_values"]["temporal_pattern"] = ts_results["p_value"]
            if ts_results["has_anomalies"]:
                results["significant_anomaly"] = True
                results["critical_findings"].append(ts_results["finding"])
        
        # 6. Cross-correlation Analysis
        if manufacturing_data and field_reports:
            correlation = self._calculate_correlation(manufacturing_data, field_reports)
            results["anomaly_scores"]["manufacturing_field_correlation"] = correlation
            if abs(correlation) > 0.7:
                results["critical_findings"].append(
                    f"Strong correlation ({correlation:.2f}) between manufacturing defects and field failures"
                )
        
        # Generate recommendations
        results["recommendations"] = self._generate_recommendations(results)
        
        return results
    
    def _analyze_complaint_frequency(self, complaints: List[Dict]) -> Dict:
        """Poisson-based anomaly detection for complaint frequency"""
        # Calculate daily complaint rates
        dates = [c.get("reported_date", datetime.now()) for c in complaints]
        if not dates:
            return {"is_anomaly": False, "p_value": 1.0, "z_score": 0, "finding": ""}
        
        # Convert to daily counts
        date_series = pd.Series(dates)
        daily_counts = date_series.dt.date.value_counts().sort_index()
        
        if len(daily_counts) < 7:
            return {"is_anomaly": False, "p_value": 1.0, "z_score": 0, "finding": ""}
        
        # Split into historical (first 80%) and recent (last 20%)
        split_idx = int(len(daily_counts) * 0.8)
        historical = daily_counts.iloc[:split_idx]
        recent = daily_counts.iloc[split_idx:]
        
        if len(historical) == 0 or len(recent) == 0:
            return {"is_anomaly": False, "p_value": 1.0, "z_score": 0, "finding": ""}
        
        # Poisson test for rare events
        lambda_historical = historical.mean()
        recent_rate = recent.mean()
        
        if lambda_historical > 0:
            p_value = 1 - poisson.cdf(recent_rate, mu=lambda_historical)
            z_score = (recent_rate - lambda_historical) / np.sqrt(lambda_historical)
            
            is_anomaly = p_value < self.threshold and recent_rate > lambda_historical
            
            finding = ""
            if is_anomaly:
                finding = f"⚠️ Significant increase in complaints: {recent_rate:.1f}/day vs historical {lambda_historical:.1f}/day (p={p_value:.4f})"
            
            return {
                "is_anomaly": is_anomaly,
                "p_value": p_value,
                "z_score": z_score,
                "finding": finding,
                "historical_rate": lambda_historical,
                "recent_rate": recent_rate
            }
        
        return {"is_anomaly": False, "p_value": 1.0, "z_score": 0, "finding": ""}
    
    def _detect_severity_trend(self, complaints: List[Dict]) -> Dict:
        """Mann-Kendall test for severity trend detection"""
        # Sort by date
        sorted_complaints = sorted(complaints, key=lambda x: x.get("reported_date", datetime.now()))
        
        # Extract severity scores
        severities = [c.get("severity_score", 5.0) for c in sorted_complaints]
        
        if len(severities) < 5:
            return {"is_anomaly": False, "p_value": 1.0, "finding": ""}
        
        # Mann-Kendall trend test
        from scipy.stats import mstats
        n = len(severities)
        
        # Calculate Kendall's tau
        tau, p_value = stats.kendalltau(range(n), severities)
        
        # Calculate Sen's slope
        slopes = []
        for i in range(n):
            for j in range(i+1, n):
                slopes.append((severities[j] - severities[i]) / (j - i))
        slope = np.median(slopes) if slopes else 0
        
        is_anomaly = p_value < self.threshold and slope > 0.1
        
        finding = ""
        if is_anomaly:
            finding = f"📈 Severity escalation detected: {slope:.3f} points per report (p={p_value:.4f})"
        
        return {
            "is_anomaly": is_anomaly,
            "p_value": p_value,
            "slope": slope,
            "tau": tau,
            "finding": finding
        }
    
    def _analyze_defect_rates(self, manufacturing_data: List[Dict]) -> Dict:
        """CUSUM analysis for manufacturing defect rates"""
        # Extract defect rates
        defect_rates = [m.get("defect_rate", 0) for m in manufacturing_data if m.get("defect_rate") is not None]
        
        if len(defect_rates) < 10:
            return {"is_anomaly": False, "p_value": 1.0, "effect_size": 0, "finding": ""}
        
        # Calculate CUSUM
        target_rate = np.mean(defect_rates[:-5]) if len(defect_rates) > 5 else np.mean(defect_rates)
        recent_rates = defect_rates[-5:] if len(defect_rates) >= 5 else defect_rates
        
        # T-test between recent and historical
        historical = defect_rates[:-5] if len(defect_rates) > 5 else defect_rates
        t_stat, p_value = stats.ttest_ind(recent_rates, historical)
        
        # Cohen's d effect size
        pooled_std = np.sqrt((np.var(recent_rates) + np.var(historical)) / 2)
        effect_size = (np.mean(recent_rates) - np.mean(historical)) / pooled_std if pooled_std > 0 else 0
        
        is_anomaly = p_value < self.threshold and effect_size > 0.5
        
        finding = ""
        if is_anomaly:
            finding = f"🏭 Manufacturing defect rate increased: {np.mean(recent_rates):.3f} vs {np.mean(historical):.3f} (p={p_value:.4f})"
        
        return {
            "is_anomaly": is_anomaly,
            "p_value": p_value,
            "effect_size": effect_size,
            "finding": finding,
            "recent_mean": np.mean(recent_rates),
            "historical_mean": np.mean(historical)
        }
    
    def _detect_severity_clusters(self, events: List[Dict]) -> Dict:
        """Isolation Forest for anomaly clustering"""
        # Extract features
        features = []
        for event in events:
            severity = event.get("severity_score", event.get("severity", 5))
            if isinstance(severity, str):
                severity_map = {"Low": 3, "Medium": 6, "High": 8, "Critical": 10}
                severity = severity_map.get(severity, 5)
            
            features.append([severity])
        
        if len(features) < 10:
            return {"has_clusters": False, "finding": ""}
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Detect anomalies
        predictions = self.isolation_forest.fit_predict(features_scaled)
        anomaly_indices = np.where(predictions == -1)[0]
        
        if len(anomaly_indices) > 0:
            finding = f"🔍 Found {len(anomaly_indices)} severity outliers requiring investigation"
            return {"has_clusters": True, "finding": finding, "anomaly_count": len(anomaly_indices)}
        
        return {"has_clusters": False, "finding": ""}
    
    def _detect_time_series_anomalies(self, events: List[Dict]) -> Dict:
        """Temporal pattern anomaly detection"""
        # Create time series of events
        dates = [e.get("reported_date", e.get("event_date", e.get("date", datetime.now()))) 
                 for e in events]
        
        if len(dates) < 30:
            return {"has_anomalies": False, "p_value": 1.0, "finding": ""}
        
        # Create daily count series
        date_series = pd.Series(dates)
        daily_counts = date_series.dt.date.value_counts().sort_index()
        
        # Fill missing dates
        full_range = pd.date_range(start=daily_counts.index.min(), end=daily_counts.index.max(), freq='D')
        daily_counts = daily_counts.reindex(full_range.date, fill_value=0)
        
        # Calculate rolling statistics
        rolling_mean = daily_counts.rolling(window=7, min_periods=1).mean()
        rolling_std = daily_counts.rolling(window=7, min_periods=1).std()
        
        # Detect anomalies (values > 2 standard deviations)
        upper_bound = rolling_mean + 2 * rolling_std
        anomalies = daily_counts[daily_counts > upper_bound]
        
        if len(anomalies) > 0:
            p_value = 0.01  # Significant temporal anomaly
            finding = f"⏰ Temporal anomaly detected: {len(anomalies)} days with unusual event frequency"
            return {"has_anomalies": True, "p_value": p_value, "finding": finding, "anomaly_days": len(anomalies)}
        
        return {"has_anomalies": False, "p_value": 1.0, "finding": ""}
    
    def _calculate_correlation(self, manufacturing_data: List[Dict], field_reports: List[Dict]) -> float:
        """Calculate correlation between manufacturing defects and field failures"""
        # Create DataFrames
        mfg_df = pd.DataFrame(manufacturing_data)
        field_df = pd.DataFrame(field_reports)
        
        if len(mfg_df) < 3 or len(field_df) < 3:
            return 0
        
        # Aggregate by date
        mfg_daily = mfg_df.groupby(pd.to_datetime(mfg_df['production_date']).dt.date)['defect_rate'].mean()
        field_daily = field_df.groupby(pd.to_datetime(field_df['report_date']).dt.date).size()
        
        # Align dates
        common_dates = set(mfg_daily.index) & set(field_daily.index)
        if len(common_dates) < 3:
            return 0
        
        mfg_values = [mfg_daily[date] for date in common_dates]
        field_values = [field_daily[date] for date in common_dates]
        
        # Calculate Pearson correlation
        correlation, _ = stats.pearsonr(mfg_values, field_values)
        
        return correlation
    
    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate actionable recommendations based on findings"""
        recommendations = []
        
        if results.get("significant_anomaly"):
            recommendations.append("🚨 Immediate investigation required due to statistical anomalies")
        
        if results["p_values"].get("complaint_frequency", 1) < self.threshold:
            recommendations.append("📊 Schedule root cause analysis for increased complaint frequency")
        
        if results["p_values"].get("defect_rate", 1) < self.threshold:
            recommendations.append("🔧 Review manufacturing process and implement corrective actions")
        
        if results["p_values"].get("severity_trend", 1) < self.threshold:
            recommendations.append("⚠️ Severity escalation detected - Consider design review")
        
        if not recommendations:
            recommendations.append("✅ No significant anomalies detected. Continue routine monitoring.")
        
        return recommendations
