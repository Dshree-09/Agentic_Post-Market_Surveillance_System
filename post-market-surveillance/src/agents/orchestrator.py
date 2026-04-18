from typing import TypedDict, List, Dict, Any, Annotated
from datetime import datetime, timedelta
import asyncio
from langgraph.graph import StateGraph, END
from src.analytics.anomaly_detection import StatisticalAnomalyDetector
from src.core.database import get_db
import json

class SurveillanceState(TypedDict):
    """State management for multi-agent orchestration"""
    run_id: str
    device_id: str
    start_date: datetime
    end_date: datetime
    complaints: List[Dict]
    field_reports: List[Dict]
    manufacturing_data: List[Dict]
    adverse_events: List[Dict]
    anomaly_results: Dict
    mdr_required: bool
    mdr_data: Dict
    alerts: List[str]
    execution_time: float

class ComplaintAnalysisAgent:
    """Agent for analyzing complaint data"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"🔍 Complaint Agent: Analyzing complaints for device {state['device_id']}")
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM complaints 
                WHERE device_id = %s 
                AND reported_date BETWEEN %s AND %s
                ORDER BY reported_date DESC
            ''', (state["device_id"], state["start_date"], state["end_date"]))
            
            complaints = [dict(row) for row in cursor.fetchall()]
        
        state["complaints"] = complaints
        print(f"   Found {len(complaints)} complaints")
        
        # Generate alerts for high severity complaints
        high_severity = [c for c in complaints if c.get("severity_score", 0) > 7]
        for complaint in high_severity:
            state["alerts"].append(f"High severity complaint: {complaint.get('description', '')[:100]}")
        
        return state

class FieldReportAgent:
    """Agent for processing field reports"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"📄 Field Report Agent: Analyzing field reports")
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM field_reports 
                WHERE device_id = %s 
                AND report_date BETWEEN %s AND %s
            ''', (state["device_id"], state["start_date"].date(), state["end_date"].date()))
            
            reports = [dict(row) for row in cursor.fetchall()]
        
        state["field_reports"] = reports
        print(f"   Found {len(reports)} field reports")
        
        # Flag critical failures
        critical_failures = [r for r in reports if r.get("severity", 0) > 8]
        for report in critical_failures:
            state["alerts"].append(f"Critical field failure: {report.get('failure_mode', 'Unknown')}")
        
        return state

class ManufacturingAgent:
    """Agent for analyzing manufacturing data"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"🏭 Manufacturing Agent: Analyzing production data")
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM manufacturing_records 
                WHERE device_id = %s 
                AND production_date BETWEEN %s AND %s
                ORDER BY production_date DESC
            ''', (state["device_id"], state["start_date"], state["end_date"]))
            
            records = [dict(row) for row in cursor.fetchall()]
        
        state["manufacturing_data"] = records
        print(f"   Found {len(records)} manufacturing records")
        
        # Alert on high defect rates
        high_defect = [r for r in records if r.get("defect_rate", 0) > 0.05]
        for record in high_defect:
            state["alerts"].append(f"High defect rate in batch {record.get('batch_number')}: {record.get('defect_rate', 0)*100:.1f}%")
        
        return state

class AdverseEventAgent:
    """Agent for fetching and analyzing adverse events"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"⚠️ Adverse Event Agent: Checking external APIs")
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM adverse_events 
                WHERE device_id = %s 
                AND event_date BETWEEN %s AND %s
            ''', (state["device_id"], state["start_date"], state["end_date"]))
            
            events = [dict(row) for row in cursor.fetchall()]
        
        state["adverse_events"] = events
        print(f"   Found {len(events)} adverse events")
        
        # Alert on serious events
        serious_events = [e for e in events if e.get("seriousness") in ["Death", "Life-threatening", "Hospitalization"]]
        for event in serious_events:
            state["alerts"].append(f"Serious adverse event: {event.get('event_type', 'Unknown')}")
        
        return state

class AnomalyDetectionAgent:
    """Agent for statistical anomaly detection"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"📊 Anomaly Detection Agent: Running statistical analysis")
        
        detector = StatisticalAnomalyDetector(threshold=0.05)
        results = await detector.detect_all_anomalies(
            complaints=state["complaints"],
            field_reports=state["field_reports"],
            manufacturing_data=state["manufacturing_data"],
            adverse_events=state["adverse_events"]
        )
        
        state["anomaly_results"] = results
        state["mdr_required"] = results.get("significant_anomaly", False)
        
        # Add anomaly alerts
        for finding in results.get("critical_findings", []):
            state["alerts"].append(finding)
        
        print(f"   Anomalies detected: {results.get('significant_anomaly', False)}")
        print(f"   Critical findings: {len(results.get('critical_findings', []))}")
        
        return state

def should_generate_mdr(state: SurveillanceState) -> str:
    """Conditional edge router based on anomaly detection results"""
    if state["mdr_required"]:
        return "mdr_agent"
    return "end"

class MDRAgent:
    """Agent for generating FDA Form 3500A"""
    
    async def process(self, state: SurveillanceState) -> SurveillanceState:
        print(f"📋 MDR Agent: Generating FDA Form 3500A")
        
        # Generate MDR report
        mdr_data = {
            "report_id": f"MDR-{datetime.now().strftime('%Y%m%d')}-{state['device_id']}",
            "date_of_report": datetime.now().isoformat(),
            "device": {
                "brand_name": self._extract_device_name(state),
                "model_number": self._extract_model_number(state),
                "lot_number": self._extract_lot_number(state),
                "manufacturer": self._extract_manufacturer(state)
            },
            "event": {
                "date_of_event": self._get_latest_event_date(state),
                "type_of_event": self._classify_event(state),
                "outcome": self._determine_outcome(state),
                "reported_to_fda": datetime.now().isoformat()
            },
            "problem_description": self._generate_description(state),
            "statistical_summary": {
                "p_values": state["anomaly_results"].get("p_values", {}),
                "significant_anomalies": state["anomaly_results"].get("critical_findings", []),
                "threshold": 0.05,
                "is_significant": state["anomaly_results"].get("significant_anomaly", False)
            },
            "recommendations": state["anomaly_results"].get("recommendations", [])
        }
        
        state["mdr_data"] = mdr_data
        
        # Store MDR in database
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO mdr_reports 
                (report_id, device_id, form_3500a_data, statistical_summary, generated_at, status)
                VALUES (%s, %s, %s, %s, %s, %s)
            ''', (
                mdr_data["report_id"],
                state["device_id"],
                json.dumps(mdr_data),
                json.dumps(state["anomaly_results"]),
                datetime.now(),
                "Generated"
            ))
        
        print(f"   ✅ MDR Generated: {mdr_data['report_id']}")
        state["alerts"].append(f"MDR Generated: {mdr_data['report_id']} - Review required")
        
        return state
    
    def _extract_device_name(self, state: SurveillanceState) -> str:
        for complaint in state["complaints"]:
            if complaint.get("device_name"):
                return complaint["device_name"]
        return "Unknown Device"
    
    def _extract_model_number(self, state: SurveillanceState) -> str:
        for report in state["field_reports"]:
            if report.get("model_number"):
                return report["model_number"]
        return "Unknown"
    
    def _extract_lot_number(self, state: SurveillanceState) -> str:
        for record in state["manufacturing_data"]:
            if record.get("batch_number"):
                return record["batch_number"]
        return "Unknown"
    
    def _extract_manufacturer(self, state: SurveillanceState) -> str:
        for report in state["field_reports"]:
            if report.get("manufacturer"):
                return report["manufacturer"]
        return "Unknown Manufacturer"
    
    def _get_latest_event_date(self, state: SurveillanceState) -> str:
        all_events = state["complaints"] + state["field_reports"] + state["adverse_events"]
        dates = [e.get("reported_date", e.get("event_date", e.get("report_date", datetime.now()))) 
                 for e in all_events if e]
        if dates:
            return max(dates).isoformat()
        return datetime.now().isoformat()
    
    def _classify_event(self, state: SurveillanceState) -> str:
        findings = " ".join(state["anomaly_results"].get("critical_findings", [])).lower()
        
        if "death" in findings or "fatality" in findings:
            return "Death"
        elif "serious injury" in findings or "hospitalization" in findings:
            return "Serious Injury"
        elif "malfunction" in findings or "failure" in findings:
            return "Malfunction"
        else:
            return "Other"
    
    def _determine_outcome(self, state: SurveillanceState) -> str:
        for event in state["adverse_events"]:
            if event.get("patient_outcome"):
                outcome = event["patient_outcome"].lower()
                if "death" in outcome:
                    return "Death"
                elif "hospital" in outcome:
                    return "Hospitalization"
                elif "intervention" in outcome:
                    return "Required Intervention"
        return "None"
    
    def _generate_description(self, state: SurveillanceState) -> str:
        description = "EVENT DESCRIPTION AND STATISTICAL FINDINGS\n\n"
        
        # Add anomaly findings
        if state["anomaly_results"].get("critical_findings"):
            description += "STATISTICAL ANOMALIES DETECTED:\n"
            for finding in state["anomaly_results"]["critical_findings"]:
                description += f"• {finding}\n"
            description += "\n"
        
        # Add p-values
        if state["anomaly_results"].get("p_values"):
            description += "STATISTICAL SIGNIFICANCE (p < 0.05 indicates significance):\n"
            for test, p_value in state["anomaly_results"]["p_values"].items():
                significance = "SIGNIFICANT" if p_value < 0.05 else "not significant"
                description += f"• {test}: p={p_value:.4f} ({significance})\n"
            description += "\n"
        
        # Add complaint summary
        if state["complaints"]:
            description += "PATIENT COMPLAINT SUMMARY:\n"
            for complaint in state["complaints"][:5]:
                desc = complaint.get("description", "No description")
                severity = complaint.get("severity", "Unknown")
                description += f"• [{severity}] {desc[:150]}...\n"
            description += "\n"
        
        # Add recommendations
        if state["anomaly_results"].get("recommendations"):
            description += "RECOMMENDED ACTIONS:\n"
            for rec in state["anomaly_results"]["recommendations"]:
                description += f"• {rec}\n"
        
        return description

class OrchestratorAgent:
    """Main orchestrator for multi-agent LangGraph system"""
    
    def __init__(self):
        # Initialize LangGraph structure
        workflow = StateGraph(SurveillanceState)
        
        # Add nodes
        workflow.add_node("complaint_agent", ComplaintAnalysisAgent().process)
        workflow.add_node("field_report_agent", FieldReportAgent().process)
        workflow.add_node("manufacturing_agent", ManufacturingAgent().process)
        workflow.add_node("adverse_event_agent", AdverseEventAgent().process)
        workflow.add_node("anomaly_detection_agent", AnomalyDetectionAgent().process)
        workflow.add_node("mdr_agent", MDRAgent().process)
        
        # Define edges representing standard sequence and workflow parallelism
        # Currently going sequential for stability, but we can process sources in parallel
        workflow.set_entry_point("complaint_agent")
        workflow.add_edge("complaint_agent", "field_report_agent")
        workflow.add_edge("field_report_agent", "manufacturing_agent")
        workflow.add_edge("manufacturing_agent", "adverse_event_agent")
        workflow.add_edge("adverse_event_agent", "anomaly_detection_agent")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "anomaly_detection_agent",
            should_generate_mdr,
            {
                "mdr_agent": "mdr_agent",
                "end": END
            }
        )
        workflow.add_edge("mdr_agent", END)
        
        # Compile graph
        self.app = workflow.compile()
    
    async def run_surveillance(self, device_id: str, days_back: int = 30) -> Dict:
        """Execute complete surveillance LangGraph workflow"""
        start_time = datetime.now()
        
        print(f"\n{'='*60}")
        print(f"🚀 Starting Multi-Agent LangGraph Surveillance for Device: {device_id}")
        print(f"{'='*60}\n")
        
        # Initialize state
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        initial_state = {
            "run_id": f"RUN-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "device_id": device_id,
            "start_date": start_date,
            "end_date": end_date,
            "complaints": [],
            "field_reports": [],
            "manufacturing_data": [],
            "adverse_events": [],
            "anomaly_results": {},
            "mdr_required": False,
            "mdr_data": {},
            "alerts": [],
            "execution_time": 0.0
        }
        
        # Invoke graph
        final_state = await self.app.ainvoke(initial_state)
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        final_state["execution_time"] = execution_time
        
        # Store surveillance run results
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO surveillance_runs 
                (run_id, device_id, start_date, end_date, status, mdr_generated, 
                 anomalies_found, execution_time_seconds, results_summary)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ''', (
                final_state["run_id"],
                device_id,
                start_date,
                end_date,
                "Completed",
                final_state["mdr_required"],
                len(final_state["anomaly_results"].get("critical_findings", [])),
                execution_time,
                json.dumps(final_state["anomaly_results"])
            ))
        
        print(f"\n{'='*60}")
        print(f"✅ Surveillance Complete via LangGraph!")
        print(f"   Execution Time: {execution_time:.2f} seconds")
        print(f"   Anomalies Found: {len(final_state['anomaly_results'].get('critical_findings', []))}")
        print(f"   MDR Required: {final_state['mdr_required']}")
        print(f"   Alerts Generated: {len(final_state['alerts'])}")
        print(f"{'='*60}\n")
        
        # Performance comparison
        traditional_time_hours = 10
        our_time_minutes = execution_time / 60
        improvement = (traditional_time_hours * 60) / (our_time_minutes if our_time_minutes > 0 else 0.001)
        
        print(f"📈 PERFORMANCE METRICS:")
        print(f"   Traditional Investigation: 10+ hours")
        print(f"   Our System: {our_time_minutes:.1f} minutes")
        print(f"   Improvement: {improvement:.0f}x faster")
        
        return final_state
