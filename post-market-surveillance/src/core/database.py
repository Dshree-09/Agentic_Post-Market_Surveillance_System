import psycopg2
import psycopg2.extras
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from contextlib import contextmanager
from src.core.config import settings

@contextmanager
def get_db():
    """PostgreSQL Database connection context manager"""
    conn = psycopg2.connect(settings.DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def init_database():
    """Initialize all database tables with pgvector"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Install pgvector
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        # Complaints Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS complaints (
                id SERIAL PRIMARY KEY,
                complaint_id TEXT UNIQUE,
                device_id TEXT NOT NULL,
                device_name TEXT,
                description TEXT,
                severity TEXT,
                severity_score REAL,
                reported_date TIMESTAMP,
                patient_age INTEGER,
                patient_gender TEXT,
                outcome TEXT,
                facility_name TEXT,
                reporter_type TEXT,
                product_code TEXT,
                lot_number TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                embedding vector(1536)
            )
        ''')
        
        # Field Reports Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS field_reports (
                id SERIAL PRIMARY KEY,
                report_number TEXT UNIQUE,
                device_id TEXT,
                device_name TEXT,
                model_number TEXT,
                lot_number TEXT,
                failure_mode TEXT,
                failure_description TEXT,
                patient_outcome TEXT,
                investigation_findings TEXT,
                corrective_action TEXT,
                report_date DATE,
                manufacturer TEXT,
                severity INTEGER,
                raw_text TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                embedding vector(1536)
            )
        ''')
        
        # Manufacturing Records Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS manufacturing_records (
                id SERIAL PRIMARY KEY,
                batch_number TEXT NOT NULL,
                device_id TEXT NOT NULL,
                device_name TEXT,
                production_date TIMESTAMP,
                quantity_produced INTEGER,
                quantity_defective INTEGER,
                defect_rate REAL,
                failure_type TEXT,
                test_results TEXT,
                operator_id TEXT,
                shift TEXT,
                machine_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Adverse Events Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS adverse_events (
                id SERIAL PRIMARY KEY,
                event_id TEXT UNIQUE,
                device_id TEXT,
                device_name TEXT,
                event_type TEXT,
                patient_problem TEXT,
                device_problem TEXT,
                outcome TEXT,
                event_date TIMESTAMP,
                report_date TIMESTAMP,
                manufacturer TEXT,
                seriousness TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # MDR Reports Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS mdr_reports (
                id SERIAL PRIMARY KEY,
                report_id TEXT UNIQUE,
                event_id TEXT,
                device_id TEXT,
                form_3500a_data TEXT,
                statistical_summary TEXT,
                generated_at TIMESTAMP,
                status TEXT,
                submitted_at TIMESTAMP,
                fda_acknowledgment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Anomaly Detection Results
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS anomaly_results (
                id SERIAL PRIMARY KEY,
                device_id TEXT NOT NULL,
                analysis_date TIMESTAMP,
                anomaly_type TEXT,
                p_value REAL,
                severity REAL,
                is_significant BOOLEAN,
                details TEXT,
                data_points TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Surveillance Runs
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS surveillance_runs (
                id SERIAL PRIMARY KEY,
                run_id TEXT UNIQUE,
                device_id TEXT NOT NULL,
                start_date TIMESTAMP,
                end_date TIMESTAMP,
                status TEXT,
                mdr_generated BOOLEAN,
                anomalies_found INTEGER,
                execution_time_seconds REAL,
                results_summary TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes for performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_complaints_device ON complaints(device_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_complaints_date ON complaints(reported_date)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_field_reports_device ON field_reports(device_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_manufacturing_device ON manufacturing_records(device_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_device ON adverse_events(device_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_anomaly_device ON anomaly_results(device_id)')
        
        print("✅ PostgreSQL Database initialized successfully!")

def insert_sample_data():
    """Insert sample data for testing"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Sample complaints
        sample_complaints = [
            ("C001", "MD-1000", "Infusion Pump", "Device stopped working during infusion", "High", 8.5, datetime.now(), "Patient complained of burning sensation", "Hospital A", "Healthcare Professional"),
            ("C002", "MD-1000", "Infusion Pump", "Alarm malfunction, continued infusion", "Critical", 9.2, datetime.now(), "Patient received incorrect dosage", "Hospital B", "Biomedical Engineer"),
            ("C003", "MD-2000", "Ventilator", "Battery failed during use", "High", 8.0, datetime.now(), "Device switched to backup power", "Clinic C", "Respiratory Therapist"),
            ("C004", "MD-2000", "Ventilator", "Alarm system failed", "Medium", 6.5, datetime.now(), "No audible alarm when patient disconnected", "Hospital D", "Nurse"),
        ]
        
        for comp in sample_complaints:
            cursor.execute('''
                INSERT INTO complaints 
                (complaint_id, device_id, device_name, description, severity, severity_score, reported_date, facility_name, reporter_type)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (complaint_id) DO NOTHING
            ''', comp)
        
        # Sample manufacturing records
        sample_manufacturing = [
            ("BATCH001", "MD-1000", "Infusion Pump", datetime.now(), 1000, 15, 0.015, "Motor Failure", "Operator A", "Day", "M-001"),
            ("BATCH002", "MD-1000", "Infusion Pump", datetime.now(), 1000, 22, 0.022, "Display Issue", "Operator B", "Night", "M-002"),
            ("BATCH003", "MD-2000", "Ventilator", datetime.now(), 500, 8, 0.016, "Battery Issue", "Operator A", "Day", "M-003"),
        ]
        
        for mfg in sample_manufacturing:
            cursor.execute('''
                INSERT INTO manufacturing_records 
                (batch_number, device_id, device_name, production_date, quantity_produced, quantity_defective, defect_rate, failure_type, operator_id, shift, machine_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ''', mfg)
        
        print("✅ Sample data inserted successfully!")

if __name__ == "__main__":
    init_database()
    insert_sample_data()
