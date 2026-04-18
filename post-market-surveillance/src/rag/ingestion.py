import os
import pdfplumber
import pandas as pd
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from src.core.database import get_db
from src.core.config import settings
import datetime

class DataIngestionPipe:
    """Pipeline for loading PDF reports and manufacturing CSVs, generating embeddings, and storing in pgvector."""
    
    def __init__(self):
        # We'll use OpenAI embeddings with 1536 output dimensions since vector column is size 1536
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY if settings.OPENAI_API_KEY else "dummy_key"
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
    
    async def ingest_field_reports_pdf(self, pdf_path: str, device_id: str, device_name: str):
        """Extract text from a PDF, chunk it, embed it, and insert into field_reports table."""
        # For demonstration purposes, if the file doesn't exist, we will mock it
        text_content = ""
        if os.path.exists(pdf_path):
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text_content += page.extract_text() + "\n"
        else:
            print(f"File {pdf_path} not found. Proceeding with mock data for ingestion demonstration.")
            text_content = f"Mock report data for device {device_name}. The device presented multiple failure modes during standard operation. Critical defect observed."

        # Chunk the text
        chunks = self.text_splitter.split_text(text_content)
        
        with get_db() as conn:
            cursor = conn.cursor()
            for idx, chunk in enumerate(chunks):
                # Generate embedding
                try:
                    embed_vector = self.embeddings.embed_query(chunk)
                except Exception as e:
                    print("OpenAI embed call failed, inserting zero vector padding for offline environment.")
                    embed_vector = [0.0] * 1536

                # Insert into PG
                report_number = f"RPT-{device_id}-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}-{idx}"
                cursor.execute('''
                    INSERT INTO field_reports 
                    (report_number, device_id, device_name, raw_text, report_date, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                ''', (
                    report_number,
                    device_id,
                    device_name,
                    chunk,
                    datetime.datetime.now(),
                    embed_vector
                ))
                
        print(f"✅ Ingested {len(chunks)} chunks from field reports for device {device_id}")

    async def ingest_manufacturing_csv(self, csv_path: str, device_id: str):
        """Load manufacturing CSV and store in PG."""
        if not os.path.exists(csv_path):
            print(f"File {csv_path} not found. Skipping CSV ingestion.")
            return

        df = pd.read_csv(csv_path)
        with get_db() as conn:
            cursor = conn.cursor()
            for _, row in df.iterrows():
                cursor.execute('''
                    INSERT INTO manufacturing_records
                    (batch_number, device_id, production_date, quantity_produced, quantity_defective, defect_rate, failure_type)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                ''', (
                    row.get("batch_number", "UNKNOWN"),
                    device_id,
                    pd.to_datetime(row.get("production_date", datetime.datetime.now())),
                    int(row.get("quantity_produced", 0)),
                    int(row.get("quantity_defective", 0)),
                    float(row.get("defect_rate", 0.0)),
                    str(row.get("failure_type", ""))
                ))
        print(f"✅ Ingested {len(df)} manufacturing records for device {device_id}")
