from typing import List, Dict, Any
from langchain_openai import OpenAIEmbeddings
from src.core.database import get_db
from src.core.config import settings

class VectorRetriever:
    """Custom Retriever for PostgreSQL using pgvector limit queries"""
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY if settings.OPENAI_API_KEY else "dummy_key"
        )
    
    def retrieve_field_reports(self, query: str, device_id: str, limit: int = 5) -> List[Dict]:
        """Perform semantic search on field_reports table using pgvector inner logic."""
        
        try:
            query_embedding = self.embeddings.embed_query(query)
        except Exception:
            # Fallback for unconnected environment
            query_embedding = [0.0] * 1536
            
        with get_db() as conn:
            cursor = conn.cursor()
            
            # Use Cosine Distance '<=>' provided by pgvector
            cursor.execute('''
                SELECT report_number, device_id, raw_text, report_date,
                       1 - (embedding <=> %s::vector) as similarity
                FROM field_reports
                WHERE device_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            ''', (query_embedding, device_id, query_embedding, limit))
            
            results = [dict(row) for row in cursor.fetchall()]
        
        return results
        
    def retrieve_complaints(self, query: str, device_id: str, limit: int = 5) -> List[Dict]:
        """Perform semantic search on complaints table if needed."""
        try:
            query_embedding = self.embeddings.embed_query(query)
        except Exception:
            # Fallback
            query_embedding = [0.0] * 1536
            
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT complaint_id, device_id, description, severity, reported_date,
                       1 - (embedding <=> %s::vector) as similarity
                FROM complaints
                WHERE device_id = %s AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            ''', (query_embedding, device_id, query_embedding, limit))
            
            results = [dict(row) for row in cursor.fetchall()]
        
        return results
