import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Model Configuration
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4-turbo-preview"
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/pmsdb")    
    # Statistical Thresholds
    ANOMALY_THRESHOLD: float = 0.05
    SEVERITY_THRESHOLD_HIGH: float = 7.0
    SEVERITY_THRESHOLD_CRITICAL: float = 9.0
    
    # API Endpoints
    FDA_OPENFDA_API: str = "https://api.fda.gov/device/event.json"
    MAUDE_API: str = "https://api.fda.gov/device/recall.json"
    
    # Application Settings
    MAX_COMPLAINTS_PER_DEVICE: int = 1000
    DAYS_BACK_DEFAULT: int = 30
    AUTO_MDR_GENERATION: bool = True
    
    # Alert Configuration
    SLACK_WEBHOOK_URL: Optional[str] = None
    EMAIL_ALERTS_ENABLED: bool = False
    SMTP_SERVER: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    ALERT_EMAIL: Optional[str] = None
    
    # File Paths
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    LOGS_DIR: Path = BASE_DIR / "logs"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()

# Create necessary directories
settings.DATA_DIR.mkdir(exist_ok=True)
settings.REPORTS_DIR.mkdir(exist_ok=True)
settings.LOGS_DIR.mkdir(exist_ok=True)
(settings.DATA_DIR / "db").mkdir(exist_ok=True)

print(f"✅ Configuration loaded successfully!")
print(f"   Database: {settings.DATABASE_URL}")
print(f"   Data Directory: {settings.DATA_DIR}")
