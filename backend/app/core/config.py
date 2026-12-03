from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RadiaSense"
    secret_key: str = "change-this-secret-key-for-production"
    algorithm: str = "HS256"
    access_token_minutes: int = 480
    database_url: str = "sqlite:///./radiasense.db"
    upload_dir: str = "./uploads"
    report_dir: str = "./reports"
    model_dir: str = "./ai_models"
    training_dataset_dir: str = "./datasets"
    training_output_dir: str = "./outputs"
    training_temp_dir: str = "./temp"
    training_epochs: int = 1
    training_batch_size: int = 4
    demo_mode: bool = True
    max_upload_bytes: int = 100 * 1024 * 1024

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
for directory in (
    settings.upload_dir,
    settings.report_dir,
    settings.model_dir,
    settings.training_dataset_dir,
    settings.training_output_dir,
    settings.training_temp_dir,
):
    Path(directory).mkdir(parents=True, exist_ok=True)
