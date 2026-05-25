import os

# Base directory is the project root (parent directory of src)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Directories
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Model and Report Directories
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Constants
CATEGORIES = [
    "cardboard", 
    "e-waste", 
    "glass", 
    "metal", 
    "organic",
    "paper", 
    "plastic", 
    "textile", 
    "trash"
]
IMG_SIZE = 160
MAX_PER_CLASS = 1200
BATCH_SIZE = 32
