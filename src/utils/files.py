import json
import os

def load_txt_file(path: str) -> str:
    """Load a text file and return its content."""
    with open(path, 'r', encoding='utf-8') as file:
        return file.read()
    
def load_json_file(path: str) -> dict:
    """Load a JSON file and return its content."""
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)
    
def save_json_file(data: dict, path: str):
    """Save a dictionary to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
