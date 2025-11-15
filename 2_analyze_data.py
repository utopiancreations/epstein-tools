import os
import glob
import json
import pandas as pd
from ctransformers import AutoModelForCausalLM
from tqdm import tqdm
import csv

# Configuration
PROCESSED_DIR = "processed_text"
MODEL_PATH = "./models/model.gguf"
OUTPUT_CSV = "analysis_results.csv"
CHUNK_SIZE_WORDS = 1500  # Number of words per chunk
CHUNK_OVERLAP_WORDS = 200 # Number of words to overlap

# This is the most important part.
# It forces the model to reply *only* in JSON format.
SYSTEM_PROMPT = """[INST] You are an expert data analyst. I will give you a block of text. Your task is to carefully read the text and extract any statements that are accusations, allegations, or implications of wrongdoing. For each, identify the person or entity being accused and a summary of the accusation.

Respond *only* with a valid JSON list. Each item in the list should be an object with two keys: "person" and "accusation".

If no accusations are found in the text, return an empty list []. Do not write any explanation, just the JSON.
[/INST]
"""

def chunk_text(text, word_count=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    """Splits text into overlapping chunks based on word count."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + word_count
        chunks.append(" ".join(words[start:end]))
        start += (word_count - overlap)
    return chunks

def load_model():
    """Loads the quantized GGUF model."""
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Please follow the README.md instructions to download the model.")
        return None

    print(f"Loading model from {MODEL_PATH}...")
    # Set n_gpu_layers=50 to offload most of the model to GPU if available.
    # Set to 0 if you want to run on CPU only.
    try:
        llm = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            model_type="mistral",
            context_length=4096,  # Set to your model's context window
            n_gpu_layers=50,      # Adjust this value based on your VRAM
            temperature=0.0       # We want deterministic output
        )
        print("Model loaded successfully.")
        return llm
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Ensure 'ctransformers' is installed correctly (e.g., with CUDA support if you have an NVIDIA GPU).")
        return None

def analyze_chunk(llm, text_chunk):
    """Runs a single chunk of text through the AI model."""
    full_prompt = f"{SYSTEM_PROMPT}\n{text_chunk}"

    try:
        response = llm(full_prompt, max_new_tokens=1024)

        # Clean the response. GGUF models sometimes add extra text.
        # We find the first '[' and the last ']'
        json_start = response.find('[')
        json_end = response.rfind(']')

        if json_start == -1 or json_end == -1:
            return [] # No valid JSON found

        json_str = response[json_start:json_end+1]

        # Parse the JSON string
        results = json.loads(json_str)

        # Ensure it's a list of dictionaries
        if isinstance(results, list):
            return results
        else:
            return []

    except json.JSONDecodeError:
        # print(f"Warning: Model produced malformed JSON. Skipping chunk.")
        return []
    except Exception as e:
        print(f"Warning: Error during model inference: {e}")
        return []

def main():
    llm = load_model()
    if llm is None:
        return

    text_files = glob.glob(os.path.join(PROCESSED_DIR, "*.txt"))
    if not text_files:
        print(f"No .txt files found in {PROCESSED_DIR}. Did you run 1_preprocess.py?")
        return

    all_results = []

    print(f"Analyzing {len(text_files)} text files...")

    # Use tqdm for a progress bar
    for file_path in tqdm(text_files, desc="Analyzing Files"):
        filename = os.path.basename(file_path)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception as e:
            print(f"Could not read {filename}: {e}")
            continue

        if not text.strip():
            continue

        chunks = chunk_text(text)

        for chunk in chunks:
            if not chunk.strip():
                continue

            chunk_results = analyze_chunk(llm, chunk)

            # Add file and source text to each result
            for item in chunk_results:
                if isinstance(item, dict) and 'person' in item and 'accusation' in item:
                    item['source_file'] = filename
                    item['source_text'] = chunk[:500] + "..." # Truncate for CSV
                    all_results.append(item)

    print(f"Analysis complete. Found {len(all_results)} potential accusations.")

    # Convert to DataFrame and save as CSV
    if all_results:
        df = pd.DataFrame(all_results)
        df = df[['person', 'accusation', 'source_file', 'source_text']] # Reorder columns
        df.to_csv(OUTPUT_CSV, index=False, quoting=csv.QUOTE_ALL)
        print(f"Results saved to {OUTPUT_CSV}")
    else:
        print("No results found. The output CSV was not created.")

if __name__ == "__main__":
    main()
