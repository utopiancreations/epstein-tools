import os
import pytesseract
from PIL import Image, ImageSequence
import pdf2image
import csv
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

SOURCE_DIR = "SOURCE_FILES"
OUTPUT_DIR = "processed_text"

# A set of file extensions to skip entirely
SKIP_EXTENSIONS = {'.dat', '.opt', '.db', '.DS_Store'}
# A set of extensions to treat as plain text
TEXT_EXTENSIONS = {'.txt', '.csv', '.md', '.json', '.xml', '.html'}
# A set of extensions for image OCR
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
# A set of extensions for PDF OCR
PDF_EXTENSIONS = {'.pdf'}

def get_safe_filename(full_path, source_base_dir):
    """
    Creates a unique, flat, safe filename from a full path.
    Example: SOURCE_FILES/epstein/file.jpg -> epstein-file.txt
    """
    # Get the relative path from the source directory
    relative_path = os.path.relpath(full_path, source_base_dir)

    # Replace directory separators with a dash
    safe_name = relative_path.replace(os.sep, '-')

    # Remove original extension and add .txt
    base_name, _ = os.path.splitext(safe_name)
    return base_name + ".txt"

def process_text_file(file_path):
    """Reads text from .txt, .csv, etc. and returns it."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        return f"[Error reading text file {file_path}: {e}]"

def process_image_file(file_path):
    """Performs OCR on a single image file."""
    try:
        with Image.open(file_path) as img:
            return pytesseract.image_to_string(img)
    except Exception as e:
        return f"[Error processing image {file_path}: {e}]"

def process_pdf_file(file_path):
    """Performs OCR on all pages of a PDF file."""
    try:
        images = pdf2image.convert_from_path(file_path)
        full_text = []
        for img in images:
            full_text.append(pytesseract.image_to_string(img))
        return "\n\n--- PAGE BREAK ---\n\n".join(full_text)
    except Exception as e:
        return f"[Error processing PDF {file_path}: {e}]"

def process_file_task(file_tuple):
    """A single task for the process pool to execute."""
    file_path, ext = file_tuple

    # 1. Generate the safe output filename
    output_filename = get_safe_filename(file_path, SOURCE_DIR)
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # 2. Check if this file has already been processed
    if os.path.exists(output_path):
        return (file_path, "SKIPPED (Already exists)")

    # 3. Process based on extension
    content = None
    status = "PROCESSED"

    try:
        if ext in TEXT_EXTENSIONS:
            content = process_text_file(file_path)
        elif ext in IMAGE_EXTENSIONS:
            content = process_image_file(file_path)
        elif ext in PDF_EXTENSIONS:
            content = process_pdf_file(file_path)
        else:
            status = f"SKIPPED (Unsupported type: {ext})"

        # 4. Write content to the output file
        if content:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(content)

    except Exception as e:
        status = f"ERROR ({e})"
        # Write error to file for debugging
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"[Error processing {file_path}: {e}]")
        except:
            pass # Failed to even write error file

    return (file_path, status)

def main():
    if not os.path.exists(SOURCE_DIR):
        os.makedirs(SOURCE_DIR)
        print(f"Created {SOURCE_DIR}. Please add your files and folders there.")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    tasks = []
    print(f"Scanning {SOURCE_DIR} for files...")
    for root, _, files in os.walk(SOURCE_DIR):
        for file in files:
            file_path = os.path.join(root, file)
            _, ext = os.path.splitext(file)

            if ext.lower() in SKIP_EXTENSIONS:
                continue

            tasks.append((file_path, ext.lower()))

    print(f"Found {len(tasks)} files to process.")

    # Use ProcessPoolExecutor for parallel processing
    # Adjust max_workers as needed for your system
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        # Wrap futures in tqdm for a progress bar
        futures = {executor.submit(process_file_task, task): task for task in tasks}

        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing Files"):
            file_path, status = future.result()
            if "ERROR" in status:
                 print(f"[{status}] {file_path}") # Only print errors to keep log clean

    print("Pre-processing complete.")

if __name__ == "__main__":
    # Add this for Windows/macOS multiprocessing compatibility
    import multiprocessing
    multiprocessing.freeze_support()
    main()
