# Local Epstein Files Analysis Tool

This project is a local, private web application to process, analyze, and search the Epstein files. It uses OCR to read images and PDFs, and a local quantized LLM to extract accusations.

## How to Run

1.  **Install Dependencies:**
    * Make sure you have the [Tesseract OCR engine](https://tesseract-ocr.github.io/tessdoc/Installation.html) installed and available in your system's PATH.
    * Install the Python libraries:
        ```bash
        pip install -r requirements.txt
        ```

2.  **Download AI Model:**
    * Create a directory named `models`.
    * Download the `mistral-7b-instruct-v0.2.Q4_K_M.gguf` model from [TheBloke/Mistral-7B-Instruct-v0.2-GGUF](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF).
    * Place the downloaded file into the `models` directory and rename it to `model.gguf`.

3.  **Add Source Files:**
    * Create a directory named `SOURCE_FILES`.
    * Place all your raw document folders (e.g., the `epstein/`, `utopiancreations/`, etc.) inside this `SOURCE_FILES` directory.

4.  **Run the Pipeline:**
    * **Step 1 (Pre-processing):** This script reads everything in `SOURCE_FILES`, performs OCR, and saves clean text to `processed_text`.
        ```bash
        python 1_preprocess.py
        ```
    * **Step 2 (Analysis):** This script runs the AI model over all text files. This will take a long time.
        ```bash
        python 2_analyze_data.py
        ```
    * **Step 3 (Run Web App):** This starts the local web server.
        ```bash
        python 3_app.py
        ```

5.  **View Your Data:**
    * Open a web browser and go to `http://127.0.0.1:5000`.
