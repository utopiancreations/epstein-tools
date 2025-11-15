import pandas as pd
from flask import Flask, render_template
import os
import sys

app = Flask(__name__)

DATA_CSV = "analysis_results.csv"

@app.route('/')
def index():
    data = []
    if not os.path.exists(DATA_CSV):
        print(f"Warning: {DATA_CSV} not found. Run 2_analyze_data.py first.", file=sys.stderr)
    else:
        try:
            df = pd.read_csv(DATA_CSV)
            # Convert DataFrame to a list of dictionaries for easier rendering
            data = df.to_dict(orient='records')
        except pd.errors.EmptyDataError:
            print(f"Warning: {DATA_CSV} is empty.", file=sys.stderr)
            data = []
        except Exception as e:
            print(f"Error reading CSV: {e}", file=sys.stderr)
            data = []

    return render_template('index.html', records=data, num_records=len(data))

if __name__ == '__main__':
    print("Flask app starting... Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=True)
