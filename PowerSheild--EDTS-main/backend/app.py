# ============================================================
#  PowerShield EDTS — Flask Backend API
#  Electricity Theft Detection System
# ============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import json
import os
import io

app = Flask(__name__)
CORS(app)  # Allow requests from frontend

# ─────────────────────────────────────────
#  LOAD TRAINED MODEL
# ─────────────────────────────────────────
MODEL_DIR = 'model'

def load_model():
    model_path = os.path.join(MODEL_DIR, 'theft_detector.pkl')
    feat_path  = os.path.join(MODEL_DIR, 'feature_cols.pkl')
    meta_path  = os.path.join(MODEL_DIR, 'model_meta.json')

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(feat_path, 'rb') as f:
        feature_cols = pickle.load(f)
    with open(meta_path, 'r') as f:
        meta = json.load(f)

    print("[API] Model loaded successfully.")
    return model, feature_cols, meta

try:
    MODEL, FEATURE_COLS, META = load_model()
except Exception as e:
    print(f"[WARN] Model not loaded: {e}. Run train_model.py first.")
    MODEL, FEATURE_COLS, META = None, [], {}

LABEL_MAP = {0: 'Normal', 1: 'Suspicious', 2: 'Theft'}
THRESHOLDS = {'theft': 0.75, 'suspicious': 0.40}


# ─────────────────────────────────────────
#  FEATURE ENGINEERING (must match train)
# ─────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df['usage_to_avg_ratio'] = df['usage_kwh'] / (df['monthly_avg_kwh'] + 1e-6)
    df['anomaly_score']      = abs(df['usage_kwh'] - df['monthly_avg_kwh']) / (df['usage_variance'] + 1e-6)
    df['high_night_flag']    = (df['night_usage_ratio'] > 0.5).astype(int)
    df['large_gap_flag']     = (df['meter_reading_gap'] > 20).astype(int)
    df['payment_risk']       = df['payment_delay_days'] * df['complaint_count']
    return df


def classify_by_prob(prob_theft, prob_suspicious):
    """Classify consumer based on probability thresholds."""
    if prob_theft >= THRESHOLDS['theft']:
        return 'Theft'
    elif prob_suspicious >= THRESHOLDS['suspicious']:
        return 'Suspicious'
    return 'Normal'


# ─────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'system' : 'PowerShield EDTS',
        'version': '2.4.1',
        'status' : 'running',
        'endpoints': ['/predict', '/upload', '/consumers', '/stats', '/model-info']
    })


# ── Single prediction ──────────────────
@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict theft probability for a single consumer.
    POST body (JSON):
    {
        "consumer_id": "C-1042",
        "usage_kwh": 42,
        "monthly_avg_kwh": 280,
        "usage_variance": 90,
        "night_usage_ratio": 0.72,
        "meter_reading_gap": 25,
        "payment_delay_days": 45,
        "complaint_count": 3,
        "phase": 1
    }
    """
    if MODEL is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 503

    try:
        data = request.get_json()
        consumer_id = data.get('consumer_id', 'Unknown')

        df = pd.DataFrame([data])
        df = engineer_features(df)
        X  = df[FEATURE_COLS]

        probs      = MODEL.predict_proba(X)[0]
        prob_normal     = round(float(probs[0]), 4)
        prob_suspicious = round(float(probs[1]), 4)
        prob_theft      = round(float(probs[2]), 4)
        status          = classify_by_prob(prob_theft, prob_suspicious)

        return jsonify({
            'consumer_id'    : consumer_id,
            'status'         : status,
            'probability'    : {
                'normal'    : prob_normal,
                'suspicious': prob_suspicious,
                'theft'     : prob_theft
            },
            'confidence'     : round(max(probs), 4),
            'thresholds_used': THRESHOLDS
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ── Bulk CSV upload & prediction ───────
@app.route('/upload', methods=['POST'])
def upload():
    """
    Upload a CSV file and run detection on all records.
    Form-data: file = <your_csv_file>
    """
    if MODEL is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded. Use key "file".'}), 400

    file = request.files['file']
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported.'}), 400

    try:
        df = pd.read_csv(io.StringIO(file.read().decode('utf-8')))
        df = engineer_features(df)
        X  = df[FEATURE_COLS]

        probs      = MODEL.predict_proba(X)
        results    = []
        summary    = {'normal': 0, 'suspicious': 0, 'theft': 0}

        for i, row in df.iterrows():
            p_normal     = round(float(probs[i][0]), 4)
            p_suspicious = round(float(probs[i][1]), 4)
            p_theft      = round(float(probs[i][2]), 4)
            status       = classify_by_prob(p_theft, p_suspicious)
            summary[status.lower()] += 1

            results.append({
                'consumer_id'   : row.get('consumer_id', f'C-{i}'),
                'usage_kwh'     : row.get('usage_kwh'),
                'status'        : status,
                'prob_theft'    : p_theft,
                'prob_suspicious': p_suspicious,
                'prob_normal'   : p_normal,
            })

        return jsonify({
            'total_processed': len(results),
            'summary'        : summary,
            'results'        : results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ── Get all consumers (mock DB) ────────
@app.route('/consumers', methods=['GET'])
def get_consumers():
    """Return paginated consumer list with optional filters."""
    status_filter = request.args.get('status', 'all').lower()
    page          = int(request.args.get('page', 1))
    per_page      = int(request.args.get('per_page', 10))

    # Mock consumer data — replace with real DB query
    consumers = [
        {'id':'#C-1042','name':'Ravi Sharma',   'area':'Pimpri',    'usage':42,  'meter':'MTR-4821','status':'Theft'},
        {'id':'#C-0881','name':'Priya Mehta',   'area':'Chinchwad', 'usage':68,  'meter':'MTR-2244','status':'Suspicious'},
        {'id':'#C-0334','name':'Sanjay Patil',  'area':'Akurdi',    'usage':285, 'meter':'MTR-0091','status':'Normal'},
        {'id':'#C-1105','name':'Neha Kulkarni', 'area':'Nigdi',     'usage':31,  'meter':'MTR-5530','status':'Theft'},
        {'id':'#C-0772','name':'Arun Desai',    'area':'Wakad',     'usage':410, 'meter':'MTR-1173','status':'Normal'},
        {'id':'#C-0955','name':'Kavita Joshi',  'area':'Bhosari',   'usage':95,  'meter':'MTR-3387','status':'Suspicious'},
        {'id':'#C-0210','name':'Mohan Thakur',  'area':'Pimpri',    'usage':320, 'meter':'MTR-0672','status':'Normal'},
        {'id':'#C-1188','name':'Sunita Rane',   'area':'Chinchwad', 'usage':18,  'meter':'MTR-6614','status':'Theft'},
    ]

    if status_filter != 'all':
        consumers = [c for c in consumers if c['status'].lower() == status_filter]

    total  = len(consumers)
    start  = (page - 1) * per_page
    end    = start + per_page

    return jsonify({
        'total'    : total,
        'page'     : page,
        'per_page' : per_page,
        'consumers': consumers[start:end]
    })


# ── Dashboard stats ────────────────────
@app.route('/stats', methods=['GET'])
def get_stats():
    """Return dashboard summary statistics."""
    return jsonify({
        'total_consumers': 1248,
        'normal'         : 1123,
        'suspicious'     : 80,
        'theft'          : 45,
        'revenue_loss'   : 214000,
        'cases_resolved' : 28,
        'monthly_consumption_kwh': [310,285,340,295,388,412,367,445,398,422,381,458],
        'months'         : ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    })


# ── Model info ─────────────────────────
@app.route('/model-info', methods=['GET'])
def model_info():
    """Return model metadata and performance metrics."""
    if not META:
        return jsonify({'error': 'Model metadata not found.'}), 404
    return jsonify(META)


# ─────────────────────────────────────────
#  RUN SERVER
# ─────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  PowerShield EDTS — Flask API Server")
    print("  Running on http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=8080)
app.run(debug=True, host='0.0.0.0', port=8080)
app.run(debug=True, host='0.0.0.0', port=8080)

