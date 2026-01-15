import numpy as np
from flask import Flask, render_template, request
from joblib import load
import os
import re

# Jika model CNN Anda dibuat dengan TensorFlow/Keras, aktifkan import ini:
from tensorflow.keras.models import load_model as keras_load_model

app = Flask(__name__)
# Mengambil lokasi absolut dari folder tempat file app.py berada
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Menggabungkan lokasi file dengan folder models
# Ini akan menghasilkan path absolut yang benar secara otomatis
MODEL_DIR = os.path.join(BASE_DIR, 'models')

PATHS = {
    'nb': os.path.join(MODEL_DIR, 'naive_bayes.pkl'),
    'dt': os.path.join(MODEL_DIR, 'decision_tree.pkl'),
    'rf': os.path.join(MODEL_DIR, 'random_forest.pkl'),
    'cnn': os.path.join(MODEL_DIR, 'CNN_1D.pkl'),
    'metrics_nb': os.path.join(MODEL_DIR, 'metrics_nb.pkl'),
    'metrics_dt': os.path.join(MODEL_DIR, 'metrics_dt.pkl'),
    'metrics_rf': os.path.join(MODEL_DIR, 'metrics_rf.pkl'),
    'metrics_cnn': os.path.join(MODEL_DIR, 'metrics_cnn.pkl'),
    'tokenizer': os.path.join(MODEL_DIR, 'tokenizer.pkl')
}
VIZ_IMAGE_NB = 'naive_bayes.png'
VIZ_IMAGE_DT = 'decision_tree.png'

loaded_models = {}

def load_models():
    # 1. Load Wine Models (Naive Bayes, Decision Tree, Random Forest)
    for key in ['nb', 'dt', 'rf']:
        path = PATHS[key]
        if os.path.exists(path):
            loaded_models[key] = load(path)
            print(f"Model {key} berhasil dimuat.")
        else:
            loaded_models[key] = None
            print(f"Peringatan: File {path} tidak ditemukan.")

    # 2. Load CNN Model
    cnn_path = PATHS['cnn']
    if os.path.exists(cnn_path):
        try:
            loaded_models['CNN_1D'] = load(cnn_path)
            print("Model CNN 1D berhasil dimuat.")
        except:
            loaded_models['CNN_1D'] = None
    else:
        loaded_models['CNN_1D'] = None

    if os.path.exists(PATHS['tokenizer']):
        loaded_models['tokenizer'] = load(PATHS['tokenizer'])
    else:
        loaded_models['tokenizer'] = None

load_models()

# --- FUNGSI AMBIL METRICS ---
def get_all_metrics():
    results = {k: {'acc': '0', 'f1': '0'} for k in ['nb', 'dt', 'rf', 'cnn']}
    
    def process_file(path):
        if os.path.exists(path):
            try:
                data = load(path)
                raw_acc = 0
                raw_f1 = 0
                
                if isinstance(data, dict):
                    # 1. Ambil Accuracy (Cek key 'accuracy' sesuai script training Abang)
                    raw_acc = data.get('accuracy') or 0
                    
                    # 2. Ambil F1-Score (Cek key 'f1_weighted' atau bongkar f1_score)
                    raw_f1 = data.get('f1_weighted') or 0
                    
                    # Jika masih 0, coba bongkar dari report_data (f1_score)
                    if raw_f1 == 0 and 'f1_score' in data:
                        report = data['f1_score']
                        if isinstance(report, dict) and 'weighted avg' in report:
                            raw_f1 = report['weighted avg'].get('f1-score') or 0

                elif isinstance(data, (float, int)):
                    raw_acc = data

                return {
                    'acc': f"{float(raw_acc) * 100:.2f}",
                    'f1': f"{float(raw_f1) * 100:.2f}"
                }
            except Exception as e:
                print(f"Gagal memproses {path}: {e}")
                
        return {'acc': '0', 'f1': '0'}

    results['nb'] = process_file(PATHS['metrics_nb'])
    results['dt'] = process_file(PATHS['metrics_dt'])
    results['rf'] = process_file(PATHS['metrics_rf'])
    results['cnn'] = process_file(PATHS['metrics_cnn'])
    return results

# --- ROUTES ---

@app.route('/')
def home():
    m = get_all_metrics()
    return render_template('index.html',
                           acc_nb=m['nb']['acc'], f1_nb=m['nb']['f1'],
                           acc_dt=m['dt']['acc'], f1_dt=m['dt']['f1'],
                           acc_rf=m['rf']['acc'], f1_rf=m['rf']['f1'],
                           viz_image_nb=VIZ_IMAGE_NB, 
                           viz_image_dt=VIZ_IMAGE_DT)

@app.route('/predict', methods=['POST'])
def predict():
    m = get_all_metrics()
    selected_algo = request.form.get('algorithm')
    
    # Map key form ke key loaded_models
    algo_map = {'naive_bayes': 'nb', 'decision_tree': 'dt', 'random_forest': 'rf'}
    model_key = algo_map.get(selected_algo)
    model = loaded_models.get(model_key)
    
    template_data = {
        'acc_nb': m['nb']['acc'], 'f1_nb': m['nb']['f1'],
        'acc_dt': m['dt']['acc'], 'f1_dt': m['dt']['f1'],
        'acc_rf': m['rf']['acc'], 'f1_rf': m['rf']['f1'],
        'viz_image_nb': VIZ_IMAGE_NB, 'viz_image_dt': VIZ_IMAGE_DT
    }

    if model is None:
        return render_template('index.html', prediction_text=f"Error: Model {selected_algo} tidak ditemukan.", **template_data)

    try:
        input_data = [float(request.form[f]) for f in ['fa', 'va', 'ca', 'rs', 'c', 'fsd', 'tsd', 'd', 'ph', 's', 'a']]
        prediksi = model.predict([input_data])[0]
        
        template_data['model_acc'] = m[model_key]['acc']
        template_data['model_f1'] = m[model_key]['f1']
        
        return render_template('index.html', 
                               prediction_text=f"[{selected_algo.replace('_',' ').title()}] Prediksi Kualitas: {prediksi}", 
                               **template_data)
    except Exception as e:
        return render_template('index.html', prediction_text=f"Terjadi kesalahan input: {e}", **template_data)
    
@app.route('/cnn', methods=['GET', 'POST'])
def cnn():
    m = get_all_metrics() # Mengambil data dari metrics_cnn.pkl dan metrics_rf.pkl
    prediction_cnn = None
    error_msg = None
    
    template_data = {
        'acc_cnn': m['cnn']['acc'],
        'f1_cnn': m['cnn']['f1'],
        'acc_rf': m['rf']['acc'],  # Data Akurasi RF
        'f1_rf': m['rf']['f1']    # Data F1-Score RF
    }

    if request.method == 'POST':
        model = loaded_models.get('CNN_1D')
        tokenizer = loaded_models.get('tokenizer')
        
        if model is None:
            return render_template('cnn.html', error_text="Model CNN tidak ditemukan.", **template_data)

        try:
            raw_input = request.form.get('raw_input_string')
            if not raw_input:
                raise ValueError("Input string kosong.")

            # Logika deteksi SQL (Teks)
            if tokenizer:
                from tensorflow.keras.preprocessing.sequence import pad_sequences
                seq = tokenizer.texts_to_sequences([raw_input])
                padded = pad_sequences(seq, maxlen=100, padding='post')
                pred = model.predict(padded)
                res = "SQL INJECTION" if pred[0][0] > 0.5 else "SAFE"
                prediction_cnn = f"Hasil Analisis: {res} ({pred[0][0]:.4f})"
            
            else:
                import re
                clean_input = re.split(r'[,\s;]+', raw_input.strip())
                input_list = [float(x) for x in clean_input if x]
                if len(input_list) != 11:
                    raise ValueError(f"butuh 1 input {len(input_list)}")
                
                final_input = np.array(input_list).reshape(1, 11, 1)
                pred = model.predict(final_input)
                result = np.argmax(pred, axis=1)[0] if len(pred.shape) > 1 else pred[0]
                prediction_cnn = f"Prediksi Kualitas: {result}"

        except Exception as e:
            error_msg = str(e)

    # Mengirimkan semua data metrics ke cnn.html
    return render_template('cnn.html', 
                           prediction_text=prediction_cnn, 
                           error_text=error_msg, 
                           **template_data)
if __name__ == "__main__":
    app.run(debug=True)