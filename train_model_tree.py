import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import accuracy_score, classification_report
import joblib
import pandas as pd
import matplotlib.pyplot as plt

def train():
    df = None
    # Gunakan path relatif './data/...' atau path langsung 'data/...'
    file_path = './data/WineQT.csv' 
    
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} tidak ada di folder tersebut.")
            
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error : {e}")
        return None, None, None, None # Keluar dengan aman jika gagal

    # Pastikan folder output ada, biar gak error pas simpan
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    # Logika feature names
    feature_names = df.columns[:-2].tolist()
    x = df.iloc[:, :-2].values
    y = df.iloc[:, -2].values

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

    model = DecisionTreeClassifier(max_depth=5) # Ditambah limit biar pohon gak kegedean
    model.fit(x_train, y_train)

    joblib.dump(model, 'models/wine_model_decision_tree.pkl')
    print("SUKSES! Model disimpan di folder 'models/'")
    return model, feature_names, x_test, y_test

def akurasi(model, x_test, y_test):
    if model is None: return
    y_predict = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_predict)
    print(f"Akurasi Model : {accuracy * 100:.2f}%")
    
    # Simpan metrics
    report = classification_report(y_test, y_predict, output_dict=True)
    joblib.dump(report, 'models/metrics_dt.pkl')

def visualisasi(model, feature_names):
    if model is None: return
    
    class_names = [str(c) for c in model.classes_]
    fig = plt.figure(figsize=(20, 10))
    tree.plot_tree(model, feature_names=feature_names, class_names=class_names, filled=True, rounded=True)
    
    fig.savefig('reports/decision_tree.png')
    print("Visualisasi disimpan di folder 'reports/'")
    plt.close(fig)

if __name__ == "__main__":
    model, feat, xt, yt = train()
    if model is not None:
        akurasi(model, xt, yt)
        visualisasi(model, feat)
    else:
        print("Gagal menjalankan program karena data tidak tersedia.")