import streamlit as st
import numpy as np
import joblib
import os

# --- Pemetaan Manual untuk Kolom Kategorikal ---
gen = {'male': 1, 'female': 2, 'non-binary': 3}
# Catatan: Jika model asli menggunakan LabelEncoder untuk Education (edu_enc.pkl),
# Pemetaan manual ini mungkin tidak akurat. Saya tetap menggunakan pemetaan manual Anda
# agar konsisten dengan logika encoding yang Anda definisikan.
edu = {"bachelor": 1, "master": 2, "high school": 3, "doctorate": 4} 
act = {'hiking': 1, 'swimming': 2, 'skiing': 3, 'sunbathing': 4}
loc = {'urban': 1, 'suburban': 2, 'rural': 3}
sea = {'spring': 1, 'summer': 2, 'fall': 3, 'winter': 4}
# Pemetaan untuk Pets dan Environmental Concern (sesuai definisi awal Anda)
pet = {'yes': 1, 'no': 2} 
env = {'yes': 1, 'no': 2} 

# Helper function untuk mendapatkan nilai angka dari pilihan variabel kategorikal
def get_value(val, my_dict):
    """Mengambil nilai integer dari kamus pemetaan."""
    return my_dict.get(val)

# Helper function load model dengan penanganan error
def load_model(model_file):
    """Memuat model dari file joblib."""
    try:
        loaded_model = joblib.load(open(os.path.join(model_file), "rb"))
        st.sidebar.success(f"Model {model_file} berhasil dimuat.")
        return loaded_model
    except FileNotFoundError:
        st.error(f"Error: File model '{model_file}' tidak ditemukan. Pastikan file ada di direktori yang sama.")
        return None
    except Exception as e:
        st.error(f"Error saat memuat model {model_file}: {e}")
        return None


def run_ml_app():
    st.title("Preference Prediction App Using Classification Gradient Boosting Model")
    st.subheader("User Input Features") 
    
    # --- Input UI ---
    Age = st.number_input("Age", 17, 70, 30)
    Gender = st.radio('Gender', ['male', 'female', 'non-binary'])
    Income = st.number_input("Income ($)", 20000, 9999999, 75000)
    Education = st.selectbox('Education', ["bachelor", "master", "high school", "doctorate"])
    Travel_Frequency = st.number_input('Travel Frequency (0-99)', 0, 99, 5)
    Preferred_Activities = st.selectbox('Preferred Activities', 
                                         ['hiking', 'swimming', 'skiing', 'sunbathing'])
    
    Vacation_Budget = st.number_input("Vacation Budget ($)", 500, 4999, 2000)
    Location = st.selectbox('Location', ['urban', 'suburban', 'rural'])
    Proximity_to_Mountains = st.slider('Proximity to Mountains (miles)', 0, 299, 50)
    Proximity_to_Beaches = st.slider('Proximity to Beaches (miles)', 0, 299, 150)
    Favorite_Season = st.selectbox('Favorite Season', ['spring', 'summer', 'fall', 'winter'])
    Pets = st.radio('Do you have pets?', ['yes', 'no'])
    Envoironmental_Concern = st.radio('Are you environmentally concerned?', ['yes', 'no'])
    
    
    # --- Memuat input user ke dalam dictionary (Hasil Pilihan) ---
    result = {
        "Age": Age,
        "Gender": Gender,
        "Income": Income,
        "Education": Education,
        "Travel_Frequency": Travel_Frequency,
        "Preferred_Activities": Preferred_Activities,
        "Vacation_Budget": Vacation_Budget,
        "Location": Location,
        "Proximity_to_Mountains": Proximity_to_Mountains,
        "Proximity_to_Beaches": Proximity_to_Beaches,
        "Favorite_Season": Favorite_Season,
        "Pets": Pets,
        "Envoironmental_Concern": Envoironmental_Concern
    }
    
    with st.expander("Your Selected Options"):
        st.json(result)

    # --- Encoding Result (Bagian KRITIS yang diperbaiki) ---
    # Kami secara eksplisit memetakan setiap nilai berdasarkan urutan yang diharapkan oleh model.
    # Ini menjamin 'yes'/'no' menggunakan kamus yang benar (pet vs env).
    encoded_result = [
        result["Age"],
        get_value(result["Gender"], gen),
        result["Income"],
        get_value(result["Education"], edu),
        result["Travel_Frequency"],
        get_value(result["Preferred_Activities"], act),
        result["Vacation_Budget"],
        get_value(result["Location"], loc),
        result["Proximity_to_Mountains"],
        result["Proximity_to_Beaches"],
        get_value(result["Favorite_Season"], sea),
        get_value(result["Pets"], pet),
        get_value(result["Envoironmental_Concern"], env)
    ]

    st.write("Encoded Result (13 Features): ", encoded_result)
    
    # Memastikan semua fitur terencode dengan benar sebelum reshaping
    if len(encoded_result) != 13:
        st.error(f"Jumlah fitur yang di-encode salah. Diharapkan 13, ditemukan {len(encoded_result)}. Cek kembali urutan pemetaan Anda.")
        return

    singgle_array = np.array(encoded_result).reshape(1, -1)
    st.write("Reshaped Input Array: ", singgle_array)
    
    
    st.subheader("Prediction Result")
    
    # --- Pemuatan Model dan Prediksi ---
    model_cls = load_model("gbm_classifier.pkl")
    model_scl = load_model("scaler.pkl")
    model_le = load_model("edu_enc.pkl") # Tidak digunakan dalam logika encoding saat ini

    if model_cls and model_scl:
        try:
            # Transformasi data dengan scaler
            scaled_input = model_scl.transform(singgle_array)
            
            # Prediksi
            predictions = model_cls.predict(scaled_input)
            prediction_proba = model_cls.predict_proba(scaled_input)
            
            # Menampilkan Hasil
            prediction_proba_score = {
                "Beaches Preference Probability": f"{prediction_proba[0][0]:.4f}",
                "Mountains Preference Probability": f"{prediction_proba[0][1]:.4f}"
            }
            
            st.markdown("---")
            if predictions[0] == 1:
                st.success("## Prediksi: Anda adalah Orang Gunung (Mountains Person) 🏔️")
                st.info(prediction_proba_score)
            else:
                st.success("## Prediksi: Anda adalah Orang Pantai (Beaches Person) 🏖️")
                st.info(prediction_proba_score)
                
        except Exception as e:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
            st.warning("Ini mungkin disebabkan oleh ketidaksesuaian jumlah fitur atau masalah internal model.")
    else:
        st.warning("Model belum dimuat. Silakan periksa pesan error di atas dan pastikan file model tersedia.")

# Panggil fungsi utama
if __name__ == '__main__':
    run_ml_app()
