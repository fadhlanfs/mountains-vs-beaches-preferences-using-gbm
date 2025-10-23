import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
# Anggap saja ini adalah data dummy, gantilah dengan data Anda yang sebenarnya!
X = np.random.rand(100, 13)
y = np.random.randint(0, 2, 100) # 0 = Beaches, 1 = Mountains

# 1. Melatih Scaler dan Model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model_cls = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
model_cls.fit(X_scaled, y)

# 2. Melatih Encoder untuk Education (Jika benar-benar digunakan)
# Berdasarkan error Anda, sepertinya Anda melatih LabelEncoder.
edu_data = ['bachelor', 'master', 'high school', 'doctorate', 'bachelor', 'master']
model_le = LabelEncoder()
model_le.fit(edu_data) # Fit pada semua kategori education yang mungkin

# 3. Menyimpan Model dan Objek ke .pkl
joblib.dump(model_cls, 'gbm_classifier.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(model_le, 'edu_enc.pkl') 

print("Semua file model (.pkl) telah berhasil dibuat ulang.")