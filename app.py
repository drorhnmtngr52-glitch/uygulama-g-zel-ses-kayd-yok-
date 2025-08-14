import streamlit as st
import os
import numpy as np
from pydub import AudioSegment
import librosa
import parselmouth
from scipy.spatial.distance import cdist

# -----------------------------
# GLOBAL SESSION STATE
# -----------------------------
if 'voice_files' not in st.session_state:
    st.session_state.voice_files = {}  # {"tanı": [dosya1.wav, dosya2.wav,...]}

if 'anamnez_score' not in st.session_state:
    st.session_state.anamnez_score = 0

if 'anamnez_answers' not in st.session_state:
    st.session_state.anamnez_answers = {}

if 'vrs_score' not in st.session_state:
    st.session_state.vrs_score = 0

if 'vhi_score' not in st.session_state:
    st.session_state.vhi_score = 0

# -----------------------------
# UTILITY FUNCTIONS
# -----------------------------
def calculate_jitter_shimmer(file_path):
    snd = parselmouth.Sound(file_path)
    point_process = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75, 600)
    jitter_local = parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer_local = parselmouth.praat.call(point_process, "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    return jitter_local, shimmer_local

def compute_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    pitch, mag = librosa.piptrack(y=y, sr=sr)
    jitter, shimmer = calculate_jitter_shimmer(file_path)
    return {"mfcc": mfcc, "pitch": np.mean(pitch), "jitter": jitter, "shimmer": shimmer}

def compute_similarity(features1, features2):
    mfcc_dist = np.mean(cdist(features1["mfcc"].T, features2["mfcc"].T, metric='cosine'))
    pitch_diff = abs(features1["pitch"] - features2["pitch"]) / (features2["pitch"]+1e-6)
    jitter_diff = abs(features1["jitter"] - features2["jitter"])
    shimmer_diff = abs(features1["shimmer"] - features2["shimmer"])
    similarity = 1 - (0.5*mfcc_dist + 0.2*pitch_diff + 0.15*jitter_diff + 0.15*shimmer_diff)
    similarity = max(0, min(1, similarity))
    return similarity

def analyze_patient_voice(file_path):
    patient_features = compute_features(file_path)
    best_match = None
    best_similarity = 0
    for diagnosis, files in st.session_state.voice_files.items():
        for f in files:
            pathology_features = compute_features(f)
            sim = compute_similarity(patient_features, pathology_features)
            if sim > best_similarity:
                best_similarity = sim
                best_match = diagnosis
    if best_similarity > 0.85:
        risk_comment = "Yüksek benzerlik → muhtemel primer lezyon: " + best_match
    elif best_similarity > 0.65:
        risk_comment = "Orta benzerlik → ek değerlendirme gerekebilir"
    else:
        risk_comment = "Düşük benzerlik → patoloji olasılığı düşük"
    return best_match, best_similarity, risk_comment

# -----------------------------
# ANAMNEZ SORULARI
# -----------------------------
anamnez_questions = [
    {"kategori": "Meslek ve Ses Kullanımı",
     "soru": "Günlük konuşma süreniz 4 saatten fazla mı?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Meslek ve Ses Kullanımı",
     "soru": "Profesyonel ses kullanıyor musunuz? (öğretmen, şarkıcı, avukat vb.)",
     "puan": {"Hayır":0, "Evet":3}},
    {"kategori": "Önceki Ses Problemleri",
     "soru": "Daha önce nodül, polip veya cerrahi geçirdiniz mi?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Önceki Ses Problemleri",
     "soru": "Kronik ses kısıklığınız oldu mu?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Yaşam Tarzı",
     "soru": "Sigara kullanıyor musunuz?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Yaşam Tarzı",
     "soru": "Alkol kullanıyor musunuz?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Yaşam Tarzı",
     "soru": "Kahve / kafein tüketiminiz yüksek mi?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Sağlık Durumu",
     "soru": "Kronik öksürüğünüz var mı?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Sağlık Durumu",
     "soru": "Reflü veya gastrit tanınız var mı?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Sağlık Durumu",
     "soru": "Alerji veya sinüzit öykünüz var mı?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Psikososyal Faktörler",
     "soru": "Günlük stres düzeyiniz yüksek mi?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Psikososyal Faktörler",
     "soru": "Kaygı veya anksiyete öykünüz var mı?",
     "puan": {"Hayır":0, "Evet":1}},
    {"kategori": "Cerrahi / Travma Öyküsü",
     "soru": "Boğaz veya ses teli cerrahisi geçirdiniz mi?",
     "puan": {"Hayır":0, "Evet":2}},
    {"kategori": "Cerrahi / Travma Öyküsü",
     "soru": "Entübasyon veya boğaz travması yaşadınız mı?",
     "puan": {"Hayır":0, "Evet":1}},
]

def calculate_anamnez_score(answers):
    score = 0
    for i, ans in answers.items():
        score += ans
    return score

def get_risk_category(score):
    if score <=5: return "Düşük risk"
    elif score <=10: return "Orta risk"
    else: return "Yüksek risk"

# -----------------------------
# STREAMLIT APP
# -----------------------------
st.title("Voice Screening App - iOS Compatible")

page = st.sidebar.selectbox("Giriş Seçimi", ["Ana Ekran", "Hasta Girişi", "Yönetici Girişi"])

# -----------------------------
# ANA EKRAN
# -----------------------------
if page == "Ana Ekran":
    st.header("Hoşgeldiniz")
    st.write("Lütfen giriş türünü seçin.")

# -----------------------------
# HASTA GİRİŞİ
# -----------------------------
elif page == "Hasta Girişi":
    st.header("Hasta Anamnez Formu")
    for idx, q in enumerate(anamnez_questions):
        answer = st.radio(f"{q['kategori']}: {q['soru']}", list(q['puan'].keys()), key=f"q{idx}")
        st.session_state.anamnez_answers[idx] = q['puan'][answer]

    # VRS ve VHI-10 anketleri
    st.subheader("Voice Risk Score (VRS) / Vocal Handicap Index (VHI-10)")
    st.session_state.vrs_score = st.slider("Voice Risk Score (0-10)", 0, 10, 0)
    st.session_state.vhi_score = st.slider("VHI-10 (0-40)", 0, 40, 0)

    if st.button("Formu Tamamla ve Ses Yükle"):
        st.session_state.anamnez_score = calculate_anamnez_score(st.session_state.anamnez_answers)
        anamnez_risk = get_risk_category(st.session_state.anamnez_score)
        st.success(f"Anamnez Puanı: {st.session_state.anamnez_score} → {anamnez_risk}")
        st.info(f"VRS: {st.session_state.vrs_score}  |  VHI-10: {st.session_state.vhi_score}")

        # Ses kaydı yükleme
        uploaded_audio = st.file_uploader("Ses Kaydı (M4A, MP3, WAV)", type=["wav","mp3","m4a"], key="patient_audio")
        if uploaded_audio:
            audio = AudioSegment.from_file(uploaded_audio)
            os.makedirs("temp_patient", exist_ok=True)
            file_path = f"temp_patient/{uploaded_audio.name.split('.')[0]}.wav"
            audio.export(file_path, format="wav")
            st.audio(file_path)
            st.success("Ses kaydı WAV formatına çevrildi ve yüklendi!")

            # Analiz
            best_match, similarity, risk_comment = analyze_patient_voice(file_path)
            jitter, shimmer = calculate_jitter_shimmer(file_path)
            st.subheader("Ses Analizi Sonuçları")
            st.write(f"En iyi eşleşen tanı: {best_match} (%{similarity*100:.1f})")
            st.write(f"Risk Tahmini: {risk_comment}")
            st.write(f"Jitter: {jitter:.4f}  |  Shimmer: {shimmer:.4f}")

            # İstatistiksel Özet
            st.subheader("İstatistiksel Çıktı")
            st.write(f"Toplam Anamnez Skoru: {st.session_state.anamnez_score} ({anamnez_risk})")
            st.write(f"VRS Skoru: {st.session_state.vrs_score}")
            st.write(f"VHI-10 Skoru: {st.session_state.vhi_score}")
            st.write(f"Ses Analizi Benzerlik: %{similarity*100:.1f} → {risk_comment}")
            st.write(f"Jitter: {jitter:.4f}, Shimmer: {shimmer:.4f}")

# -----------------------------
# YÖNETİCİ GİRİŞİ
# -----------------------------
elif page == "Yönetici Girişi":
    st.header("Yönetici Paneli")
    password = st.text_input("Şifreyi girin:", type="password")
    if password == "12345":
        st.success("Giriş başarılı!")

        # Patolojik ses yükleme
        diagnosis_name = st.text_input("Tanıyı girin:")
        uploaded_files = st.file_uploader("Patolojik Ses Dosyalarını Yükleyin (M4A, MP3, WAV)", type=["wav","mp3","m4a"], accept_multiple_files=True, key="admin_upload")
        if uploaded_files and diagnosis_name:
            if diagnosis_name not in st.session_state.voice_files:
                st.session_state.voice_files[diagnosis_name] = []
            for f in uploaded_files:
                audio = AudioSegment.from_file(f)
                os.makedirs("temp_admin", exist_ok=True)
                file_path = f"temp_admin/{f.name.split('.')[0]}.wav"
                audio.export(file_path, format="wav")
                st.session_state.voice_files[diagnosis_name].append(file_path)
            st.success(f"{len(uploaded_files)} dosya yüklendi ve WAV formatına çevrildi!")
    else:
        if password:
            st.error("Hatalı şifre!")
