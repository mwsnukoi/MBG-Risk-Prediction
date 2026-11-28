
import streamlit as st
import pandas as pd
import joblib
import os

# =====================================
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="MBG Risk Prediction",
    page_icon="🍱",
    layout="wide"
)

# Memuat model
MODEL_PATH = "model_mbg.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model tidak dapat dimuat: {e}")
    st.stop()

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🍱 MBG Risk System")
st.sidebar.caption("Machine Learning Prediction")

menu = st.sidebar.radio(
    "Navigasi",
    ["Dashboard", "Prediksi Risiko", "Tentang Sistem"]
)

st.sidebar.divider()
st.sidebar.caption("Penelitian Big Data - MBG")

# =====================================
# DASHBOARD
# =====================================

if menu == "Dashboard":

    st.title("MBG Risk Prediction System")

    st.write(
        "Sistem demonstrasi untuk memperkirakan "
        "indeks risiko pembusukan makanan berdasarkan "
        "karakteristik distribusi."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "13.000", "Catatan simulasi")
    col2.metric("Jumlah Fitur", "7", "Fitur prediksi")
    col3.metric("Target", "0–10", "Indeks risiko")

    st.divider()

    st.subheader("Tentang Aplikasi")

    st.write(
        """
        Aplikasi ini menggunakan model Machine Learning
        hasil eksperimen penelitian untuk memperkirakan
        spoilage risk index berdasarkan informasi distribusi
        makanan sebelum makanan tiba di tujuan.
        """
    )

    st.info(
        "Catatan: aplikasi ini merupakan demonstrasi "
        "penelitian menggunakan dataset simulasi, bukan "
        "alat sertifikasi keamanan pangan."
    )

# =====================================
# PREDIKSI RISIKO
# =====================================

elif menu == "Prediksi Risiko":

    st.title("Prediksi Risiko Pembusukan")
    st.write(
        "Masukkan informasi distribusi makanan "
        "untuk melakukan estimasi risiko."
    )

    st.subheader("Informasi Distribusi")

    col1, col2 = st.columns(2)

    with col1:

        distance = st.number_input(
            "Jarak Distribusi (km)",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

        transit_time = st.number_input(
            "Waktu Transit (menit)",
            min_value=0,
            value=60
        )

        kitchen_capacity = st.number_input(
            "Kapasitas Dapur (porsi/hari)",
            min_value=1,
            value=1000
        )

        transport = st.selectbox(
            "Moda Transportasi",
            [
                "Jalan Kaki / Gerobak",
                "Mobil Pickup Termal",
                "Mobil Van Tertutup",
                "Motor Listrik / Roda Tiga Box",
                "Perahu Ketinting Sungai / Laut"
            ]
        )

    with col2:

        protein = st.selectbox(
            "Jenis Protein",
            [
                "Daging Ayam Broiler",
                "Daging Sapi / Kerbau",
                "Ikan Kembung / Lele / Bandeng",
                "Susu Pasteurisasi Segar",
                "Telur Ayam Boiler"
            ]
        )

        cluster = st.selectbox(
            "Klaster Wilayah",
            [
                "Daerah Pedesaan & Kepulauan",
                "Jawa Metropolitan",
                "Luar Jawa Urban",
                "Wilayah 3T Perbatasan & Pedalaman"
            ]
        )

        beneficiary = st.selectbox(
            "Kategori Penerima",
            [
                "Balita & Ibu Hamil Posyandu",
                "Santri Pondok Pesantren",
                "Siswa SD / Madrasah Ibtidaiyah",
                "Siswa SMA / SMK / MA",
                "Siswa SMP / MTs"
            ]
        )

    st.divider()

    if st.button(
        "Prediksi Risiko Sekarang",
        type="primary",
        use_container_width=True
    ):

        # Nama dan urutan kolom harus sama
        # dengan fitur pada notebook penelitian.

        input_data = pd.DataFrame([{
            "delivery_distance_km": distance,
            "transit_time_minutes": transit_time,
            "kitchen_daily_capacity_portions": kitchen_capacity,
            "delivery_transport_mode": transport,
            "protein_type": protein,
            "regional_cluster": cluster,
            "beneficiary_category": beneficiary
        }])

        try:

            prediction = float(model.predict(input_data)[0])

            st.subheader("Hasil Prediksi")

            st.metric(
                "Estimasi Indeks Risiko",
                f"{prediction:.2f} / 10"
            )

            st.progress(
                min(max(prediction / 10, 0.0), 1.0)
            )

            st.info(
                "Nilai ini merupakan estimasi keluaran "
                "model, bukan ambang resmi keamanan pangan."
            )

            with st.expander("Lihat data yang diproses"):
                st.dataframe(input_data)

        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

# =====================================
# TENTANG SISTEM
# =====================================

elif menu == "Tentang Sistem":

    st.title("Tentang Sistem")

    st.subheader("Tujuan Penelitian")

    st.write(
        """
        Penelitian ini mengembangkan model regresi
        Machine Learning untuk memperkirakan indeks
        risiko pembusukan makanan pada distribusi
        Program Makan Bergizi Gratis.
        """
    )

    st.subheader("Informasi Model")

    st.write("Model diambil dari eksperimen Google Colab.")
    st.write("Target prediksi: spoilage_risk_index")
    st.write("Skenario: Prediksi pra-kedatangan.")
    st.write("Jumlah fitur: 7.")

    st.warning(
        "Dataset penelitian merupakan data simulasi. "
        "Hasil prediksi tidak boleh dianggap sebagai "
        "pengukuran risiko keamanan pangan aktual."
    )

    st.caption(
        "Aplikasi demonstrasi untuk keperluan akademik."
    )
