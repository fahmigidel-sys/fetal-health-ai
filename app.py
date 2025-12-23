import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score
from imblearn.over_sampling import SMOTE
from fpdf import FPDF
from datetime import datetime
from streamlit_lottie import st_lottie
import requests

# ==========================================
# 0. FUNGSI PENDUKUNG (ANIMASI & CSS)
# ==========================================
# Fungsi untuk memuat animasi Lottie dari URL
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# URL Animasi Medis (Dokter/Kesehatan)
lottie_health = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_5njp3vgg.json")
lottie_analysis = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_qp1q7mct.json")

# Konfigurasi Halaman
st.set_page_config(
    page_title="Fetal Health AI Ultimate",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS UNTUK TAMPILAN "KARTU" YANG KEREN
st.markdown("""
<style>
    /* Membuat container seperti kartu dengan bayangan */
    .css-1r6slb0, .stMarkdown, .stDataFrame {
        border-radius: 15px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 55px;
        white-space: pre-wrap;
        background-color: #393E46;
        border-radius: 10px 10px 0px 0px;
        gap: 2px;
        padding: 10px;
        font-weight: bold;
        color: #EEEEEE;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00ADB5 !important; /* Warna Highlight Teal */
        color: white !important;
    }
    /* Style untuk Metric Card Custom */
    div.css-1r6slb0[data-testid="stMetric"] {
        background-color: #393E46;
        border: 2px solid #00ADB5;
        padding: 15px;
        border-radius: 15px;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        transition: 0.3s;
    }
    div.css-1r6slb0[data-testid="stMetric"]:hover {
        box-shadow: 0 8px 16px 0 rgba(0,173,181,0.4); /* Efek glow saat di-hover */
    }
    /* Tombol dipercantik */
    .stButton button {
        border-radius: 20px;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .stButton button:hover {
        transform: translateY(-2px); /* Efek naik sedikit saat di-hover */
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 1. LOAD & TRAIN MODEL (CACHE)
# ==========================================
@st.cache_resource(show_spinner=False) # Spinner kita buat custom nanti
def load_and_train_model():
    df = pd.read_csv('fetal_health.csv')
    X = df.drop('fetal_health', axis=1)
    y = df['fetal_health']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    return model, scaler, df, X_test, y_test, y_pred, X.columns

# Loading Keren dengan Animasi Lottie di tengah
with st.spinner(''): # Spinner kosong agar tidak double
    col_load1, col_load2, col_load3 = st.columns([1,2,1])
    with col_load2:
        # Tampilkan animasi saat loading pertama kali
        if 'model_loaded' not in st.session_state:
             st_lottie(lottie_analysis, height=200, key="loading_anim")
             st.markdown("<h3 style='text-align: center;'>Sedang Menyiapkan AI Medis...</h3>", unsafe_allow_html=True)

    model, scaler, df, X_test, y_test, y_pred, feature_names = load_and_train_model()
    st.session_state['model_loaded'] = True

# ==========================================
# 2. SIDEBAR (DENGAN ANIMASI)
# ==========================================
with st.sidebar:
    # Animasi Lottie di Sidebar (Ganti gambar statis)
    st_lottie(lottie_health, height=150, key="sidebar_anim")
    
    st.title("Fetal Health AI")
    st.markdown("**Sistem Cerdas Deteksi Dini Hipoksia Janin**")
    st.info("""
    Aplikasi ini menggunakan *Machine Learning* (Random Forest + SMOTE) untuk menganalisis data CTG dan memprediksi risiko kesehatan janin.
    """)
    
    # Gunakan Expander agar rapi
    with st.expander("ℹ️ Tentang SDG 3.2"):
        st.write("""
        **Target Global:** Mengakhiri kematian bayi baru lahir dan balita yang dapat dicegah pada tahun 2030. 
        Aplikasi ini mendukung target tersebut melalui deteksi dini komplikasi kehamilan.
        """)
        
    st.markdown("---")
    st.caption("Developed by: **[Nama Kamu]** | v3.0 Ultimate UI")

# ==========================================
# 3. HEADER & JUDUL UTAMA
# ==========================================
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title("🩺 Medical Dashboard Pro")
    st.markdown("### Analisis Kesehatan Janin Berbasis AI")
with col_h2:
    # Tampilkan tanggal hari ini dengan gaya
    st.markdown(f"""
    <div style='background-color: #393E46; padding: 10px; border-radius: 10px; text-align: center; border: 1px solid #00ADB5;'>
        <b>Tanggal Hari Ini:</b><br>{datetime.now().strftime('%d %B %Y')}
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# 4. TABS UTAMA (Lebih Berwarna)
# ==========================================
# Menggunakan emoji di tab agar lebih menarik
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard Data", "🚀 Performa AI", "🧬 Analisis Fitur", "🖥️ Simulator & Laporan"])

# --- TAB 1: DATA EXPLORER (Lebih Rapi) ---
with tab1:
    st.subheader("Eksplorasi Dataset Medis (CTG)")
    
    # Gunakan Container untuk mengelompokkan filter
    with st.container():
        col_filter1, col_filter2 = st.columns([1, 2])
        with col_filter1:
            st.markdown("##### 🔍 Filter Data")
            filter_status = st.multiselect(
                "Pilih Status Kesehatan:",
                options=[1.0, 2.0, 3.0],
                default=[1.0, 2.0, 3.0],
                format_func=lambda x: {1.0: "Normal 🟢", 2.0: "Suspect 🟠", 3.0: "Pathological 🔴"}[x]
            )
        with col_filter2:
            # Gunakan expander untuk tabel data mentah agar tidak penuh
            with st.expander("📄 Lihat Data Mentah (Tabel)", expanded=True):
                 df_filtered = df[df['fetal_health'].isin(filter_status)]
                 st.dataframe(df_filtered.head(100), height=250, use_container_width=True)
                 st.caption(f"Menampilkan {len(df_filtered)} dari {len(df)} total data.")

    st.divider()
    
    # Grafik Plotly dengan skema warna kustom
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Proporsi Kelas (Pie Chart Interaktif)")
        count_data = df_filtered['fetal_health'].value_counts().reset_index()
        count_data.columns = ['Status', 'Jumlah']
        count_data['Label'] = count_data['Status'].map({1.0: 'Normal', 2.0: 'Suspect', 3.0: 'Pathological'})
        
        # Warna kustom yang konsisten
        custom_colors = {'Normal':'#00CC96', 'Suspect':'#FFA15A', 'Pathological':'#EF553B'}
        
        fig_pie = px.pie(count_data, values='Jumlah', names='Label', color='Label',
                         color_discrete_map=custom_colors, hole=0.5) # Donut chart lebih modern
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col2:
        st.markdown("##### Distribusi Baseline Heart Rate")
        fig_hist = px.histogram(df_filtered, x="baseline value", color="fetal_health",
                                color_discrete_map={1.0:'#00CC96', 2.0:'#FFA15A', 3.0:'#EF553B'},
                                labels={"baseline value": "Detak Jantung (bpm)", "fetal_health": "Status"},
                                barmode="overlay", opacity=0.7)
        fig_hist.update_layout(margin=dict(t=20, b=0, l=0, r=0))
        st.plotly_chart(fig_hist, use_container_width=True)

# --- TAB 2: PERFORMA MODEL (Card View) ---
with tab2:
    st.subheader("Evaluasi Kinerja Model (Random Forest + SMOTE)")
    
    acc = accuracy_score(y_test, y_pred)
    recall_pathology = recall_score(y_test, y_pred, labels=[3.0], average=None)[0]
    
    # Tampilan Metrik Gaya Kartu (Berkat CSS di atas)
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("✅ Akurasi Global", f"{acc*100:.1f}%", delta="Tinggi", delta_color="normal")
    col_m2.metric("🎯 Recall (Bahaya)", f"{recall_pathology*100:.1f}%", delta="Kritis untuk SDG", delta_color="inverse",
                  help="Kemampuan AI mendeteksi kasus Pathological (Hipoksia) dengan tepat.")
    col_m3.metric("📂 Data Uji (Testing)", f"{len(y_test)} Pasien", help="Jumlah data yang belum pernah dilihat model sebelumnya.")
    
    st.divider()
    
    st.markdown("##### Confusion Matrix (Peta Kebenaran Prediksi)")
    cm = confusion_matrix(y_test, y_pred)
    z_text = [[str(y) for y in x] for x in cm]
    x_lab = ['Prediksi Normal', 'Prediksi Suspect', 'Prediksi Pathological']
    y_lab = ['Asli Normal', 'Asli Suspect', 'Asli Pathological']
    
    # Heatmap yang lebih cantik warnanya
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=x_lab, y=y_lab, text=z_text, texttemplate="%{text}",
        colorscale='Tealgrn', # Warna Teal ke Hijau (sesuai tema)
        hoverongaps=False))
    fig_cm.update_layout(xaxis_title="Apa kata AI?", yaxis_title="Kondisi Sebenarnya", margin=dict(t=30, b=0, l=0, r=0))
    st.plotly_chart(fig_cm, use_container_width=True)

# --- TAB 3: FEATURE IMPORTANCE ---
with tab3:
    st.subheader("Analisis Fitur Medis (Explainable AI)")
    st.write("Grafik ini menjawab: **'Mengapa AI memprediksi bahaya?'**")
    
    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Fitur': feature_names, 'Penting (%)': importances * 100})
    feat_df = feat_df.sort_values(by='Penting (%)', ascending=True).tail(12) 
    
    # Bar chart horizontal dengan warna gradasi
    fig_bar = px.bar(feat_df, x='Penting (%)', y='Fitur', orientation='h',
                     color='Penting (%)', color_continuous_scale='Teal') # Gradasi Teal
    fig_bar.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
    
    st.plotly_chart(fig_bar, use_container_width=True)
    st.success(f"💡 **Insight Klinis:** Fitur **'{feat_df.iloc[-1]['Fitur']}'** adalah indikator paling dominan dalam menentukan diagnosis.")

# --- TAB 4: SIMULATOR (Layout Lebih Bersih & Toast Notification) ---
with tab4:
    st.subheader("🖥️ Simulator Diagnosis & Pelaporan")
    
    # Gunakan layout 2 kolom yang lebih proporsional
    col_sim_left, col_sim_right = st.columns([1, 1.8], gap="large")
    
    with col_sim_left:
        st.info("📝 **Panel Input Data Klinis**")
        with st.form("medical_form_pro"):
            patient_name = st.text_input("Nama Pasien / ID RM", "Contoh: Ny. Budi", help="Wajib diisi untuk laporan PDF")
            st.markdown("---")
            # Kelompokkan slider dengan expander agar tidak terlalu panjang
            with st.expander("Parameter Detak Jantung (FHR)", expanded=True):
                baseline_val = st.slider("Baseline Heart Rate (bpm)", 100, 160, 120)
                accelerations = st.slider("Accelerations (Kenaikan)", 0.000, 0.020, 0.003, step=0.001, format="%.3f")
            with st.expander("Parameter Kontraksi & Gerakan", expanded=True):
                fetal_movement = st.slider("Fetal Movement", 0.000, 0.500, 0.009, step=0.001, format="%.3f")
                uterine_contractions = st.slider("Uterine Contractions", 0.000, 0.015, 0.004, step=0.001, format="%.3f")
            with st.expander("⚠️ Parameter Bahaya (Deselerasi)", expanded=True):
                 prolongued_decelerations = st.slider("Prolongued Decelerations", 0.000, 0.005, 0.000, step=0.001, format="%.3f", help="Penurunan detak jantung yang lama. Indikator kuat hipoksia.")
                 abnormal_short_term_variability = st.slider("Abnormal Short Term Var.", 10, 80, 40)
            
            submit = st.form_submit_button("🚀 Analisis & Buat Laporan", use_container_width=True, type="primary")

    with col_sim_right:
        if submit:
            # Proses Prediksi (Sama seperti sebelumnya)
            with st.spinner("AI sedang menganalisis pola CTG..."):
                input_data = pd.DataFrame([df.mean()], columns=df.columns) 
                input_data['baseline value'] = baseline_val
                input_data['accelerations'] = accelerations
                input_data['fetal_movement'] = fetal_movement
                input_data['uterine_contractions'] = uterine_contractions
                input_data['prolongued_decelerations'] = prolongued_decelerations
                input_data['abnormal_short_term_variability'] = abnormal_short_term_variability
                input_data = input_data.drop('fetal_health', axis=1)
                input_scaled = scaler.transform(input_data)
                prob = model.predict_proba(input_scaled)[0]
                risk_score = prob[2] * 100

            # Logika Status & Warna
            if risk_score > 50:
                status_text = "PATHOLOGICAL (BAHAYA)"
                gauge_color = "#EF553B" # Merah
                advice_box = st.error
                advice_text = "SEGERA RUJUK SPOG! Risiko Asfiksia/Hipoksia tinggi. Pertimbangkan terminasi kehamilan segera."
            elif prob[1] * 100 > 50:
                status_text = "SUSPECT (MENCURIGAKAN)"
                gauge_color = "#FFA15A" # Oranye
                advice_box = st.warning
                advice_text = "PERLU PEMANTAUAN: Lakukan pemeriksaan NST ulang 24 jam lagi atau observasi ketat."
            else:
                status_text = "NORMAL (SEHAT)"
                gauge_color = "#00CC96" # Hijau Teal
                advice_box = st.success
                advice_text = "KONDISI AMAN: Janin sejahtera. Lanjutkan kontrol rutin sesuai jadwal."

            # Tampilan Hasil yang Lebih Menarik
            st.markdown(f"### Hasil: <span style='color:{gauge_color}'>{status_text}</span>", unsafe_allow_html=True)
            
            # Gauge Chart yang lebih besar dan jelas
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_score,
                number = {'suffix': "% Risk", 'font': {'color': gauge_color}},
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probabilitas Risiko Hipoksia", 'font': {'size': 18}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': gauge_color},
                    'bgcolor': "rgba(0,0,0,0)",
                    'borderwidth': 2,
                    'bordercolor': "#393E46",
                    'steps': [
                        {'range': [0, 30], 'color': '#00CC96'},
                        {'range': [30, 70], 'color': '#FFA15A'},
                        {'range': [70, 100], 'color': '#EF553B'}],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75, 'value': 50}}))
            fig_gauge.update_layout(height=300, margin=dict(t=50, b=0, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Kotak Saran Medis
            advice_box(f"**Saran Medis:**\n\n{advice_text}")
            
            # --- PDF GENERATION (Sama, tapi tombolnya lebih keren) ---
            def create_pdf(name, status, advice, inputs, risk_val):
                pdf = FPDF()
                pdf.add_page()
                # Header dengan warna
                pdf.set_fill_color(0, 173, 181) # Warna Teal
                pdf.rect(0, 0, 210, 40, 'F')
                pdf.set_font("Arial", 'B', 20)
                pdf.set_text_color(255, 255, 255)
                pdf.cell(190, 25, txt="LAPORAN MEDIS: DETEKSI FETAL HEALTH AI", ln=1, align='C')
                pdf.set_text_color(0, 0, 0) # Balik ke hitam
                pdf.ln(20)
                
                pdf.set_font("Arial", size=10)
                pdf.cell(190, 10, txt=f"Dicetak pada: {datetime.now().strftime('%d-%m-%Y %H:%M')}", ln=1, align='R')
                pdf.line(10, 65, 200, 65)
                
                pdf.ln(10)
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(95, 10, txt=f"Nama Pasien: {name}", ln=0)
                pdf.cell(95, 10, txt=f"ID Laporan: {datetime.now().strftime('%Y%m%d%H%M')}", ln=1, align='R')

                pdf.ln(5)
                pdf.set_fill_color(230, 230, 230)
                pdf.cell(190, 10, txt="  HASIL DIAGNOSIS AI", ln=1, fill=True)
                pdf.set_font("Arial", 'B', 14)
                
                # Warna status di PDF (Simple text based)
                status_color_text = "BAHAYA (MERAH)" if risk_val > 50 else ("SUSPECT (ORANYE)" if risk_val > 30 else "NORMAL (HIJAU)")
                pdf.cell(190, 15, txt=f"Status: {status} [{status_color_text}]", ln=1)
                pdf.set_font("Arial", size=12)
                pdf.multi_cell(190, 10, txt=f"Saran: {advice}")
                
                pdf.ln(10)
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(190, 10, txt="  DATA KLINIS (INPUT)", ln=1, fill=True)
                pdf.set_font("Arial", size=11)
                for key, val in inputs.items():
                    pdf.cell(95, 8, txt=f"- {key}: {val}", ln=1)

                pdf.set_y(-30)
                pdf.set_font("Arial", 'I', 8)
                pdf.cell(0, 10, txt="Dokumen ini dihasilkan secara otomatis oleh Sistem Pendukung Keputusan Klinis Fetal Health AI (SDG 3.2).", align='C')
                return pdf.output(dest='S').encode('latin-1')

            input_dict_pdf = {
                "Baseline HR": f"{baseline_val} bpm", "Accelerations": f"{accelerations}",
                "Fetal Movement": f"{fetal_movement}", "Uterine Contractions": f"{uterine_contractions}",
                "Prolongued Decel.": f"{prolongued_decelerations} (Kritis!)", "Abnormal Short Term Var.": f"{abnormal_short_term_variability}"
            }
            
            pdf_bytes = create_pdf(patient_name, status_text, advice_text, input_dict_pdf, risk_score)
            
            st.divider()
            # Tombol Download yang menonjol
            if st.download_button(
                label="📄 DOWNLOAD LAPORAN RESMI (PDF)",
                data=pdf_bytes,
                file_name=f"MedReport_{patient_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="secondary" # Warna abu-abu biar kontras dengan tombol submit
            ):
                # Notifikasi Toast Keren saat berhasil download
                st.toast('✅ Laporan PDF berhasil dibuat dan diunduh!', icon="🎉")

        else:
            # Tampilan awal tab simulator yang lebih menarik (Placeholder)
            st.markdown("""
            <div style='text-align: center; padding: 50px; color: #888;'>
                <h2>👈 Menunggu Input Data Klinis</h2>
                <p>Silakan masukkan parameter CTG pasien di panel sebelah kiri,<br>lalu klik tombol <b>'Analisis & Buat Laporan'</b>.</p>
                <img src="https://cdn-icons-png.flaticon.com/512/2313/2313446.png" width="150" style="opacity: 0.5;">
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; font-size: 12px; color: #888;'>
    © 2024 Fetal Health AI Project. Mendukung Sustainable Development Goals (SDG) 3.2.<br>
    *Aplikasi ini adalah alat bantu keputusan klinis (CDSS), bukan pengganti diagnosis dokter profesional.*
</div>
""", unsafe_allow_html=True)