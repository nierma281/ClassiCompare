import streamlit as st
import tensorflow as tf
import numpy as np
import time
import html as html_lib

from PIL import Image
from tensorflow.keras.applications import (
    MobileNetV2,
    EfficientNetB0,
    mobilenet_v2,
    efficientnet
)
from tensorflow.keras import layers, models

# ---------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------
BRAND = "ClassiCompare"          # ganti nama brand di sini
IMG_SIZE = 224

CLASS_NAMES = ["anorganik", "b3", "organik"]

CLASS_INFO = {
    "anorganik": {
        "emoji": "🧴",
        "color": "#2563eb",
        "bg": "#eff6ff",
        "desc": "Jenis sampah yang berasal dari bahan-bahan nonhayati dan sulit terurai, seperti plastik, kaca, dan logam.",
        "tip": "Pisahkan, bersihkan, lalu kirim ke bank sampah atau tempat daur ulang.",
    },
    "b3": {
        "emoji": "☣️",
        "color": "#dc2626",
        "bg": "#fef2f2",
        "desc": "Bahan Berbahaya dan Beracun yang memerlukan penanganan dan pengolahan khusus, seperti baterai, lampu, dan obat kedaluwarsa.",
        "tip": "Jangan dibuang sembarangan. Serahkan ke titik pengumpulan limbah B3.",
    },
    "organik": {
        "emoji": "🍃",
        "color": "#16a34a",
        "bg": "#f0fdf4",
        "desc": "Sampah yang berasal dari makhluk hidup dan mudah terurai, seperti sisa makanan dan daun.",
        "tip": "Bisa diolah menjadi kompos atau pupuk organik.",
    },
}

NAV_HOME = "🏠  Beranda"
NAV_CLASSIFY = "🔍  Klasifikasi"
NAV_MODELS = "📚  Tentang Model"
NAV_GUIDE = "📖  Panduan"
NAV_ITEMS = [NAV_HOME, NAV_CLASSIFY, NAV_MODELS, NAV_GUIDE]

st.set_page_config(
    page_title=f"{BRAND} | Klasifikasi Sampah",
    page_icon="♻️",
    layout="wide"
)

# ---------------------------------------------------------------
# CSS kustom
# ---------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 28%, #f7fffb 100%) !important;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1150px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #d1fae5 0%, #ecfdf5 40%, #ffffff 100%);
    border-right: 1px solid #a7f3d0;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }

.brand { display: flex; align-items: center; gap: 0.8rem; padding: 0.4rem 0.4rem 1.2rem 0.4rem; }
.brand-logo {
    width: 46px; height: 46px; border-radius: 14px;
    background: linear-gradient(135deg, #10b981, #2dd4bf);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem; box-shadow: 0 8px 18px rgba(16,185,129,0.35);
}
.brand-name { color: #065f46; font-weight: 700; font-size: 1.2rem; line-height: 1.2; }
.brand-sub { color: #059669; font-size: 0.7rem; letter-spacing: 0.8px; font-weight: 500; }

.nav-title {
    color: #059669; font-size: 0.7rem; font-weight: 700;
    letter-spacing: 1.5px; padding: 0.3rem 0.5rem;
}

[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.35rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width: 100%;
    padding: 0.75rem 1rem;
    border-radius: 12px;
    cursor: pointer;
    transition: all 0.2s ease;
    background: transparent;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    color: #065f46; font-weight: 500; font-size: 0.95rem; margin: 0;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(16,185,129,0.14);
    transform: translateX(3px);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #10b981, #2dd4bf);
    box-shadow: 0 8px 18px rgba(16,185,129,0.35);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff; font-weight: 700;
}

.side-card {
    background: #ffffff;
    border: 1px solid #a7f3d0;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-top: 1.5rem;
    color: #065f46;
    font-size: 0.8rem;
    box-shadow: 0 6px 16px rgba(16,185,129,0.12);
}
.side-card b { color: #047857; }
.side-foot { color: #6b7280; font-size: 0.7rem; padding: 1.2rem 0.4rem 0 0.4rem; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(135deg, #059669 0%, #10b981 50%, #34d399 100%);
    border-radius: 20px;
    padding: 2.2rem 2.5rem;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);
}
.hero h1 { color: white; margin: 0; font-size: 2.1rem; font-weight: 700; }
.hero p { margin: 0.5rem 0 0 0; font-size: 1.02rem; opacity: 0.95; }
.hero.small { padding: 1.5rem 2rem; }
.hero.small h1 { font-size: 1.6rem; }

.chip-row { margin-top: 1rem; }
.chip {
    display: inline-block;
    background: rgba(255,255,255,0.22);
    border: 1px solid rgba(255,255,255,0.4);
    padding: 0.25rem 0.8rem;
    border-radius: 999px;
    font-size: 0.82rem;
    margin-right: 0.4rem;
}

/* ---------- Kartu ---------- */
.card {
    background: white;
    border-radius: 16px;
    padding: 1.4rem;
    border: 1px solid #e5e7eb;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    height: 100%;
    color: #374151;
}
.card h3 { margin: 0 0 0.2rem 0; font-size: 1.15rem; color: #111827; }
.card p { margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.card ul { margin: 0.4rem 0; padding-left: 1.2rem; font-size: 0.9rem; line-height: 1.7; }
.model-sub { color: #6b7280; font-size: 0.8rem; margin-bottom: 1rem; }

.feature-icon {
    width: 52px; height: 52px; border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.7rem; margin-bottom: 0.8rem;
}

.kpi {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
}
.kpi .n { font-size: 1.9rem; font-weight: 700; color: #059669; line-height: 1.2; }
.kpi .l { font-size: 0.8rem; color: #6b7280; }

.step {
    display: flex; gap: 1rem; align-items: flex-start;
    background: white; border: 1px solid #e5e7eb; border-radius: 16px;
    padding: 1.1rem 1.3rem; margin-bottom: 0.8rem;
    box-shadow: 0 4px 14px rgba(0,0,0,0.04);
}
.step .num {
    min-width: 38px; height: 38px; border-radius: 50%;
    background: linear-gradient(135deg, #059669, #34d399);
    color: white; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
}
.step .t { font-weight: 600; color: #111827; }
.step .d { font-size: 0.88rem; color: #6b7280; margin-top: 2px; }

.section-title { font-size: 1.3rem; font-weight: 700; margin: 1.8rem 0 0.8rem 0; }

/* ---------- Beranda ---------- */
.home-hero {
    position: relative; overflow: hidden;
    background:
        radial-gradient(circle at 12% 18%, rgba(52,211,153,0.9) 0%, transparent 42%),
        radial-gradient(circle at 90% 85%, rgba(20,184,166,0.85) 0%, transparent 50%),
        linear-gradient(135deg, #047857 0%, #059669 50%, #10b981 100%);
    border-radius: 28px;
    padding: 3.4rem 3rem 4.2rem 3rem;
    color: white;
    display: flex; align-items: center; justify-content: space-between; gap: 2rem;
    box-shadow: 0 20px 50px rgba(5,150,105,0.35);
}
.home-hero::before {
    content: ""; position: absolute; width: 320px; height: 320px; border-radius: 50%;
    background: rgba(255,255,255,0.07); top: -120px; right: -80px;
}
.home-hero::after {
    content: ""; position: absolute; width: 200px; height: 200px; border-radius: 50%;
    background: rgba(255,255,255,0.06); bottom: -90px; left: 38%;
}
.hero-left { flex: 1.25; position: relative; z-index: 2; }
.hero-right { flex: 1; position: relative; height: 290px; min-width: 260px; z-index: 2; }
.eyebrow {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.38);
    padding: 0.3rem 0.95rem; border-radius: 999px;
    font-size: 0.74rem; letter-spacing: 0.8px; font-weight: 600;
    margin-bottom: 1.1rem;
}
.home-hero h1 {
    font-size: 2.85rem; line-height: 1.15; font-weight: 700;
    margin: 0 0 1rem 0; padding: 0; color: white;
}
.home-hero h1 span { color: #fde68a; }
.home-hero p { font-size: 1.04rem; opacity: 0.95; max-width: 520px; line-height: 1.75; margin: 0; }

.orb {
    position: absolute;
    background: rgba(255,255,255,0.97);
    border-radius: 22px;
    padding: 0.9rem 1.2rem;
    box-shadow: 0 14px 34px rgba(0,0,0,0.22);
    display: flex; align-items: center; gap: 0.8rem;
    color: #111827; font-weight: 600; font-size: 0.98rem;
    animation: floaty 5s ease-in-out infinite;
}
.orb .e { font-size: 2rem; }
.orb small { display: block; font-weight: 400; color: #6b7280; font-size: 0.72rem; }
.orb.o1 { top: 6px; left: 6%; }
.orb.o2 { top: 105px; right: 0; animation-delay: 1.3s; }
.orb.o3 { bottom: 4px; left: 16%; animation-delay: 2.4s; }
@keyframes floaty {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-14px); }
}

.strip {
    position: relative; z-index: 3;
    display: flex;
    background: white;
    border-radius: 20px;
    margin: -2.4rem 2.2rem 1.2rem 2.2rem;
    padding: 1.3rem 0;
    box-shadow: 0 14px 36px rgba(0,0,0,0.1);
    border: 1px solid #eef2f0;
}
.strip-item { flex: 1; text-align: center; border-right: 1px solid #e5e7eb; padding: 0 0.5rem; }
.strip-item:last-child { border-right: none; }
.strip-item .n { font-size: 1.8rem; font-weight: 700; color: #059669; line-height: 1.2; }
.strip-item .l { font-size: 0.78rem; color: #6b7280; }

.sec { text-align: center; margin: 2.6rem 0 1.4rem 0; }
.sec .eb { color: #059669; font-size: 0.74rem; font-weight: 700; letter-spacing: 1.6px; }
.sec h2 { font-size: 1.7rem; font-weight: 700; margin: 0.25rem 0 0.4rem 0; padding: 0; }
.sec p { color: #6b7280; font-size: 0.95rem; margin: 0 auto; max-width: 560px; }

.cat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.3rem; }
.cat-card {
    background: white; border-radius: 20px; padding: 1.6rem 1.5rem;
    border: 1px solid #e5e7eb;
    box-shadow: 0 6px 18px rgba(0,0,0,0.06);
    transition: all 0.25s ease;
}
.cat-card:hover { transform: translateY(-6px); box-shadow: 0 16px 34px rgba(0,0,0,0.12); }
.cat-ico {
    width: 64px; height: 64px; border-radius: 18px;
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem; margin-bottom: 1rem;
}
.cat-card h3 { margin: 0 0 0.4rem 0; font-size: 1.25rem; }
.cat-card p { color: #4b5563; font-size: 0.9rem; line-height: 1.65; margin: 0 0 1rem 0; }
.cat-tip { border-radius: 12px; padding: 0.7rem 0.9rem; font-size: 0.82rem; font-weight: 500; line-height: 1.5; }

.feat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem; }
.feat {
    background: white; border: 1px solid #e5e7eb; border-radius: 18px;
    padding: 1.3rem 1.4rem;
    transition: all 0.25s ease;
}
.feat:hover { border-color: #10b981; box-shadow: 0 10px 26px rgba(16,185,129,0.18); transform: translateY(-4px); }
.feat .ic {
    width: 46px; height: 46px; border-radius: 13px; background: #ecfdf5;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; margin-bottom: 0.8rem;
}
.feat .t { font-weight: 600; color: #111827; font-size: 0.98rem; margin-bottom: 0.25rem; }
.feat .d { color: #6b7280; font-size: 0.85rem; line-height: 1.6; }

.flow { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.3rem; }
.flow-item {
    position: relative; background: white; border: 1px solid #e5e7eb; border-radius: 20px;
    padding: 1.8rem 1.4rem 1.4rem 1.4rem; text-align: center;
    box-shadow: 0 6px 18px rgba(0,0,0,0.05);
}
.flow-item .badge {
    position: absolute; top: -16px; left: 50%; transform: translateX(-50%);
    width: 34px; height: 34px; border-radius: 50%;
    background: linear-gradient(135deg, #059669, #34d399); color: white; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 6px 14px rgba(16,185,129,0.45);
}
.flow-item .em { font-size: 2.2rem; margin-bottom: 0.5rem; }
.flow-item .t { font-weight: 600; color: #111827; margin-bottom: 0.3rem; }
.flow-item .d { color: #6b7280; font-size: 0.85rem; line-height: 1.6; }

.cta {
    text-align: center; color: white;
    background: linear-gradient(135deg, #059669 0%, #10b981 55%, #2dd4bf 100%);
    border-radius: 24px; padding: 2.4rem 2rem; margin-top: 2.8rem; margin-bottom: 0.8rem;
    box-shadow: 0 16px 40px rgba(5,150,105,0.3);
}
.cta h2 { color: white; margin: 0 0 0.4rem 0; padding: 0; font-size: 1.7rem; }
.cta p { margin: 0; opacity: 0.92; }

@media (max-width: 900px) {
    .home-hero { flex-direction: column; padding: 2rem 1.5rem 3.5rem 1.5rem; }
    .home-hero h1 { font-size: 2rem; }
    .hero-right { display: none; }
    .strip { flex-wrap: wrap; margin: -2rem 0.5rem 1rem 0.5rem; }
    .strip-item { flex: 1 1 45%; padding: 0.6rem 0; border-right: none; }
    .cat-grid, .feat-grid, .flow { grid-template-columns: 1fr; }
}

/* ---------- Header halaman ---------- */
.ph {
    position: relative; overflow: hidden;
    border-radius: 24px; padding: 2rem 2.4rem; color: white;
    display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 14px 34px rgba(0,0,0,0.12);
}
.ph::before {
    content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%;
    background: rgba(255,255,255,0.14); top: -110px; right: -60px;
}
.ph::after {
    content: ""; position: absolute; width: 150px; height: 150px; border-radius: 50%;
    background: rgba(255,255,255,0.1); bottom: -70px; left: 38%;
}
.ph-text { position: relative; z-index: 2; flex: 1; }
.ph h1 { margin: 0; padding: 0; color: white; font-size: 2rem; font-weight: 700; }
.ph p { margin: 0.5rem 0 0 0; opacity: 0.96; max-width: 580px; line-height: 1.65; }
.ph-emoji {
    position: relative; z-index: 2; font-size: 4.6rem;
    animation: floaty 5s ease-in-out infinite;
    filter: drop-shadow(0 8px 14px rgba(0,0,0,0.18));
}
.ph.t-green { background: linear-gradient(135deg, #10b981 0%, #14b8a6 55%, #22d3ee 100%); }
.ph.t-blue { background: linear-gradient(135deg, #3b82f6 0%, #38bdf8 55%, #2dd4bf 100%); }
.ph.t-violet { background: linear-gradient(135deg, #8b5cf6 0%, #a78bfa 50%, #60a5fa 100%); }

/* ---------- Stepper ---------- */
.stepper {
    display: flex; align-items: center; background: white;
    border: 1px solid #d1fae5; border-radius: 18px; padding: 0.9rem 1.3rem;
    box-shadow: 0 6px 18px rgba(16,185,129,0.1); margin-bottom: 1.2rem;
}
.sp-item { display: flex; align-items: center; gap: 0.6rem; flex: 0 0 auto; }
.sp-dot {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; background: #e5e7eb; color: #6b7280;
}
.sp-item.active .sp-dot {
    background: linear-gradient(135deg, #10b981, #2dd4bf); color: white;
    box-shadow: 0 6px 14px rgba(16,185,129,0.4);
}
.sp-item.done .sp-dot { background: #10b981; color: white; }
.sp-label { font-size: 0.88rem; font-weight: 600; color: #9ca3af; }
.sp-item.active .sp-label, .sp-item.done .sp-label { color: #065f46; }
.sp-line { flex: 1; height: 3px; background: #e5e7eb; margin: 0 0.8rem; border-radius: 3px; }
.sp-line.done { background: #10b981; }

/* ---------- Klasifikasi ---------- */
.empty {
    text-align: center;
    background: linear-gradient(135deg, #f0fdf4, #ecfeff);
    border: 2px dashed #6ee7b7; border-radius: 24px;
    padding: 2.4rem 1.5rem; margin-top: 1rem;
}
.empty .big { font-size: 3.6rem; animation: floaty 4s ease-in-out infinite; }
.empty h3 { color: #065f46; margin: 0.4rem 0; }
.empty p { color: #4b5563; max-width: 480px; margin: 0 auto 1rem auto; font-size: 0.92rem; line-height: 1.65; }
.pill { display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; margin: 0.2rem; }

.fchips { margin: 0.2rem 0 0.8rem 0; }
.fchip {
    display: inline-block; background: #ecfdf5; color: #065f46;
    border: 1px solid #a7f3d0; border-radius: 999px;
    padding: 0.25rem 0.8rem; font-size: 0.78rem; margin: 0.15rem 0.3rem 0.15rem 0;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}

[data-testid="stImage"] img {
    border-radius: 18px; border: 4px solid white;
    box-shadow: 0 10px 26px rgba(0,0,0,0.12);
}
[data-testid="stFileUploader"] { background: white; border-radius: 20px; padding: 0.8rem 1rem; border: 1px solid #d1fae5; box-shadow: 0 6px 18px rgba(16,185,129,0.08); }
[data-testid="stFileUploader"] label p { font-weight: 600; color: #065f46; }
[data-testid="stFileUploader"] button { border-radius: 10px; border: 1px solid #10b981; color: #059669; }

.res-banner {
    display: flex; align-items: center; gap: 1.4rem;
    border-radius: 22px; padding: 1.5rem 1.8rem; color: white;
    margin: 1.2rem 0 1rem 0; box-shadow: 0 14px 34px rgba(0,0,0,0.14);
}
.res-banner .em {
    font-size: 3.6rem; background: rgba(255,255,255,0.25); border-radius: 20px;
    min-width: 92px; height: 92px; display: flex; align-items: center; justify-content: center;
}
.res-banner .k { font-size: 0.72rem; letter-spacing: 1.4px; opacity: 0.95; font-weight: 600; }
.res-banner .v { font-size: 2.1rem; font-weight: 700; line-height: 1.2; }
.res-banner .s { font-size: 0.9rem; opacity: 0.96; }

.duel {
    background: white; border: 1px solid #e5e7eb; border-radius: 16px;
    padding: 1rem 1.2rem; margin-top: 1rem; box-shadow: 0 4px 14px rgba(0,0,0,0.04);
}
.duel-title { font-weight: 600; color: #111827; font-size: 0.9rem; margin-bottom: 0.6rem; }
.duel-bar { display: flex; height: 14px; border-radius: 999px; overflow: hidden; background: #e5e7eb; }
.duel-legend { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; font-size: 0.8rem; color: #4b5563; }
.duel-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }

[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }

/* ---------- Tentang Model ---------- */
.mcard {
    background: white; border-radius: 22px; padding: 1.7rem 1.6rem;
    border: 1px solid #e5e7eb; box-shadow: 0 8px 22px rgba(0,0,0,0.07);
    height: 100%; transition: all 0.25s ease;
}
.mcard:hover { transform: translateY(-5px); box-shadow: 0 16px 34px rgba(0,0,0,0.12); }
.mcard .tag { display: inline-block; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.9px; padding: 0.28rem 0.8rem; border-radius: 999px; margin-bottom: 0.8rem; }
.mcard h3 { margin: 0 0 0.2rem 0; font-size: 1.5rem; color: #111827; }
.mcard .sub { color: #6b7280; font-size: 0.82rem; margin-bottom: 0.8rem; }
.mcard p { color: #4b5563; font-size: 0.9rem; line-height: 1.7; margin: 0 0 0.8rem 0; }
.mcard .chips span {
    display: inline-block; font-size: 0.75rem; font-weight: 600;
    padding: 0.25rem 0.7rem; border-radius: 999px; margin: 0.15rem 0.3rem 0.15rem 0;
}
.mcard ul { margin: 0.6rem 0 0 0; padding-left: 1.2rem; color: #4b5563; font-size: 0.88rem; line-height: 1.8; }

.cmp-table th.mb { background: #d1fae5; color: #065f46; }
.cmp-table th.ef { background: #dbeafe; color: #1e40af; }

.pipe { display: flex; flex-wrap: wrap; align-items: stretch; gap: 0.5rem; }
.pipe-box {
    flex: 1; min-width: 150px; background: white; border: 1px solid #bbf7d0;
    border-radius: 16px; padding: 1rem 0.8rem; text-align: center;
    box-shadow: 0 6px 16px rgba(16,185,129,0.1);
}
.pipe-box .e { font-size: 1.7rem; }
.pipe-box .t { font-weight: 600; color: #065f46; font-size: 0.88rem; margin-top: 0.2rem; }
.pipe-box .d { color: #6b7280; font-size: 0.75rem; margin-top: 0.15rem; line-height: 1.45; }
.pipe-arrow { display: flex; align-items: center; color: #10b981; font-weight: 700; font-size: 1.4rem; }

.why {
    background: linear-gradient(135deg, #eff6ff, #ecfdf5);
    border: 1px solid #bfdbfe; border-radius: 20px; padding: 1.4rem 1.6rem;
    color: #374151; font-size: 0.92rem; line-height: 1.75;
}
.why b { color: #1e40af; }

/* ---------- Panduan ---------- */
.gstep-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.1rem; }
.gstep {
    display: flex; gap: 1rem; background: white; border: 1px solid #e5e7eb;
    border-radius: 18px; padding: 1.2rem 1.3rem;
    box-shadow: 0 6px 16px rgba(0,0,0,0.05); transition: all 0.25s ease;
}
.gstep:hover { transform: translateY(-4px); box-shadow: 0 14px 30px rgba(0,0,0,0.1); }
.gstep .num {
    min-width: 46px; height: 46px; border-radius: 14px; color: white;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 1.15rem;
}
.gstep .t { font-weight: 600; color: #111827; margin-bottom: 0.15rem; }
.gstep .d { color: #6b7280; font-size: 0.86rem; line-height: 1.6; }

.tip-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
.tip { border-radius: 18px; padding: 1.3rem 1rem; text-align: center; transition: all 0.25s ease; }
.tip:hover { transform: translateY(-4px); }
.tip .e { font-size: 2.2rem; }
.tip .t { font-weight: 700; margin: 0.35rem 0 0.2rem 0; }
.tip .d { font-size: 0.8rem; line-height: 1.55; opacity: 0.9; }

[data-testid="stExpander"] details {
    border: 1px solid #bbf7d0; border-radius: 14px; background: white;
    box-shadow: 0 4px 12px rgba(16,185,129,0.06);
}

.mini-cta {
    text-align: center; background: linear-gradient(135deg, #ede9fe, #dbeafe);
    border: 1px solid #c4b5fd; border-radius: 22px; padding: 1.6rem 1.5rem; margin-top: 2rem; margin-bottom: 0.8rem;
}
.mini-cta h3 { margin: 0 0 0.3rem 0; color: #5b21b6; }
.mini-cta p { margin: 0; color: #4b5563; font-size: 0.92rem; }

@media (max-width: 900px) {
    .ph { padding: 1.5rem 1.4rem; }
    .ph-emoji { display: none; }
    .gstep-grid, .tip-grid { grid-template-columns: 1fr; }
    .stepper { flex-wrap: wrap; gap: 0.6rem; }
    .sp-line { display: none; }
    .res-banner { flex-direction: column; text-align: center; }
}

/* ---------- Hasil prediksi ---------- */
.pred-badge { border-radius: 14px; padding: 1rem; text-align: center; margin-bottom: 1rem; }
.pred-badge .emoji { font-size: 2.4rem; }
.pred-badge .label { font-size: 1.5rem; font-weight: 700; letter-spacing: 1px; }

.stat-row { display: flex; gap: 0.8rem; margin-bottom: 1rem; }
.stat {
    flex: 1; background: #f9fafb; border-radius: 12px;
    padding: 0.7rem 0.9rem; border: 1px solid #f0f0f0;
}
.stat .k { font-size: 0.72rem; color: #6b7280; text-transform: uppercase; }
.stat .v { font-size: 1.2rem; font-weight: 600; color: #111827; }

.bar-wrap { margin: 0.55rem 0; }
.bar-head { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 3px; color: #374151; }
.bar-bg { background: #e5e7eb; border-radius: 999px; height: 10px; overflow: hidden; }
.bar-fill { height: 10px; border-radius: 999px; }

.verdict { border-radius: 16px; padding: 1.1rem 1.4rem; margin-top: 1.2rem; font-weight: 500; }
.verdict.same { background: #ecfdf5; border: 1px solid #6ee7b7; color: #065f46; }
.verdict.diff { background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; }

.tipbox { border-radius: 14px; padding: 1rem 1.2rem; margin-top: 1rem; font-size: 0.92rem; }

.speed-badge {
    display: inline-block; background: #fef3c7; color: #92400e;
    border-radius: 999px; padding: 0.15rem 0.7rem;
    font-size: 0.75rem; font-weight: 600; margin-left: 0.4rem;
}

.cmp-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
.cmp-table th {
    background: #ecfdf5; color: #065f46; text-align: left;
    padding: 0.7rem 0.9rem; border-bottom: 2px solid #a7f3d0;
}
.cmp-table td { padding: 0.7rem 0.9rem; border-bottom: 1px solid #e5e7eb; color: #374151; }
.cmp-table td:first-child { font-weight: 600; color: #111827; }

.page-foot { text-align: center; color: #9ca3af; font-size: 0.78rem; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #e5e7eb; }

div.stButton > button {
    background: linear-gradient(135deg, #059669, #10b981);
    color: white; border: none; border-radius: 12px;
    padding: 0.7rem 1.5rem; font-weight: 600; width: 100%;
    transition: all 0.2s ease;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(16, 185, 129, 0.4);
    color: white;
}

[data-testid="stFileUploader"] section {
    border: 2px dashed #10b981; border-radius: 16px; background: #f0fdf4;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
def build_model(base_fn):
    base = base_fn(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax"
    )(x)

    return models.Model(inputs, outputs)


@st.cache_resource
def load_models():
    mobile = build_model(MobileNetV2)
    mobile.load_weights("MobileNetV2.weights.h5")

    efficient = build_model(EfficientNetB0)
    efficient.load_weights("EfficientNetB0.weights.h5")

    return mobile, efficient


# ---------------------------------------------------------------
# Helper tampilan
# ---------------------------------------------------------------
def page_header(title, subtitle, emoji="♻️", theme="green", eyebrow=""):
    eb = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="ph t-{theme}">'
        f'<div class="ph-text">{eb}<h1>{title}</h1><p>{subtitle}</p></div>'
        f'<div class="ph-emoji">{emoji}</div></div>',
        unsafe_allow_html=True,
    )


def page_footer():
    st.markdown(
        f'<div class="page-foot">© 2026 {BRAND} · PERBANDINGAN KINERJA MODEL DALAM KLASIFIKASI SAMPAH</div>',
        unsafe_allow_html=True,
    )


def prob_bars(scores):
    html = ""
    for name, score in zip(CLASS_NAMES, scores):
        info = CLASS_INFO[name]
        pct = float(score) * 100
        html += (
            f'<div class="bar-wrap">'
            f'<div class="bar-head"><span>{info["emoji"]} {name.upper()}</span>'
            f'<span><b>{pct:.2f}%</b></span></div>'
            f'<div class="bar-bg"><div class="bar-fill" '
            f'style="width:{pct:.2f}%; background:{info["color"]};"></div></div>'
            f'</div>'
        )
    return html


MOBILE_COLOR = "#10b981"
EFFICIENT_COLOR = "#3b82f6"


def model_card(title, subtitle, pred_class, confidence, ms, scores, fastest, accent="#10b981", show_bars=False):
    info = CLASS_INFO[pred_class]
    badge = '<span class="speed-badge">⚡ Tercepat</span>' if fastest else ""
    return (
        f'<div class="card" style="border-top:5px solid {accent};">'
        f'<h3>{title}{badge}</h3>'
        f'<div class="model-sub">{subtitle}</div>'
        f'<div class="pred-badge" style="background:{info["bg"]}; color:{info["color"]};">'
        f'<div class="emoji">{info["emoji"]}</div>'
        f'<div class="label">{pred_class.upper()}</div></div>'
        f'<div class="stat-row">'
        f'<div class="stat"><div class="k">Confidence</div>'
        f'<div class="v">{confidence:.2f}%</div></div>'
        f'<div class="stat"><div class="k">Waktu Inferensi</div>'
        f'<div class="v">{ms:.1f} ms</div></div>'
        f'</div>'
        f'{prob_bars(scores) if show_bars else ""}'
        f'</div>'
    )


def stepper_html(active):
    labels = ["Upload gambar", "Siap dianalisis", "Hasil perbandingan"]
    out = '<div class="stepper">'
    for i, lab in enumerate(labels, start=1):
        cls = "done" if i < active else ("active" if i == active else "")
        dot = "✓" if i < active else str(i)
        out += f'<div class="sp-item {cls}"><div class="sp-dot">{dot}</div><div class="sp-label">{lab}</div></div>'
        if i < len(labels):
            line_cls = "done" if i < active else ""
            out += f'<div class="sp-line {line_cls}"></div>'
    return out + "</div>"


def result_banner(class_mobile, class_efficient, conf_m, conf_e):
    if class_mobile == class_efficient:
        info = CLASS_INFO[class_mobile]
        avg = (conf_m + conf_e) / 2
        return (
            f'<div class="res-banner" style="background:linear-gradient(135deg,{info["color"]} 0%,{info["color"]}bb 100%);">'
            f'<div class="em">{info["emoji"]}</div>'
            f'<div><div class="k">HASIL KLASIFIKASI · KEDUA MODEL SEPAKAT</div>'
            f'<div class="v">{class_mobile.upper()}</div>'
            f'<div class="s">Rata-rata confidence {avg:.2f}%</div></div></div>'
        )
    return (
        '<div class="res-banner" style="background:linear-gradient(135deg,#f59e0b 0%,#fb923c 100%);">'
        '<div class="em">⚖️</div>'
        '<div><div class="k">HASIL KLASIFIKASI · PREDIKSI BERBEDA</div>'
        f'<div class="v">{class_mobile.upper()} vs {class_efficient.upper()}</div>'
        f'<div class="s">MobileNetV2: {conf_m:.2f}% · EfficientNetB0: {conf_e:.2f}%</div></div></div>'
    )


def duel_bar(title, a, b, a_txt, b_txt):
    total = (a + b) or 1
    pa = a / total * 100
    return (
        f'<div class="duel"><div class="duel-title">{title}</div>'
        f'<div class="duel-bar">'
        f'<div style="width:{pa:.1f}%; background:{MOBILE_COLOR};"></div>'
        f'<div style="width:{100 - pa:.1f}%; background:{EFFICIENT_COLOR};"></div></div>'
        f'<div class="duel-legend">'
        f'<span><i style="background:{MOBILE_COLOR}"></i>MobileNetV2 · {a_txt}</span>'
        f'<span><i style="background:{EFFICIENT_COLOR}"></i>EfficientNetB0 · {b_txt}</span>'
        f'</div></div>'
    )


def go_to_classify():
    st.session_state["nav"] = NAV_CLASSIFY


# ---------------------------------------------------------------
# Sidebar (navigasi)
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-logo">♻️</div>'
        f'<div><div class="brand-name">{BRAND}</div>'
        f'<div class="brand-sub">WASTE CLASSIFICATION</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-title">MENU</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigasi",
        NAV_ITEMS,
        key="nav",
        label_visibility="collapsed",
    )

    st.markdown(
        f'<div class="side-card"><b>Model aktif</b><br>'
        f'MobileNetV2 &amp; EfficientNetB0<br>'
        f'<span style="opacity:0.75;">Input {IMG_SIZE}×{IMG_SIZE} px · 3 kelas</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="side-foot">© 2026 {BRAND}<br>Versi 1.0</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------
# Halaman: Beranda
# ---------------------------------------------------------------
def page_home():
    # ----- Hero -----
    st.markdown(
        '<div class="home-hero">'
        '<div class="hero-left">'
        '<div class="eyebrow">♻️ PERBANDINGAN KINERJA MODEL DALAM KLASIFIKASI SAMPAH</div>'
        '<h1>Pilah sampah <span>lebih cerdas</span> dengan deep learning</h1>'
        f'<p>{BRAND} membandingkan MobileNetV2 dan EfficientNetB0 untuk mengenali '
        'jenis sampah dari satu foto, lengkap dengan confidence dan waktu inferensi.</p>'
        '</div>'
        '<div class="hero-right">'
        '<div class="orb o1"><span class="e">🧴</span><div>Anorganik<small>Plastik, kaca, logam</small></div></div>'
        '<div class="orb o2"><span class="e">☣️</span><div>B3<small>Baterai, lampu, obat</small></div></div>'
        '<div class="orb o3"><span class="e">🍃</span><div>Organik<small>Sisa makanan, daun</small></div></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    # ----- Strip statistik -----
    strip_items = [
        ("3", "Kategori sampah"),
        ("2", "Model deep learning"),
        (f"{IMG_SIZE}²", "Piksel input gambar"),
        ("1 klik", "Bandingkan hasil"),
    ]
    strip_html = "".join(
        f'<div class="strip-item"><div class="n">{n}</div><div class="l">{l}</div></div>'
        for n, l in strip_items
    )
    st.markdown(f'<div class="strip">{strip_html}</div>', unsafe_allow_html=True)

    _, mid, _ = st.columns([1.2, 1.2, 1])
    with mid:
        st.button("🚀 Coba Klasifikasi Sekarang", key="cta_top", on_click=go_to_classify)

    # ----- Kategori -----
    st.markdown(
        '<div class="sec"><div class="eb">KATEGORI</div>'
        '<h2>Tiga jenis sampah yang dikenali</h2>'
        '<p>Model dilatih untuk membedakan sampah anorganik, B3, dan organik.</p></div>',
        unsafe_allow_html=True,
    )
    cat_html = ""
    for name in CLASS_NAMES:
        info = CLASS_INFO[name]
        cat_html += (
            f'<div class="cat-card" style="border-top:5px solid {info["color"]};">'
            f'<div class="cat-ico" style="background:{info["bg"]};">{info["emoji"]}</div>'
            f'<h3 style="color:{info["color"]};">{name.capitalize()}</h3>'
            f'<p>{info["desc"]}</p>'
            f'<div class="cat-tip" style="background:{info["bg"]}; color:{info["color"]};">'
            f'💡 {info["tip"]}</div></div>'
        )
    st.markdown(f'<div class="cat-grid">{cat_html}</div>', unsafe_allow_html=True)

    # ----- Fitur -----
    st.markdown(
        '<div class="sec"><div class="eb">FITUR</div>'
        '<h2>Apa yang bisa kamu lakukan</h2>'
        '<p>Semua yang dibutuhkan untuk membandingkan dua model dalam satu aplikasi.</p></div>',
        unsafe_allow_html=True,
    )
    feats = [
        ("⚖️", "Perbandingan dua model", "MobileNetV2 dan EfficientNetB0 ditampilkan berdampingan."),
        ("⏱️", "Waktu inferensi", "Ukur kecepatan prediksi tiap model dalam milidetik."),
        ("📊", "Probabilitas tiap kelas", "Bar visual menunjukkan sebaran keyakinan model."),
        ("💡", "Saran penanganan", "Tips memilah sampah sesuai kategori hasil prediksi."),
        ("🖼️", "Upload mudah", "Mendukung gambar JPG, JPEG, dan PNG."),
        ("🧠", "Transfer learning", "Base model dibekukan, dengan lapisan klasifikasi khusus 3 kelas."),
    ]
    feat_html = "".join(
        f'<div class="feat"><div class="ic">{ic}</div>'
        f'<div class="t">{t}</div><div class="d">{d}</div></div>'
        for ic, t, d in feats
    )
    st.markdown(f'<div class="feat-grid">{feat_html}</div>', unsafe_allow_html=True)

    # ----- Cara kerja -----
    st.markdown(
        '<div class="sec"><div class="eb">CARA KERJA</div>'
        '<h2>Tiga langkah mudah</h2></div>',
        unsafe_allow_html=True,
    )
    flow = [
        ("📤", "Upload gambar", "Pilih foto sampah dari perangkatmu."),
        ("🤖", "Analisis dua model", "Gambar diproses MobileNetV2 dan EfficientNetB0."),
        ("📈", "Bandingkan hasil", "Lihat prediksi, confidence, dan waktu inferensi."),
    ]
    flow_html = "".join(
        f'<div class="flow-item"><div class="badge">{i}</div><div class="em">{em}</div>'
        f'<div class="t">{t}</div><div class="d">{d}</div></div>'
        for i, (em, t, d) in enumerate(flow, start=1)
    )
    st.markdown(f'<div class="flow">{flow_html}</div>', unsafe_allow_html=True)

    # ----- CTA akhir -----
    st.markdown(
        '<div class="cta"><h2>Siap mencoba?</h2>'
        '<p>Upload satu foto sampah dan lihat bagaimana kedua model menilainya.</p></div>',
        unsafe_allow_html=True,
    )
    _, mid2, _ = st.columns([1.5, 1.2, 1])
    with mid2:
        st.button("♻️ Mulai Klasifikasi", key="cta_bottom", on_click=go_to_classify)

    page_footer()


# ---------------------------------------------------------------
# Halaman: Klasifikasi
# ---------------------------------------------------------------
def page_classify():
    page_header(
        "Klasifikasi Sampah",
        "Upload gambar lalu bandingkan hasil kedua model secara langsung.",
        "🔍",
        "green",
        "UPLOAD &amp; ANALISIS",
    )

    stepper = st.empty()
    stepper.markdown(stepper_html(1), unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📤 Upload gambar sampah (JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        st.markdown(
            '<div class="empty"><div class="big">📸</div>'
            '<h3>Belum ada gambar</h3>'
            '<p>Upload foto sampah di atas untuk melihat bagaimana MobileNetV2 '
            'dan EfficientNetB0 mengklasifikasikannya.</p>'
            '<span class="pill" style="background:#eff6ff;color:#1d4ed8;">🧴 Anorganik</span>'
            '<span class="pill" style="background:#fef2f2;color:#b91c1c;">☣️ B3</span>'
            '<span class="pill" style="background:#f0fdf4;color:#15803d;">🍃 Organik</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        page_footer()
        return

    image = Image.open(uploaded_file).convert("RGB")
    stepper.markdown(stepper_html(2), unsafe_allow_html=True)

    safe_name = html_lib.escape(uploaded_file.name)
    w, h = image.size
    size_kb = getattr(uploaded_file, "size", 0) / 1024

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.image(
            image,
            caption="Gambar yang akan diklasifikasikan",
            use_container_width=True
        )

    with right:
        st.markdown(
            f'<div class="card" style="border-top:5px solid #10b981;">'
            f'<h3>🚀 Siap dianalisis</h3>'
            f'<div class="model-sub">Gambar akan diproses oleh kedua model</div>'
            f'<div class="fchips">'
            f'<span class="fchip">📄 {safe_name}</span>'
            f'<span class="fchip">📐 {w}×{h} px</span>'
            f'<span class="fchip">💾 {size_kb:.1f} KB</span></div>'
            f'<p>Prediksi, tingkat keyakinan, dan waktu inferensi kedua model '
            f'akan dibandingkan secara langsung.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        run = st.button("🔍 Bandingkan Kedua Model")

    if run:

        with st.spinner("Memproses gambar..."):

            mobile, efficient = load_models()

            # Persiapan gambar
            resized = image.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(resized, dtype="float32")
            img_array = np.expand_dims(img_array, axis=0)

            # Prediksi MobileNetV2
            x_mobile = mobilenet_v2.preprocess_input(img_array.copy())

            start = time.time()
            pred_mobile = mobile.predict(x_mobile, verbose=0)[0]
            time_mobile = (time.time() - start) * 1000

            # Prediksi EfficientNetB0
            x_efficient = efficientnet.preprocess_input(img_array.copy())

            start = time.time()
            pred_efficient = efficient.predict(x_efficient, verbose=0)[0]
            time_efficient = (time.time() - start) * 1000

        # Hasil prediksi
        class_mobile = CLASS_NAMES[np.argmax(pred_mobile)]
        class_efficient = CLASS_NAMES[np.argmax(pred_efficient)]

        confidence_mobile = float(np.max(pred_mobile) * 100)
        confidence_efficient = float(np.max(pred_efficient) * 100)

        stepper.markdown(stepper_html(3), unsafe_allow_html=True)
        st.toast("Klasifikasi berhasil!", icon="✅")

        st.markdown(
            result_banner(class_mobile, class_efficient, confidence_mobile, confidence_efficient),
            unsafe_allow_html=True,
        )

        mobile_faster = time_mobile <= time_efficient

        tab1, tab2, tab3 = st.tabs(
            ["📊 Hasil Model", "📈 Probabilitas", "🧾 Kesimpulan"]
        )

        with tab1:
            col1, col2 = st.columns(2, gap="large")

            with col1:
                st.markdown(
                    model_card(
                        "MobileNetV2",
                        "Model ringan untuk perangkat terbatas",
                        class_mobile,
                        confidence_mobile,
                        time_mobile,
                        pred_mobile,
                        mobile_faster,
                        accent=MOBILE_COLOR,
                    ),
                    unsafe_allow_html=True,
                )

            with col2:
                st.markdown(
                    model_card(
                        "EfficientNetB0",
                        "Model dengan penskalaan yang efisien",
                        class_efficient,
                        confidence_efficient,
                        time_efficient,
                        pred_efficient,
                        not mobile_faster,
                        accent=EFFICIENT_COLOR,
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown(
                duel_bar(
                    "⏱️ Waktu inferensi (makin kecil makin cepat)",
                    time_mobile, time_efficient,
                    f"{time_mobile:.1f} ms", f"{time_efficient:.1f} ms",
                )
                + duel_bar(
                    "🎯 Confidence (perbandingan relatif)",
                    confidence_mobile, confidence_efficient,
                    f"{confidence_mobile:.2f}%", f"{confidence_efficient:.2f}%",
                ),
                unsafe_allow_html=True,
            )

            selisih = abs(time_mobile - time_efficient)
            pemenang = "MobileNetV2" if mobile_faster else "EfficientNetB0"
            st.caption(
                f"⚡ {pemenang} lebih cepat sekitar {selisih:.1f} ms pada gambar ini."
            )

        with tab2:
            col1, col2 = st.columns(2, gap="large")

            with col1:
                st.markdown(
                    f'<div class="card" style="border-top:5px solid {MOBILE_COLOR};">'
                    f'<h3>MobileNetV2</h3>'
                    f'<div class="model-sub">Probabilitas tiap kelas</div>'
                    f'{prob_bars(pred_mobile)}</div>',
                    unsafe_allow_html=True,
                )

            with col2:
                st.markdown(
                    f'<div class="card" style="border-top:5px solid {EFFICIENT_COLOR};">'
                    f'<h3>EfficientNetB0</h3>'
                    f'<div class="model-sub">Probabilitas tiap kelas</div>'
                    f'{prob_bars(pred_efficient)}</div>',
                    unsafe_allow_html=True,
                )

        with tab3:
            if class_mobile == class_efficient:
                info = CLASS_INFO[class_mobile]
                st.markdown(
                    f'<div class="verdict same">✅ Kedua model menghasilkan '
                    f'prediksi yang sama: <b>{info["emoji"]} {class_mobile.upper()}</b></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="tipbox" style="background:{info["bg"]}; '
                    f'border:1px solid {info["color"]}33; color:#1f2937;">'
                    f'<b style="color:{info["color"]};">Tentang sampah {class_mobile}:</b> '
                    f'{info["desc"]}<br>💡 <b>Saran:</b> {info["tip"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="verdict diff">⚠️ Kedua model menghasilkan '
                    f'prediksi yang berbeda: MobileNetV2 memilih '
                    f'<b>{class_mobile.upper()}</b>, sedangkan EfficientNetB0 memilih '
                    f'<b>{class_efficient.upper()}</b>.</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="tipbox" style="background:#fffbeb; border:1px solid #fcd34d33; color:#1f2937;">'
                    '💡 <b>Saran:</b> coba foto dengan pencahayaan lebih baik, objek lebih dekat, '
                    'dan latar belakang lebih sederhana, lalu bandingkan lagi.</div>',
                    unsafe_allow_html=True,
                )

    page_footer()


# ---------------------------------------------------------------
# Halaman: Tentang Model
# ---------------------------------------------------------------
def page_models():
    page_header(
        "Tentang Model",
        "Mengenal dua arsitektur yang dibandingkan dan cara keduanya disusun di aplikasi ini.",
        "📚",
        "blue",
        "MODEL &amp; ARSITEKTUR",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f'<div class="mcard" style="border-top:6px solid {MOBILE_COLOR};">'
            '<span class="tag" style="background:#d1fae5;color:#065f46;">⚡ RINGAN &amp; CEPAT</span>'
            '<h3>MobileNetV2</h3>'
            '<div class="sub">Arsitektur efisien untuk perangkat terbatas</div>'
            '<p>Dirancang agar hemat komputasi. Memakai <i>depthwise separable convolution</i> '
            'dan <i>inverted residual</i> untuk menjaga ukuran dan beban hitung tetap kecil.</p>'
            '<div class="chips">'
            '<span style="background:#d1fae5;color:#065f46;">Depthwise separable</span>'
            '<span style="background:#d1fae5;color:#065f46;">Inverted residual</span>'
            '<span style="background:#d1fae5;color:#065f46;">Ringan</span></div>'
            '<ul><li>Cocok untuk aplikasi mobile dan edge</li>'
            '<li>Umumnya inferensi lebih cepat</li></ul>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="mcard" style="border-top:6px solid {EFFICIENT_COLOR};">'
            '<span class="tag" style="background:#dbeafe;color:#1e40af;">🎯 SEIMBANG</span>'
            '<h3>EfficientNetB0</h3>'
            '<div class="sub">Arsitektur dengan penskalaan terpadu</div>'
            '<p>Menyeimbangkan kedalaman, lebar, dan resolusi jaringan lewat '
            '<i>compound scaling</i>, dengan blok MBConv sebagai penyusun utama.</p>'
            '<div class="chips">'
            '<span style="background:#dbeafe;color:#1e40af;">Compound scaling</span>'
            '<span style="background:#dbeafe;color:#1e40af;">MBConv</span>'
            '<span style="background:#dbeafe;color:#1e40af;">Seimbang</span></div>'
            '<ul><li>Keseimbangan akurasi dan efisiensi</li>'
            '<li>Dasar dari keluarga EfficientNet</li></ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sec"><div class="eb">PERBANDINGAN</div>'
        '<h2>Konfigurasi di aplikasi ini</h2></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="card" style="padding:0.6rem 0.8rem;">'
        '<table class="cmp-table">'
        '<tr><th>Aspek</th><th class="mb">MobileNetV2</th><th class="ef">EfficientNetB0</th></tr>'
        '<tr><td>Teknik utama</td><td>Depthwise separable conv, inverted residual</td><td>Compound scaling, MBConv</td></tr>'
        '<tr><td>Preprocessing</td><td>mobilenet_v2.preprocess_input</td><td>efficientnet.preprocess_input</td></tr>'
        f'<tr><td>Ukuran input</td><td>{IMG_SIZE}×{IMG_SIZE}×3</td><td>{IMG_SIZE}×{IMG_SIZE}×3</td></tr>'
        '<tr><td>Base model</td><td>Dibekukan (frozen)</td><td>Dibekukan (frozen)</td></tr>'
        '<tr><td>Berkas bobot</td><td>MobileNetV2.weights.h5</td><td>EfficientNetB0.weights.h5</td></tr>'
        '</table></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sec"><div class="eb">ARSITEKTUR</div>'
        '<h2>Alur dari gambar ke prediksi</h2>'
        '<p>Kedua model memakai susunan lapisan yang sama di bagian atas.</p></div>',
        unsafe_allow_html=True,
    )
    flow = [
        ("🖼️", "Input", f"Gambar RGB {IMG_SIZE}×{IMG_SIZE}"),
        ("🧱", "Base model", "MobileNetV2 atau EfficientNetB0 tanpa lapisan atas"),
        ("🔽", "GlobalAvgPool2D", "Meringkas fitur spasial"),
        ("🎲", "Dropout 0.3", "Mengurangi overfitting"),
        ("🎯", "Dense + Softmax", "Probabilitas untuk 3 kelas"),
    ]
    parts = []
    for em, t, d in flow:
        parts.append(
            f'<div class="pipe-box"><div class="e">{em}</div>'
            f'<div class="t">{t}</div><div class="d">{d}</div></div>'
        )
    st.markdown(
        '<div class="pipe">' + '<div class="pipe-arrow">➜</div>'.join(parts) + '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sec"><div class="eb">MENGAPA DIBANDINGKAN</div>'
        '<h2>Kecepatan atau keyakinan?</h2></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="why">Model yang ringan umumnya lebih cepat, sedangkan model lain bisa lebih '
        'yakin pada kasus tertentu. Dengan menjalankan <b>kedua model pada gambar yang sama</b>, '
        'kamu bisa melihat langsung kompromi antara <b>waktu inferensi</b> dan <b>confidence</b>, '
        'serta apakah keduanya sepakat pada hasil akhirnya.</div>',
        unsafe_allow_html=True,
    )

    page_footer()


# ---------------------------------------------------------------
# Halaman: Panduan
# ---------------------------------------------------------------
def page_guide():
    page_header(
        "Panduan Penggunaan",
        "Langkah singkat dan tips agar hasil klasifikasi lebih baik.",
        "📖",
        "violet",
        "BANTUAN",
    )

    st.markdown(
        '<div class="sec" style="margin-top:0.5rem;"><div class="eb">LANGKAH</div>'
        '<h2>Cara menggunakan aplikasi</h2></div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("Buka menu Klasifikasi", "Pilih menu Klasifikasi di sidebar.", "#10b981"),
        ("Upload gambar", "Gunakan foto berformat JPG, JPEG, atau PNG.", "#06b6d4"),
        ("Klik Bandingkan Kedua Model", "Tunggu proses selesai. Pemuatan model pertama kali bisa lebih lama.", "#3b82f6"),
        ("Baca hasil", "Buka tab Hasil Model, Probabilitas, dan Kesimpulan.", "#8b5cf6"),
    ]
    step_html = "".join(
        f'<div class="gstep"><div class="num" style="background:{c};">{i}</div>'
        f'<div><div class="t">{t}</div><div class="d">{d}</div></div></div>'
        for i, (t, d, c) in enumerate(steps, start=1)
    )
    st.markdown(f'<div class="gstep-grid">{step_html}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="sec"><div class="eb">TIPS</div>'
        '<h2>Foto yang menghasilkan prediksi lebih baik</h2></div>',
        unsafe_allow_html=True,
    )
    tips = [
        ("📸", "Satu objek", "Foto satu sampah utama dalam satu gambar.", "#ecfdf5", "#065f46"),
        ("💡", "Cahaya cukup", "Hindari gambar gelap atau buram.", "#fffbeb", "#92400e"),
        ("🎯", "Objek di tengah", "Objek memenuhi sebagian besar frame.", "#eff6ff", "#1e40af"),
        ("🧱", "Latar sederhana", "Latar polos mengurangi gangguan.", "#faf5ff", "#6b21a8"),
    ]
    tip_html = "".join(
        f'<div class="tip" style="background:{bg}; color:{fg};">'
        f'<div class="e">{e}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for e, t, d, bg, fg in tips
    )
    st.markdown(f'<div class="tip-grid">{tip_html}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="sec"><div class="eb">FAQ</div>'
        '<h2>Pertanyaan umum</h2></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Apa arti confidence?"):
        st.write(
            "Confidence adalah probabilitas tertinggi dari keluaran softmax. "
            "Angka ini menunjukkan keyakinan model, bukan jaminan bahwa prediksinya benar."
        )
    with st.expander("Kenapa hasil kedua model bisa berbeda?"):
        st.write(
            "Kedua model memiliki arsitektur dan bobot yang berbeda, sehingga bisa menafsirkan "
            "gambar yang sama secara berbeda, terutama pada gambar yang ambigu."
        )
    with st.expander("Apa itu waktu inferensi?"):
        st.write(
            "Waktu yang dibutuhkan model untuk menghasilkan prediksi dari satu gambar. "
            "Nilainya bergantung pada perangkat dan bisa berubah di tiap percobaan."
        )
    with st.expander("Bagaimana jika ada beberapa sampah dalam satu foto?"):
        st.write(
            "Model memberi satu label per gambar. Foto tiap objek secara terpisah "
            "agar hasilnya lebih jelas."
        )

    st.markdown(
        '<div class="mini-cta"><h3>Sudah paham? Saatnya mencoba</h3>'
        '<p>Upload satu foto sampah dan lihat hasil perbandingannya.</p></div>',
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.button("🔍 Buka Halaman Klasifikasi", key="guide_cta", on_click=go_to_classify)

    page_footer()


# ---------------------------------------------------------------
# Router
# ---------------------------------------------------------------
if page == NAV_HOME:
    page_home()
elif page == NAV_CLASSIFY:
    page_classify()
elif page == NAV_MODELS:
    page_models()
else:
    page_guide()