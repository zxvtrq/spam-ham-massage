"""
Modul prapemrosesan teks dan ekstraksi indikator risiko untuk pesan berbahasa Indonesia
(serta campuran Inggris) pada klasifikasi Ham (0), Phishing/Penipuan (1), dan Spam/Promo (2).
"""

from __future__ import annotations

import re
from typing import Dict, List

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9\-]+\.(?:com|id|co\.id|xyz|top|site|online|link|bit\.ly|tinyurl\.com)\S*)", re.IGNORECASE)
IP_URL_PATTERN = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?:\+?62|0)\d[\d\s\-]{7,13}\d")
USSD_PATTERN = re.compile(r"\*\d{2,4}(?:\*\d+)*#")
CURRENCY_PATTERN = re.compile(r"(?:rp\.?\s?\d+|\d+\s?(?:rb|ribu|jt|juta)|\$|usd|idr)", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")

PHISHING_KEYWORDS = [
    # Bahasa Indonesia (penipuan / phishing / smishing / social engineering)
    "penipuan", "rekening", "diblokir", "blokir", "terblokir", "verifikasi",
    "kata sandi", "sandi", "pin", "otp", "kode rahasia", "kode otp",
    "m-banking", "mbanking", "brimo", "livin", "klikbca", "dana", "ovo", "gopay",
    "undangan", "apk", ".apk", "resi", "kurir", "paket tertahan", "bea cukai",
    "hadiah undian", "pemenang", "transfer", "konfirmasi akun", "akun anda",
    "keamanan akun", "aktivitas mencurigakan", "darurat", "segera klik",
    "hubungi wa", "admin resmi", "bantuan pemerintah", "bansos", "prakerja",
    # Bahasa Inggris umum pada phishing
    "verify", "suspend", "suspended", "urgent", "password", "login",
    "click here", "security alert", "unauthorized", "account", "confirm",
]

SPAM_KEYWORDS = [
    # Bahasa Indonesia (iklan / promo / pinjol / judol / spam massal)
    "promo", "diskon", "gratis", "cashback", "voucher", "kuota", "pulsa",
    "beli sekarang", "pesan sekarang", "penawaran terbatas", "terbatas",
    "s&k", "syarat dan ketentuan", "pinjaman", "pinjol", "dana cepat",
    "bunga rendah", "tanpa jaminan", "cair cepat", "slot", "gacor", "jackpot",
    "maxwin", "bonus deposit", "daftar sekarang", "investasi", "profit",
    "berhenti berlangganan", "unreg", "hubungi kami", "selengkapnya",
    # Bahasa Inggris umum pada spam
    "free", "winner", "prize", "discount", "offer", "claim now", "subscribe",
    "unsubscribe", "limited time", "lottery",
]


def clean_text(text: str) -> str:
    """
    Membersihkan dan menormalkan teks pesan chat/SMS/email untuk vektorisasi TF-IDF.
    URL, email, nomor HP, kode USSD (*123#), dan angka diganti token khusus agar
    model fokus pada pola kalimat dan niat pesan.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = text.lower()
    text = URL_PATTERN.sub(" __url__ ", text)
    text = EMAIL_PATTERN.sub(" __email__ ", text)
    text = USSD_PATTERN.sub(" __ussd__ ", text)
    text = PHONE_PATTERN.sub(" __phone__ ", text)
    text = re.sub(r"\d+", " __num__ ", text)
    text = re.sub(r"[^\w\s_]", " ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def extract_risk_indicators(text: str) -> Dict[str, object]:
    """
    Mengekstrak indikator risiko yang mudah dibaca manusia untuk ditampilkan
    di antarmuka web sebagai penjelasan pendukung hasil prediksi ML.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    lowered = text.lower()
    urls = URL_PATTERN.findall(text)
    has_ip_url = bool(IP_URL_PATTERN.search(text))
    has_apk = ".apk" in lowered
    matched_phishing = [kw for kw in PHISHING_KEYWORDS if kw in lowered]
    matched_spam = [kw for kw in SPAM_KEYWORDS if kw in lowered]
    has_currency = bool(CURRENCY_PATTERN.search(text))

    indicators: List[str] = []
    if urls:
        indicators.append(f"Terdapat {len(urls)} tautan/URL di dalam pesan")
    if has_ip_url:
        indicators.append("URL menggunakan alamat IP langsung (indikasi kuat phishing)")
    if has_apk:
        indicators.append("Menyebutkan file .apk (waspada modus penipuan undangan/kurir)")
    if matched_phishing:
        sample = ", ".join(matched_phishing[:5])
        indicators.append(f"Kata kunci penipuan/kredensial terdeteksi: {sample}")
    if matched_spam:
        sample = ", ".join(matched_spam[:5])
        indicators.append(f"Kata kunci promosi/spam terdeteksi: {sample}")
    if has_currency:
        indicators.append("Menyebutkan nominal uang atau hadiah")

    return {
        "url_count": len(urls),
        "has_ip_url": has_ip_url,
        "has_apk": has_apk,
        "phishing_keyword_hits": matched_phishing[:10],
        "spam_keyword_hits": matched_spam[:10],
        "indicators": indicators,
    }
