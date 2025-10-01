import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

st.set_page_config(page_title="Détection d’anomalies comptables", layout="wide")
st.title("📊 Détection d’anomalies comptables avec IA")

st.markdown("""
Bienvenue ! Cette application permet d'**analyser automatiquement vos écritures comptables** pour détecter :

- 🔁 Doublons exacts
- ⚠️ Montants anormaux
- ❌ Combinaisons inhabituelles de comptes
- 🧑‍💼 Fournisseurs rares ou suspects
- 🧠 Anomalies multidimensionnelles (comptes + fournisseur + montant)

Téléversez simplement votre journal au format CSV.
""")

# ===== UPLOAD =====
uploaded_file = st.file_uploader("Importer un fichier CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Affichage des données originales
    st.subheader("Données importées")
    st.dataframe(df.head())

    # Nettoyage rapide
    df.fillna("", inplace=True)

    # === Ajout de colonnes techniques ===
    anomalies = []

    # 1. Doublons exacts
    duplicates = df.duplicated(subset=["Date", "Libelle", "Montant", "Compte_debite", "Compte_credite", "Piece", "Fournisseur"], keep=False)
    df["Doublon"] = duplicates
    anomalies.append(("Doublon exact", df["Doublon"]))

    # 2. Montants anormaux (Isolation Forest sur Montant seul)
    if "Montant" in df.columns:
        iso_montant = IsolationForest(contamination=0.1, random_state=42)
        df["Montant_anomaly"] = iso_montant.fit_predict(df[["Montant"]])
        anomalies.append(("Montant anormal", df["Montant_anomaly"] == -1))
    else:
        st.warning("La colonne 'Montant' est requise pour l'analyse.")
        st.stop()

    # 3. Combinaison anormale de comptes
    compte_combinaison = df["Compte_debite"].astype(str) + "/" + df["Compte_credite"].astype(str)
    rare_combos = compte_combinaison.value_counts()[lambda x: x <= 1].index
    df["Combo_anormale"] = compte_combinaison.isin(rare_combos)
    anomalies.append(("Combinaison anormale de comptes", df["Combo_anormale"]))

    # 4. Fournisseur anormal
    fournisseur_counts = df["Fournisseur"].value_counts()
    rare_fournisseurs = fournisseur_counts[fournisseur_counts == 1].index
    df["Fournisseur_anormal"] = df["Fournisseur"].isin(rare_fournisseurs)
    anomalies.append(("Fournisseur anormal", df["Fournisseur_anormal"]))

    # 5. Anomalie multidimensionnelle (Montant + comptes + fournisseur encodés)
    df_encoded = df.copy()
    enc = LabelEncoder()
    for col in ["Compte_debite", "Compte_credite", "Fournisseur"]:
        df_encoded[col] = enc.fit_transform(df[col].astype(str))
    features = df_encoded[["Montant", "Compte_debite", "Compte_credite", "Fournisseur"]]

    iso_multi = IsolationForest(contamination=0.1, random_state=42)
    df["Multi_anomaly"] = iso_multi.fit_predict(features)
    df["Score_anomalie"] = iso_multi.decision_function(features) * -1  # Inverse car -1 = plus anormal
    anomalies.append(("Anomalie multidimensionnelle", df["Multi_anomaly"] == -1))

    # === Marquage final des anomalies ===
    def get_anomaly_type(row):
        types = []
        if row["Doublon"]: types.append("Doublon")
        if row["Montant_anomaly"] == -1: types.append("Montant")
        if row["Combo_anormale"]: types.append("Comptes")
        if row["Fournisseur_anormal"]: types.append("Fournisseur")
        if row["Multi_anomaly"] == -1: types.append("Multi")
        return ", ".join(types) if types else "Normal"

    df["Type_anomalie"] = df.apply(get_anomaly_type, axis=1)

    # === Affichage final ===
    st.subheader("Résultats de la détection")
    st.dataframe(df[["Date", "Libelle", "Montant", "Compte_debite", "Compte_credite", "Fournisseur", "Type_anomalie", "Score_anomalie"]])

    st.download_button(
        "Télécharger les résultats complets",
        df.to_csv(index=False),
        "resultats_anomalies.csv",
        "text/csv"
    )

    # === Graphique de visualisation ===
    st.subheader("Visualisation des anomalies")
    fig, ax = plt.subplots(figsize=(10, 4))
    scatter = ax.scatter(df["Montant"], df["Score_anomalie"], c=(df["Multi_anomaly"] == -1), cmap="coolwarm", label="Anomalie")
    ax.set_xlabel("Montant")
    ax.set_ylabel("Score d’anomalie")
    ax.set_title("Scores d’anomalie selon le montant")
    st.pyplot(fig)

    st.markdown("**Plus le score est élevé**, plus l'écriture est suspecte.")
