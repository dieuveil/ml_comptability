import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.title("Détection d'anomalies comptables avec IA")

uploaded_file = st.file_uploader("Importer un fichier CSV", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Données chargées :", df.head())

    if "Montant" in df.columns:
        model = IsolationForest(contamination=0.1, random_state=42)
        df["Anomaly"] = model.fit_predict(df[["Montant"]])
        df["Anomaly_Label"] = df["Anomaly"].map({1: "Normal", -1: "Anomalie"})

        st.write("Résultat de la détection :")
        st.dataframe(df[["Date", "Libelle", "Montant", "Anomaly_Label"]])

        st.download_button("Télécharger les résultats", df.to_csv(index=False), "resultats_anomalies.csv", "text/csv")
    else:
        st.warning("La colonne 'Montant' est requise.")
