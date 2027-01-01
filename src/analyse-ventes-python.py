import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
IMAGES = RACINE / "images"

def etape1():
    # ====================  CHARGEMENT ET EXPLORATION ====================

    # Chargement du fichier CSV
    df = pd.read_csv(DATA /"ventes.csv")

    print("=====  ÉTAPE 1 : CHARGEMENT ET EXPLORATION =====")

    print("\n--- Les 5 premières lignes :")
    print(df.head())

    print("\n Dimensions du DataFrame (lignes, colonnes) ")
    print(df.shape)

    print("\nTypes des colonnes et informations (info):")
    df.info()

    print("\n Statistiques descriptives (describe) :")
    print(df.describe())

    print("\n Colonne Quantite extraite sous forme de Series :")
    quantite = df["Quantite"]
    print(quantite)

    print("\n Ventes de la catégorie Informatique :")
    print(df[df["Categorie"] == "Informatique"])



def etape2():
    # Chargement du fichier source
    df = pd.read_csv(DATA /"ventes.csv")

    print("===== ÉTAPE 2 : NETTOYAGE ET TRANSFORMATION =====")

    # 1) Détecter et compter les valeurs manquantes avec isna()
    print("\n--- Valeurs manquantes par colonne (isna) ---")
    print(df.isna().sum())
    print("Total des valeurs manquantes :", df.isna().sum().sum())

    # 2) Supprimer les lignes sans quantité ou sans prix avec dropna()
    n_avant = len(df)
    df = df.dropna(subset=["Quantite", "Prix_unitaire"]).copy()
    n_supprimees = n_avant - len(df)
    print("\n--- Suppression des lignes incomplètes (dropna) ---")
    print("Lignes avant :", n_avant)
    print("Lignes après :", len(df))
    print("Nombre de lignes supprimées :", n_supprimees)

    # 3) Ajouter la colonne Montant (opération vectorisée)
    df["Montant"] = df["Quantite"] * df["Prix_unitaire"]
    print("\n--- Ajout de la colonne Montant = Quantite x Prix_unitaire ---")
    print(df.head())

    # 4) Trier par montant décroissant
    df = df.sort_values("Montant", ascending=False)
    print("\n--- Ventes triées par montant décroissant ---")
    print(df)

    # 5) Exporter sans l'index
    df.to_csv(DATA /"ventes_propres.csv", index=False)
    print("\n--- Export ---")
    print("Fichier ventes_propres.csv enregistré (sans l'index).")

def etape3():
    print("===== ÉTAPE 3 : CALCULS ET STATISTIQUES (NumPy): =====")

    #chargement du fichier propre (ventes_propres.csv):
    df = pd.read_csv(DATA /"ventes_propres.csv")
    #1)Convertir les colonnes numériques nettoyées en tableaux NumPy:
    quantites = np.array(df["Quantite"])
    montants = np.array(df["Montant"])
    prix = np.array(df["Prix_unitaire"])
    print("Vérification des montants :", np.array_equal(quantites * prix, montants))
    #2) Calculer la quantité totale vendue et le chiffre d’affaires total (somme des montants):
    # Calcul de la quantite totale vendue
    quantite_totale = np.sum(quantites)

    #Calcul du chiffre d'affaires total
    chiffre_affaires = np.sum(montants)

    #3) Calculer la moyenne, le minimum, le maximum et l’écart-type des montants des ventes avec les fonctions de NumPy.
    moyenne = np.mean(montants)
    minimum = np.min(montants)
    maximum = np.max(montants)
    ecart_type = np.std(montants)

    # Affichage des resultats
    print("Quantite totale vendue :", quantite_totale)
    print("Chiffre d'affaires total :", chiffre_affaires, "DH")

    print("Moyenne des montants :", moyenne, "DH")
    print("Montant minimum :", minimum, "DH")
    print("Montant maximum :", maximum, "DH")
    print("Ecart-type des montants :", ecart_type, "DH")
    

def etape4():
    print("===== ÉTAPE 4 : ANALYSE DES VENTES (Pandas) =====")
    #chargement du fichier propre (ventes_propres.csv):
    df = pd.read_csv(DATA /"ventes_propres.csv")
    
    # 1) Calculer le chiffre d'affaires par mois et par catégorie
    ca_mois_categorie = df.groupby(["Mois", "Categorie"])["Montant"].sum()
    print("\n--- Chiffre d'affaires par mois et par catégorie ---")
    print(ca_mois_categorie.to_string())

    # 2) Calculer la quantité totale vendue par produit
    quantite_produit = df.groupby("Produit")["Quantite"].sum()

    print("\n--- Quantité totale vendue par produit ---")
    print(quantite_produit.to_string())
    # Identifier les trois produits les plus vendus
    top3 = quantite_produit.sort_values(ascending=False).head(3)
    print("\n--- Les trois produits les plus vendus ---")
    print(top3.to_string())

    # 3) Identifier le mois ayant réalisé le chiffre d'affaires le plus élevé
    ca_par_mois = df.groupby("Mois")["Montant"].sum()
    mois_max = ca_par_mois.idxmax()
    montant_max = ca_par_mois.max()

    print("\n--- Mois ayant le chiffre d'affaires le plus élevé ---")
    print("Mois :", mois_max)
    print("Chiffre d'affaires :", montant_max, "DH")
    print("\n--- CA par mois ---")
    print(ca_par_mois.to_string())
    print("\n--- CA par catégorie ---")
    print(df.groupby("Categorie")["Montant"].sum().to_string())

def etape5():

    print("===== ÉTAPE 5 : VISUALISATION GRAPHIQUE =====")

    df = pd.read_csv(DATA /"ventes_propres.csv")

    # 1. Courbe : évolution du CA mensuel

    ca_par_mois = df.groupby("Mois")["Montant"].sum()

    plt.figure(figsize=(10, 5))
    plt.plot(ca_par_mois.index, ca_par_mois.values, marker = "o")
    plt.xlabel("Mois")
    plt.ylabel("Chiffre d'affaires (DH)")
    plt.title("Évolution du chiffre d'affaires mensuel")
    plt.savefig(IMAGES /"courbe_CA_mensuel.png")
    plt.show()

    print("\nInterprétation :")
    print("Cette courbe montre l'évolution du chiffre d'affaires au cours des mois.")
    print(f"Le CA est maximal en {ca_par_mois.idxmax()} ({ca_par_mois.max():.0f} DH) "
      f"et minimal en {ca_par_mois.idxmin()} ({ca_par_mois.min():.0f} DH).")

    # 2. Barres : CA par catégorie
    ca_par_category = df.groupby("Categorie")["Montant"].sum()
    plt.figure(figsize=(10, 5))
    ca_par_category.plot(kind="bar", rot=0)
    plt.xlabel("Catégories")
    plt.ylabel("Chiffre d'affaires (DH)")
    plt.title("Chiffre d'affaires total par catégorie")
    plt.savefig(IMAGES /"barres_CA_categorie.png")
    plt.show()

    print("\nInterprétation :")
    print("Ce graphique compare le chiffre d'affaires des différentes catégories.")
    print(f"La catégorie {ca_par_category.idxmax()} génère le plus de CA "
      f"({ca_par_category.max():.0f} DH), contre {ca_par_category.min():.0f} DH "
      f"pour {ca_par_category.idxmin()}.")
    # 3. Histogramme : distribution des montants
    plt.figure(figsize=(10, 5))
    sns.histplot(data = df, x = "Montant", bins = 10)
    plt.title("La distribution des montants des transactions.")
    plt.xlabel("Montant (DH)")
    plt.ylabel("Nombre de transactions")
    plt.savefig(IMAGES /"histogramme_montants.png")
    plt.show()

    print("\nInterprétation :")
    print("Cet histogramme montre la répartition des montants des transactions.")
    print(f"La moitié des ventes ne dépasse pas {df['Montant'].median():.0f} DH, "
      f"pour une moyenne de {df['Montant'].mean():.0f} DH.")
    # 4. Boxplot : dispersion des montants par catégorie
    plt.figure(figsize=(10, 5))
    sns.boxplot(data = df, x = "Categorie", y = "Montant")
    plt.title("Distribution des montants par catégorie")
    plt.xlabel("Categorie")
    plt.ylabel("Montant (DH)")
    plt.tight_layout()
    plt.savefig(IMAGES /"boxplot_montants_categories.png")
    plt.show()

    print("\nInterprétation :")
    print("Ce graphique compare la répartition des montants des transactions selon les catégories.")
    q = df.groupby("Categorie")["Montant"].quantile([0.25, 0.75]).unstack()
    ecart = q[0.75] - q[0.25]
    print(f"Les montants sont les plus dispersés pour {ecart.idxmax()} "
      f"et les plus regroupés pour {ecart.idxmin()} (écart interquartile).")

def main():
    exercices = {'1': etape1,
                '2': etape2,
                '3': etape3,
                '4': etape4,
                '5': etape5
                
               }
    print("Pour la première exécution, veuillez obligatoirement exécuter l'étape 2 avant les étapes suivantes (4, 5 et 6).")
    while True:
        choix = input("\nEntrer l'étape a exécuter (1/2/3/4/5) ou Q pour quitter : ").strip().upper()

        if choix == 'Q':
         print("Au revoir !")
         break
        elif choix in exercices:
           
            exercices[choix]()
        else:
            print("Choix invalide.")

if __name__ == "__main__":
    main()