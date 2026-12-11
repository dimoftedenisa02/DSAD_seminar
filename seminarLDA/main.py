import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score,confusion_matrix

# Load hernia.csv, separate predictors vs class.

tabel=pd.read_csv("data_in/hernia.csv",index_col=0)
print(tabel.shape)

predictori=list(tabel)[:-1]
tinta="class"

X=tabel[predictori]
y=tabel[tinta]

print(predictori)
print(X.shape, y.shape)


# Counts per class → clase_count.csv.
clase_count=y.value_counts()
print(clase_count)

clase_count.to_csv("data_out/clase_count.csv")


# Group means of predictors by
# class → medii_predictori_pe_clasa.csv.

medii=tabel.groupby("class")[predictori].mean()
print(medii.round(2))
medii.to_csv("data_out/medii_predictori_pe_clasa.csv")


# One plot (e.g. degree_spondylolisthesis) by class.
plt.figure(figsize=(8, 6))
sns.boxplot(data=tabel, x="class", y="degree_spondylolisthesis")
plt.title("degree_spondylolisthesis pe clase")
plt.savefig("graphics/boxplot_degree_spondylolisthesis.png")
plt.show()


# train_test_split(0.3, stratify, random_state=42).

X_train, X_test, y_train, y_test=train_test_split(
    X, y,
    test_size=0.3,
    stratify=y,
    random_state=42
)
print(X_train.shape, X_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())


# Fit LinearDiscriminantAnalysis
# on train; print classes_, priors_.

model=LinearDiscriminantAnalysis()
model.fit(X_train, y_train)

print("Clase: ",model.classes_)
print("Priors: ",model.priors_)


# Predict on test → Predictii_test.csv.

predictii=model.predict(X_test)
rezultat=pd.DataFrame(
    {
        "Real": y_test,
        "Prezis": predictii
    },
    index=X_test.index
)
print(rezultat.head(10))
rezultat.to_csv("data_out/Predictii_test.csv")


# Accuracy + confusion matrix → Acuratete_lda.csv, CM_lda.csv.

acuratete=accuracy_score(y_test, predictii)
print("Acuratete:",acuratete)
pd.DataFrame({"Acuratete": [acuratete]}).to_csv("data_out/Acuratete_lda.csv", index=False)

cm=confusion_matrix(y_test, predictii, labels=model.classes_)
cm_tabel=pd.DataFrame(cm,index=model.classes_,columns=model.classes_)
print(cm_tabel)
cm_tabel.to_csv("data_out/CM_lda.csv")


# transform() on train → z.csv (Z1, Z2).
z=model.transform(X_train)
print(z.shape)

z_tabel=pd.DataFrame(z,index=X_train.index,columns=["Z1","Z2"])
print(z_tabel.head())
z_tabel.to_csv("data_out/z.csv")


# Scatter Z1 vs Z2, coloured by class + group centres.
z_plot=z_tabel.copy()
z_plot["class"]=y_train

centre=z_plot.groupby("class")[["Z1","Z2"]].mean()
print(centre)

plt.figure(figsize=(9,6))
sns.scatterplot(data=z_plot,x="Z1",y="Z2",hue="class")
plt.scatter(centre["Z1"],centre["Z2"],c="black",marker="X",s=200,label="Centre")
for clasa in centre.index:
    plt.text(centre.loc[clasa, "Z1"], centre.loc[clasa, "Z2"], clasa, fontsize=12)
plt.title("Axele discriminante Z1 vs Z2")
plt.legend()
plt.savefig("graphics/scatter_Z1_Z2.png")
plt.show()


# Distributions of predictors by class (as in f_distributii).

def f_distributii(t, variabila, tinta="class"):
    plt.figure(figsize=(8,5))
    sns.kdeplot(data=t, x=variabila, hue=tinta, fill=True, common_norm=False)
    plt.title("Distributia pentru " + variabila)
    plt.savefig("graphics/distributie_" + variabila + ".png")

for predictor in predictori:
    f_distributii(tabel,predictor)
plt.show()