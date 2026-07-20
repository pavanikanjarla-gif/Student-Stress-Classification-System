# ================= IMPORTS =================
from tkinter import *
from tkinter import filedialog, messagebox
import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from collections import Counter
from tqdm import tqdm

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize
from nltk.util import ngrams

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier

from wordcloud import WordCloud
from imodels import FIGSClassifier, TaoTreeClassifier

import warnings
warnings.filterwarnings('ignore')

# ================= FOLDERS =================
MODEL_DIR = "models"
RESULT_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= NLTK DOWNLOAD =================
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")

tqdm.pandas()

# ================= GLOBALS =================
df = None
stat_features = None
X_text = None
y = None
X_train = X_test = y_train = y_test = None


# ================= TEXT PREPROCESS SETUP =================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ================= GUI FUNCTIONS =================
def uploadDataset():
    global df
    filename = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])

    if not filename:
        return

    df = pd.read_csv(filename)

    text.delete("1.0", END)
    text.insert(END, f"{filename} Loaded\n\n")
    text.insert(END, str(df.head()) + "\n\n")


# ================= EDA =================
def eda_nlp_analysis(X_text_list, num_words=100, top_n_words=20):

    all_tokens = [word for doc in X_text_list for word in word_tokenize(str(doc))]

    # WordCloud
    word_freq = Counter(all_tokens)
    wc = WordCloud(width=800, height=400, max_words=num_words, background_color='white').generate_from_frequencies(word_freq)

    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Top {num_words} Words - WordCloud")
    plt.show()

    # Top words
    common_words = word_freq.most_common(top_n_words)
    words, counts = zip(*common_words)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(counts), y=list(words))
    plt.title(f"Top {top_n_words} Most Frequent Words")
    plt.show()

    # Document length
    doc_lengths = [len(word_tokenize(str(doc))) for doc in X_text_list]

    plt.figure(figsize=(10, 5))
    sns.histplot(doc_lengths, bins=20, kde=True)
    plt.title("Document Length Distribution")
    plt.show()

    # POS tags
    all_pos = [tag for _, tag in pos_tag(all_tokens)]
    pos_counts = Counter(all_pos).most_common()
    pos_tags, pos_freqs = zip(*pos_counts)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(pos_tags), y=list(pos_freqs))
    plt.xticks(rotation=45)
    plt.title("POS Tag Frequency")
    plt.show()

    # Bigrams
    bigrams = list(ngrams(all_tokens, 2))
    bigram_freq = Counter(bigrams).most_common(top_n_words)
    labels = [' '.join(b) for b, _ in bigram_freq]
    counts = [c for _, c in bigram_freq]

    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts, y=labels)
    plt.title("Top Bigrams")
    plt.show()


def run_eda():
    if df is None:
        text.insert(END, "Please load dataset first!\n")
        return

    eda_nlp_analysis(df["text"])
    text.insert(END, "EDA completed successfully.\n\n")


# ================= PREPROCESS =================
def preprocess_text_full(txt):
    txt = str(txt)
    txt = re.sub(r"<.*?>", " ", txt)
    txt = re.sub(r"[^a-zA-Z0-9' ]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip().lower()
    txt = txt.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(txt)
    pos_tags = pos_tag(tokens)

    def get_wordnet_pos(tag):
        if tag.startswith("J"): return wordnet.ADJ
        if tag.startswith("V"): return wordnet.VERB
        if tag.startswith("N"): return wordnet.NOUN
        if tag.startswith("R"): return wordnet.ADV
        return wordnet.NOUN

    lemmas = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
        if word not in stop_words
    ]

    return " ".join(lemmas)


def Preprocess():
    global df

    if df is None:
        text.insert(END, "Please load dataset first!\n")
        return

    df["clean_tweet"] = df["text"].progress_apply(preprocess_text_full)

    text.insert(END, "Preprocessing completed.\n\n")
    text.insert(END, str(df.head()) + "\n\n")


# ================= STAT FEATURES =================
def extract_text_features(txt):
    tokens = txt.split()
    if len(tokens) == 0:
        return pd.Series([0] * 10)

    return pd.Series([
        len(tokens),
        len(txt),
        np.mean([len(w) for w in tokens]),
        np.std([len(w) for w in tokens]),
        sum(w.isupper() for w in tokens),
        sum(any(c.isdigit() for c in w) for w in tokens),
        sum(w.isalpha() for w in tokens),
        len(set(tokens)),
        len(set(tokens)) / len(tokens),
        sum(len(w) > 6 for w in tokens),
    ])


def stat_feature():
    global stat_features, df

    if df is None or "clean_tweet" not in df.columns:
        text.insert(END, "Run Preprocess first!\n")
        return

    stat_features = df["clean_tweet"].progress_apply(extract_text_features)

    stat_features.columns = [
        "word_count","char_count","avg_word_len","std_word_len",
        "upper_words","digit_words","alpha_words",
        "unique_words","lexical_diversity","long_words"
    ]

    text.insert(END, "Statistical features generated.\n\n")
    text.insert(END, str(stat_features.head()) + "\n\n")


# ================= VECTOR FEATURES =================
def feature_extract():
    global df, X_text, y

    if df is None or "clean_tweet" not in df.columns:
        text.insert(END, "Run Preprocess first!\n")
        return

    if "stress_type" not in df.columns:
        text.insert(END, "Dataset must contain 'stress_type' column!\n")
        return

    vectorizer = CountVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5)

    X_text = vectorizer.fit_transform(df["clean_tweet"])
    y=df['stress_type']

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "count_vectorizer.pkl"))

    text.insert(END, "Text vectorization completed and saved.\n\n")
    text.insert(END, f"Shape: {X_text.shape}\n\n")


# ================= SPLIT =================
def split_data():
    global X_train, X_test, y_train, y_test, X_text, yu

    if X_text is None or y is None:
        text.insert(END, "Run Feature_extract first!\n")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    text.insert(END, "Train-test split completed.\n\n")
    text.insert(END, f"Train shape: {X_train.shape}\n")
    text.insert(END, f"Test shape : {X_test.shape}\n\n")


# ================= METRICS FUNCTION =================
Accuracy_list=[]
Precision_list=[]
Recall_list=[]
F1_list=[]
cls_names=[]

def calculateMetrics(name, preds, y_test):

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    cls_names.append(name)
    Accuracy_list.append(acc)
    Precision_list.append(prec)
    Recall_list.append(rec)
    F1_list.append(f1)

    report = classification_report(y_test, preds)

    text.insert(END, f"\n{name} Results\n")
    text.insert(END, "-----------------------------------\n")
    text.insert(END, f"Accuracy  : {acc:.4f}\n")
    text.insert(END, f"Precision : {prec:.4f}\n")
    text.insert(END, f"Recall    : {rec:.4f}\n")
    text.insert(END, f"F1 Score  : {f1:.4f}\n\n")
    text.insert(END, "Classification Report:\n")
    text.insert(END, report + "\n\n")

    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


#=================FIGS CLASSIFIER ==================
from imodels import FIGSClassifier

def figs():
    global X_train,X_test,y_train,y_test
    if X_train is None:
        messagebox.showerror("Error","Run Train-Test Split first")
        return
    model_filename = "models/figs_classifier.pkl"
    if os.path.exists(model_filename):
        FIGS = joblib.load(model_filename)
    else:
        FIGS = FIGSClassifier(
            max_rules=3,   
           )
        FIGS.fit(X_train.toarray(), y_train)
        joblib.dump(FIGS, model_filename)
    y_pred = FIGS.predict(X_test.toarray())
    calculateMetrics("FIGS Classifier", y_pred, y_test)
    

def taotree():
    global X_train,X_test,y_train,y_test
    if X_train is None:
        messagebox.showerror("Error","Run Train-Test Split first")
        return
    model_filename = "models/tao_tree_classifier.pkl"

    if os.path.exists(model_filename):
        TAO = joblib.load(model_filename)
    else:
        TAO = TaoTreeClassifier()   
        TAO.fit(X_train, y_train)
        joblib.dump(TAO, model_filename)    
    y_pred_tao = TAO.predict(X_test)
    calculateMetrics("TAO Tree Classifier", y_pred_tao, y_test)

#=======ridge=======
def ridge():
    global X_train,X_test,y_train,y_test
    if X_train is None:
        messagebox.showerror("Error","Run Train-Test Split first")
        return
    model_filename = "models/ridge_classifier.pkl"

    if os.path.exists(model_filename):
        RIDGE = joblib.load(model_filename)
    else:
        RIDGE = RidgeClassifier()
        RIDGE.fit(X_train.toarray(), y_train)
        joblib.dump(RIDGE, model_filename)

    y_pred = RIDGE.predict(X_test.toarray())

    calculateMetrics("Ridge Classifier", y_pred, y_test)

#===========random forest+++===========

def voting():
    global X_train,X_test,y_train,y_test
    if X_train is None:
        messagebox.showerror("Error","Run Train-Test Split first")
        return
    model_filename = "models/voting_rf_hgb_classifier1.pkl"

    if os.path.exists(model_filename):
        VOTING = joblib.load(model_filename)
    else:
        rf = RandomForestClassifier(
          n_estimators=200,
          max_depth=None,
          random_state=42,
          n_jobs=-1
        )

        hgb = HistGradientBoostingClassifier(
          max_iter=200,
          learning_rate=0.1,
          max_depth=None,
          random_state=42
        )

        VOTING = VotingClassifier(
          estimators=[
              ("rf", rf),
              ("hgb", hgb)
          ],
          voting="soft"
        )

        VOTING.fit(X_train.toarray(), y_train)
        joblib.dump(VOTING, model_filename)

    y_pred_voting = VOTING.predict(X_test.toarray())

    calculateMetrics("Voting Classifier (RF + HGB)", y_pred_voting, y_test)

def comparision():

    if len(cls_names) == 0:
        text.insert(END, "Run models first!\n")
        return

    min_len = min(
        len(cls_names),
        len(Accuracy_list),
        len(Precision_list),
        len(Recall_list),
        len(F1_list)
    )

    x = np.arange(min_len)
    width = 0.2

    plt.figure(figsize=(12,6))

    plt.bar(x - 1.5*width, Accuracy_list[:min_len], width, label="Accuracy")
    plt.bar(x - 0.5*width, Precision_list[:min_len], width, label="Precision")
    plt.bar(x + 0.5*width, Recall_list[:min_len], width, label="Recall")
    plt.bar(x + 1.5*width, F1_list[:min_len], width, label="F1 Score")

    plt.xticks(x, cls_names[:min_len], rotation=20)
    plt.ylabel("Score")
    plt.title("Classification Model Comparison")
    plt.legend()
    plt.tight_layout()

    plt.show()

    text.insert(END, "Comparison graph generated successfully.\n\n")


def prediction():
    VOTING = joblib.load("models/voting_rf_hgb_classifier1.pkl")
    vectorizer = joblib.load("models/count_vectorizer.pkl")
    test_df = pd.read_csv("test.csv")
    
    test_df["clean_tweet"] = test_df["text"].apply(preprocess_text_full)
    
    X_test_vec = vectorizer.transform(test_df["clean_tweet"])
    X_test_vec = X_test_vec.toarray()
    
    test_df["Predicted_Label"] = VOTING.predict(X_test_vec)
    final_output = pd.DataFrame({
        "text": test_df["text"],
        "stress_type": test_df["Predicted_Label"]
    })
    
    final_output.to_csv("final_predictions.csv", index=False)
    text.insert(END, str(final_output) + "\n\n")
    


# ================= GUI =================
# main = Tk()
# main.title("Multi factor student stress classification using behavioural and academic feature engineering")

# screen_width = main.winfo_screenwidth()
# screen_height = main.winfo_screenheight()
# main.geometry(f"{screen_width}x{screen_height}")
# main.config(bg="DarkSlateGray1")

# font_title = ("times", 20, "bold")
# font_btn = ("times", 12, "bold")
# font_text = ("times", 13, "bold")

# Label(main, text="Student Stress Detection System",
#       bg="gold2", fg="black", font=font_title,
#       height=2, width=80).place(x=0, y=5)

# Button(main, text="Upload Dataset", command=uploadDataset, font=font_btn).place(x=20, y=100)
# Button(main, text="Run EDA", command=run_eda, font=font_btn).place(x=20, y=150)
# Button(main, text="Preprocess Text", command=Preprocess, font=font_btn).place(x=20, y=200)
# Button(main, text="Stat Feature", command=stat_feature, font=font_btn).place(x=20, y=250)
# Button(main, text="Feature_extract", command=feature_extract, font=font_btn).place(x=20, y=300)
# Button(main, text="train_test_split", command=split_data, font=font_btn).place(x=20, y=350)
# Button(main, text="FIGS", command=figs, font=font_btn).place(x=20, y=400)
# Button(main, text="taotree", command= taotree, font=font_btn).place(x=20, y=450)
# Button(main, text="ridge", command=ridge, font=font_btn).place(x=20, y=500)
# Button(main, text="voting", command= voting, font=font_btn).place(x=20, y=550)
# Button(main, text="comparision graph", command=comparision , font=font_btn).place(x=20, y=600)
# Button(main, text="prediction", command=prediction , font=font_btn).place(x=20, y=650)

# text = Text(main, height=30, width=100, font=font_text)
# text.place(x=300, y=100)

# main.mainloop()



import tkinter as tk
from tkinter import *
from PIL import Image, ImageTk

# =========================
# WINDOW SETUP
# =========================
main = Tk()
main.title("Student Stress Classification System")
main.state("zoomed")

screen_w = main.winfo_screenwidth()
screen_h = main.winfo_screenheight()

# =========================
# BACKGROUND IMAGE
# =========================
bg_img = Image.open("Background.png")
bg_img = bg_img.resize((screen_w, screen_h), Image.LANCZOS)
bg_photo = ImageTk.PhotoImage(bg_img)

bg_label = Label(main, image=bg_photo)
bg_label.place(relwidth=1, relheight=1)

# =========================
# TITLE RIBBON
# =========================
title = Label(
    main,
    text="Multi Factor Student Stress Classification Using Behavioural & Academic Features",
    font=("Segoe UI", 18, "bold"),
    bg="#FFD966",
    fg="black",
    pady=8
)
title.place(relx=0.5, rely=0.01, anchor="n", relwidth=0.95)

# =========================
# BUTTON PANEL (2 ROW GRID)
# =========================
btn_frame = Frame(main, bg="", highlightthickness=0)
btn_frame.place(relx=0.5, rely=0.13, anchor="n")

btn_style = {
    "font": ("Segoe UI", 10, "bold"),
    "bg": "#F4F6F7",
    "fg": "black",
    "relief": "flat",
    "cursor": "hand2",
    "width": 18,
    "pady": 6
}

buttons = [

    ("Upload Dataset", uploadDataset),
    ("Run EDA", run_eda),
    ("Preprocess", Preprocess),
    ("Stat Feature", stat_feature),
    ("Feature Extract", feature_extract),
    ("Split Data", split_data),

    ("FIGS", figs),
    ("TAO Tree", taotree),
    ("Ridge", ridge),
    ("Voting", voting),
    ("Comparison", comparision),
    ("Prediction", prediction),

]

# grid buttons → 6 columns × 2 rows
row = 0
col = 0

for text_btn, cmd in buttons:
    Button(btn_frame, text=text_btn, command=cmd, **btn_style)\
        .grid(row=row, column=col, padx=6, pady=6)

    col += 1
    if col == 6:
        col = 0
        row += 1

# =========================
# CENTER FLOATING TEXTBOX
# =========================
console_frame = Frame(
    main,
    bg="white",
    bd=3,
    relief="ridge"
)

console_frame.place(
    relx=0.5,
    rely=0.60,
    anchor="center",
    relwidth=0.45,
    relheight=0.32
)

text = Text(
    console_frame,
    font=("Consolas", 11),
    wrap="word",
    bg="white"
)

scroll = Scrollbar(console_frame, command=text.yview)
text.configure(yscrollcommand=scroll.set)

scroll.pack(side=RIGHT, fill=Y)
text.pack(fill=BOTH, expand=True, padx=8, pady=8)

# =========================
# RUN APP
# =========================
main.mainloop()
