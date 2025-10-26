import streamlit as st
import pandas as pd
import numpy as np
import gdown
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import subprocess

# ====================================
# Tải dữ liệu từ Google Drive
# ====================================
st.title("📚 VW News Classification & Recommendation App")

file_id = '1IPXh27wrlhgdqx2GogVCpvxr5C1I7iNS'
url = f'https://drive.google.com/uc?export=download&id={file_id}'
output = 'True_News.csv'

if not os.path.exists(output):
    with st.spinner("🔽 Đang tải dữ liệu từ Google Drive..."):
        gdown.download(url, output, quiet=False)

df = pd.read_csv(output)

# Chuẩn hóa tên cột
if 'Title' in df.columns:
    df = df.rename(columns={'Title': 'title'})
elif 'headline' in df.columns:
    df = df.rename(columns={'headline': 'title'})

if 'Category' in df.columns:
    df = df.rename(columns={'Category': 'category'})
elif 'subject' in df.columns:
    df = df.rename(columns={'subject': 'category'})

df = df[['category', 'title']].dropna().head(1000)
df['entities'] = df['title'].apply(lambda x: ' '.join(x.split()[:3]))

# Làm sạch text
def clean_text(text):
    return text.replace(":", "").replace("|", "").replace("\n", " ")

df['title_clean'] = df['title'].apply(clean_text)
df['entities_clean'] = df['entities'].apply(clean_text)

# Gán nhãn
le = LabelEncoder()
df['label'] = le.fit_transform(df['category']) + 1

# Tách train/test
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)

# Tạo file .vw
def text_to_vw(title, entities, label):
    features = ' '.join(title.split() + entities.split())
    return f"{label} |text {features}"

with open('train.vw', 'w', encoding='utf-8') as f:
    for _, row in df_train.iterrows():
        f.write(text_to_vw(row['title_clean'], row['entities_clean'], row['label']) + '\n')

with open('test.vw', 'w', encoding='utf-8') as f:
    for _, row in df_test.iterrows():
        f.write(text_to_vw(row['title_clean'], row['entities_clean'], row['label']) + '\n')

# ====================================
# Huấn luyện mô hình VW
# ====================================
num_classes = len(le.classes_)

st.subheader("⚙️ Training VW model")
if st.button("Train Model"):
    with st.spinner("Đang huấn luyện mô hình..."):
        subprocess.run(f"vw train.vw -f model.vw --oaa {num_classes} --loss_function logistic --passes 10 --ngram 2 --cache_file train.cache --quiet", shell=True)
    st.success("✅ Huấn luyện hoàn tất!")

# ====================================
# Dự đoán và đánh giá
# ====================================
if os.path.exists("model.vw"):
    subprocess.run("vw test.vw -i model.vw -p preds.txt --quiet", shell=True)

    preds = np.loadtxt('preds.txt')
    pred_labels = np.round(preds).astype(int) - 1
    df_test['pred'] = pred_labels
    df_test['pred_category'] = le.inverse_transform(df_test['pred'])

    st.subheader("📋 Sample Predictions")
    st.dataframe(df_test[['title', 'category', 'pred_category']].head(5))

    y_true = df_test['label'].values - 1
    y_pred = df_test['pred'].values

    metrics_dict = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
        'Score': [
            accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, average='weighted', zero_division=0),
            recall_score(y_true, y_pred, average='weighted', zero_division=0),
            f1_score(y_true, y_pred, average='weighted', zero_division=0)
        ]
    }
    df_metrics = pd.DataFrame(metrics_dict)

    st.subheader("📊 Model Evaluation Metrics")
    st.dataframe(df_metrics)

    st.subheader("🔎 Classification Report")
    st.text(classification_report(y_true, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    st.subheader("🧩 Confusion Matrix")
    st.dataframe(df_cm)

# ====================================
# Recommendation System
# ====================================
st.subheader("✨ Content-based Recommendation (CountVectorizer + Cosine Similarity)")

vectorizer = CountVectorizer()
X_features = vectorizer.fit_transform(df['title_clean'] + ' ' + df['entities_clean'])
X_embeddings = X_features.toarray()
similarity_matrix = cosine_similarity(X_embeddings)

def recommend_articles(article_index, top_k=5):
    sim_scores = similarity_matrix[article_index]
    sim_indices = np.argsort(sim_scores)[::-1]
    sim_indices = sim_indices[sim_indices != article_index]
    top_indices = sim_indices[:top_k]
    rec_list = []
    for idx in top_indices:
        rec_list.append({
            'recommended_title': df.iloc[idx]['title'],
            'recommended_category': df.iloc[idx]['category'],
            'similarity_score': round(sim_scores[idx], 3)
        })
    return pd.DataFrame(rec_list)

# Giao diện chọn bài viết
selected_title = st.selectbox("📰 Chọn bài viết để xem gợi ý:", df['title'].head(50))
article_index = df[df['title'] == selected_title].index[0]

if st.button("Show Recommendations"):
    rec_df = recommend_articles(article_index, top_k=5)
    st.write(f"🔍 **Top 5 bài viết tương tự với:** `{selected_title}`")
    st.dataframe(rec_df)
